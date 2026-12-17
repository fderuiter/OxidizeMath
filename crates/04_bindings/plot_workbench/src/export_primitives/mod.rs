//! Offscreen plot primitive representation, capture, and rendering for PNG, SVG, and GIF exports.

pub(crate) mod bounds;
pub(crate) mod pixel_ops;
pub(crate) mod raster;
pub(crate) mod svg;
mod svg_encoding;

use egui::{Context, Id};
use egui_plot::SharedPoints;

use crate::export::{EXPORT_PALETTE, ExportOptions, StreamingGifEncoder, color32_image_to_png};

pub use bounds::{compute_primitive_bounds, compute_primitive_bounds_for_options};
pub use egui_plot::export_types::{DeferredPlotPrimitive, ExportPrimitive, LazyPlotPrimitives};
pub use raster::{render_primitives_image, render_primitives_image_with_bounds, scale_color_image};
pub use svg::{encode_base64, export_primitives_svg, export_raster_svg};

thread_local! {
    static MATERIALIZED_EXPORT_PRIMITIVES_COUNT: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[doc(hidden)]
pub fn materialized_export_primitives_call_count() -> usize {
    MATERIALIZED_EXPORT_PRIMITIVES_COUNT.with(std::cell::Cell::get)
}

#[doc(hidden)]
pub fn reset_materialized_export_primitives_call_count() {
    MATERIALIZED_EXPORT_PRIMITIVES_COUNT.with(|c| c.set(0));
}

const LAST_PLOT_PRIMITIVES_KEY: &str = "PLOT_WORKBENCH_LAST_PRIMITIVES";

#[derive(Clone, Default)]
struct CapturedPlotPrimitives {
    entries: Vec<DeferredPlotPrimitive>,
}

/// Clears `egui::Context`-scoped offscreen plot primitives captured during the current frame.
pub fn clear_last_plot_primitives(ctx: &Context) {
    ctx.data_mut(|d| {
        d.get_temp_mut_or_default::<CapturedPlotPrimitives>(Id::new(LAST_PLOT_PRIMITIVES_KEY))
            .entries
            .clear();
    });
}

/// Appends offscreen plot primitives captured from a rendered [`egui_plot::Plot`] widget.
pub fn append_last_plot_primitives(ctx: &Context, primitives: &[ExportPrimitive]) {
    if primitives.is_empty() {
        return;
    }
    ctx.data_mut(|d| {
        d.get_temp_mut_or_default::<CapturedPlotPrimitives>(Id::new(LAST_PLOT_PRIMITIVES_KEY))
            .entries
            .push(DeferredPlotPrimitive::Eager(primitives.to_vec()));
    });
}

pub(crate) fn append_deferred_plot_primitives(
    ctx: &Context,
    primitives: Vec<DeferredPlotPrimitive>,
) {
    if primitives.is_empty() {
        return;
    }
    ctx.data_mut(|d| {
        d.get_temp_mut_or_default::<CapturedPlotPrimitives>(Id::new(LAST_PLOT_PRIMITIVES_KEY))
            .entries
            .extend(primitives);
    });
}

/// Returns all offscreen plot primitives captured across [`egui_plot::Plot`] widgets in `ctx`.
#[must_use]
pub fn get_last_plot_primitives(ctx: &Context) -> Vec<ExportPrimitive> {
    MATERIALIZED_EXPORT_PRIMITIVES_COUNT.with(|c| c.set(c.get() + 1));
    ctx.data_mut(|d| {
        let captured =
            d.get_temp_mut_or_default::<CapturedPlotPrimitives>(Id::new(LAST_PLOT_PRIMITIVES_KEY));
        let mut out = Vec::with_capacity(captured.entries.len());
        for entry in &captured.entries {
            entry.materialize_into(&mut out);
        }
        out
    })
}

/// Returns `true` if `datasets` contains at least one finite `[x, y]` coordinate pair.
pub fn has_finite_dataset_points(datasets: &[(String, Vec<[f64; 2]>)]) -> bool {
    datasets
        .iter()
        .flat_map(|(_, pts)| pts.iter())
        .any(|p| p[0].is_finite() && p[1].is_finite())
}

/// Returns `true` if `datasets` contains at least one finite `[x, y]` coordinate pair without cloning.
pub fn has_finite_shared_dataset_points(datasets: &[(String, SharedPoints)]) -> bool {
    datasets
        .iter()
        .flat_map(|(_, pts)| pts.iter())
        .any(|p| p[0].is_finite() && p[1].is_finite())
}

/// Returns `true` if `primitives` contains at least one finite drawable shape or non-empty raster image.
pub fn has_drawable_primitives(primitives: &[ExportPrimitive]) -> bool {
    compute_primitive_bounds(primitives).is_some()
        || primitives.iter().any(|p| {
            matches!(
                p,
                ExportPrimitive::RasterImage { image, .. }
                    if image.width() > 0 && image.height() > 0 && !image.pixels.is_empty()
            )
        })
}

/// Converts legacy `(name, points)` datasets into [`ExportPrimitive::Polyline`] entries.
pub fn datasets_to_primitives(datasets: &[(String, Vec<[f64; 2]>)]) -> Vec<ExportPrimitive> {
    datasets
        .iter()
        .enumerate()
        .filter(|(_, (_, pts))| pts.iter().any(|p| p[0].is_finite() && p[1].is_finite()))
        .map(|(idx, (name, pts))| ExportPrimitive::Polyline {
            name: name.clone(),
            points: SharedPoints::from_slice(pts),
            color: EXPORT_PALETTE[idx % EXPORT_PALETTE.len()],
            stroke_width: 2.0,
            closed: false,
            fill: None,
        })
        .collect()
}

/// Converts shared `(name, points)` datasets into [`ExportPrimitive::Polyline`] entries without copying coordinates.
pub fn shared_datasets_to_primitives(datasets: &[(String, SharedPoints)]) -> Vec<ExportPrimitive> {
    datasets
        .iter()
        .enumerate()
        .filter(|(_, (_, pts))| pts.iter().any(|p| p[0].is_finite() && p[1].is_finite()))
        .map(|(idx, (name, pts))| ExportPrimitive::Polyline {
            name: name.clone(),
            points: pts.clone(),
            color: EXPORT_PALETTE[idx % EXPORT_PALETTE.len()],
            stroke_width: 2.0,
            closed: false,
            fill: None,
        })
        .collect()
}

/// Encodes a sequence of raster `ColorImage` frames scaled to `options` as an animated GIF.
pub fn export_raster_gif(
    frames: &[egui::ColorImage],
    options: &ExportOptions,
    fps: u32,
) -> Result<Vec<u8>, crate::PlotWorkbenchError> {
    if frames.is_empty() {
        return Err(crate::PlotWorkbenchError::Export(
            "No raster frames provided for GIF export".to_string(),
        ));
    }
    let (width, height) =
        bounds::resolve_canvas_dimensions(options).map_err(crate::PlotWorkbenchError::Export)?;
    if !frames
        .iter()
        .any(|img| img.width() > 0 && img.height() > 0 && !img.pixels.is_empty())
    {
        return Err(crate::PlotWorkbenchError::Export(
            "All raster frames were empty".to_string(),
        ));
    }
    let mut encoder = StreamingGifEncoder::new(fps)?;
    for img in frames {
        if img.width() > 0 && img.height() > 0 && !img.pixels.is_empty() {
            let scaled = scale_color_image(img, width, height, options);
            encoder.encode_color_image(scaled)?;
        }
    }
    encoder.finish()
}

/// Renders `primitives` offscreen and encodes the resulting canvas as PNG bytes.
pub fn export_primitives_png(
    primitives: &[ExportPrimitive],
    options: &ExportOptions,
) -> Result<Vec<u8>, crate::PlotWorkbenchError> {
    let image = render_primitives_image(primitives, options)?;
    color32_image_to_png(&image)
}

/// Decodes PNG bytes into `(width, height, rgba_pixels)` for offscreen verification.
pub fn decode_png_rgba(
    png_bytes: &[u8],
) -> Result<(usize, usize, Vec<[u8; 4]>), crate::PlotWorkbenchError> {
    let img = image::load_from_memory_with_format(png_bytes, image::ImageFormat::Png)
        .map_err(|e| crate::PlotWorkbenchError::Export(format!("Failed to decode PNG: {e}")))?
        .to_rgba8();
    let (w, h) = img.dimensions();
    let pixels = img.pixels().map(|p| p.0).collect();
    Ok((w as usize, h as usize, pixels))
}
