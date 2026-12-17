//! Cold-path offscreen figure rendering helpers for [`super::InteractiveTool`] exports.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::framework::InteractiveToolExt;
use std::sync::Arc;

use eframe::egui;
use plot_workbench::export::{color32_image_to_png, ExportOptions};
use plot_workbench::export_primitives::{
    datasets_to_primitives, export_primitives_svg, export_raster_svg, has_drawable_primitives,
    render_primitives_image, scale_color_image, ExportPrimitive,
};

use super::{ExportFormat, ExportStatusSeverity, InteractiveTool, SimulationFramework};

#[path = "export_gif_sampler.rs"]
mod gif_sampler;

#[cfg(any(test, feature = "test-support"))]
pub use gif_sampler::encode_progressive_primitive_gif;
pub(super) use gif_sampler::{
    render_progressive_primitive_slice, sample_tool_animation_frames, sample_tool_gif_payload,
    GifJobPayload,
};

fn resolve_captured_or_tool_primitives(
    tool: &dyn InteractiveTool,
    ctx: Option<&egui::Context>,
) -> Vec<ExportPrimitive> {
    let direct = tool.export_plot_primitives();
    if has_drawable_primitives(&direct) {
        direct
    } else {
        ctx.map(plot_workbench::get_last_plot_primitives)
            .unwrap_or_default()
    }
}

pub(super) fn resolve_tool_primitives_with_fallback(
    tool: &dyn InteractiveTool,
    fallback_datasets: &[(String, Vec<[f64; 2]>)],
    preloaded_plot_prims: Option<Vec<ExportPrimitive>>,
    ctx: Option<&egui::Context>,
) -> Vec<ExportPrimitive> {
    let mut primitives = Vec::new();
    let plot_prims =
        preloaded_plot_prims.unwrap_or_else(|| resolve_captured_or_tool_primitives(tool, ctx));
    let plot_has_raster = plot_prims
        .iter()
        .any(|p| matches!(p, ExportPrimitive::RasterImage { .. }));
    if !plot_has_raster {
        if let Some(raster) = valid_raster_image(tool) {
            let w = raster.width() as f64;
            let h = raster.height() as f64;
            primitives.push(ExportPrimitive::RasterImage {
                name: tool.name().to_string(),
                image: Arc::new(raster),
                bounds: Some([0.0, w, 0.0, h]),
            });
        }
    }
    if has_drawable_primitives(&plot_prims) {
        primitives.extend(plot_prims);
    } else if primitives.is_empty() {
        let datasets = tool.export_datasets();
        let effective = if datasets.is_empty() {
            fallback_datasets
        } else {
            datasets.as_slice()
        };
        primitives.extend(datasets_to_primitives(effective));
    }
    primitives
}

pub(super) fn valid_raster_image(tool: &dyn InteractiveTool) -> Option<egui::ColorImage> {
    tool.export_raster_image()
        .filter(|img| img.width() > 0 && img.height() > 0 && !img.pixels.is_empty())
}

pub(super) fn resolve_gif_canvas_dimensions(
    options: &ExportOptions,
) -> Result<(usize, usize), String> {
    let target_w = (options.width as f32 * options.scale).round().max(1.0) as u32;
    let mut target_h = (options.height as f32 * options.scale).round().max(1.0) as u32;
    if let Some(ratio) = options.aspect_ratio.ratio().filter(|&r| r > 0.0) {
        target_h = (target_w as f32 / ratio).round().max(1.0) as u32;
    }
    if target_w > plot_workbench::MAX_EXPORT_DIMENSION
        || target_h > plot_workbench::MAX_EXPORT_DIMENSION
    {
        return Err(format!(
            "Requested dimensions ({target_w}x{target_h}) exceed maximum limit"
        ));
    }
    Ok((target_w as usize, target_h as usize))
}

fn render_tool_color_image_with_fallback(
    tool: &dyn InteractiveTool,
    fallback_datasets: &[(String, Vec<[f64; 2]>)],
    options: &ExportOptions,
    ctx: Option<&egui::Context>,
) -> Result<egui::ColorImage, String> {
    let mut preloaded_prims = None;
    if let Some(raster) = valid_raster_image(tool) {
        let plot_prims = resolve_captured_or_tool_primitives(tool, ctx);
        if !has_drawable_primitives(&plot_prims) {
            let (target_w, target_h) = resolve_gif_canvas_dimensions(options)?;
            return Ok(scale_color_image(&raster, target_w, target_h, options));
        }
        preloaded_prims = Some(plot_prims);
    }
    let primitives =
        resolve_tool_primitives_with_fallback(tool, fallback_datasets, preloaded_prims, ctx);
    if !has_drawable_primitives(&primitives) {
        return Err(format!(
            "{} produced no finite plot primitives or raster image to export",
            tool.name()
        ));
    }
    render_primitives_image(&primitives, options).map_err(String::from)
}

fn render_tool_png_with_fallback(
    tool: &dyn InteractiveTool,
    fallback_datasets: &[(String, Vec<[f64; 2]>)],
    options: &ExportOptions,
    ctx: Option<&egui::Context>,
) -> Result<Vec<u8>, String> {
    let image = render_tool_color_image_with_fallback(tool, fallback_datasets, options, ctx)?;
    color32_image_to_png(&image).map_err(String::from)
}

fn render_tool_svg_with_fallback(
    tool: &dyn InteractiveTool,
    fallback_datasets: &[(String, Vec<[f64; 2]>)],
    options: &ExportOptions,
    ctx: Option<&egui::Context>,
) -> Result<String, String> {
    let mut preloaded_prims = None;
    if let Some(raster) = valid_raster_image(tool) {
        let plot_prims = resolve_captured_or_tool_primitives(tool, ctx);
        if !has_drawable_primitives(&plot_prims) {
            return export_raster_svg(&raster, options).map_err(String::from);
        }
        preloaded_prims = Some(plot_prims);
    }
    let primitives =
        resolve_tool_primitives_with_fallback(tool, fallback_datasets, preloaded_prims, ctx);
    if !has_drawable_primitives(&primitives) {
        return Err(format!(
            "{} produced no finite plot primitives or raster image to export",
            tool.name()
        ));
    }
    export_primitives_svg(&primitives, options).map_err(String::from)
}

pub(super) fn has_non_polyline_primitives(primitives: &[ExportPrimitive]) -> bool {
    primitives.iter().any(|p| {
        matches!(
            p,
            ExportPrimitive::Bar { .. }
                | ExportPrimitive::Arrow { .. }
                | ExportPrimitive::BoxElem { .. }
                | ExportPrimitive::RasterImage { .. }
        )
    })
}

fn copy_tool_image_to_clipboard_scoped(
    tool: &dyn InteractiveTool,
    fallback_datasets: &[(String, Vec<[f64; 2]>)],
    options: &ExportOptions,
    ctx: Option<&egui::Context>,
    scope_id: egui::Id,
) -> Result<&'static str, String> {
    let color_img = render_tool_color_image_with_fallback(tool, fallback_datasets, options, ctx)?;
    #[cfg(any(test, feature = "test-support"))]
    {
        let _ = (&color_img, ctx, scope_id);
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        if let Some(egui_ctx) = ctx.cloned() {
            let status_id = plot_workbench::clipboard_status_id(scope_id);
            plot_workbench::export::copy_image_to_clipboard_with_callback(
                &color_img,
                move |res| {
                    egui_ctx.data_mut(|d| {
                        let msg = match res {
                            Ok(()) => "Copied plot image to clipboard!".to_string(),
                            Err(e) => format!("Clipboard copy failed: {e}"),
                        };
                        d.insert_temp(status_id, msg);
                    });
                    egui_ctx.request_repaint();
                },
            )?;
        } else {
            plot_workbench::export::copy_image_to_clipboard(&color_img)?;
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        Ok("Copying plot image to clipboard...")
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        Ok("Copied plot image to clipboard!")
    }
}

pub(in crate::framework) fn ensure_figure_exportable(
    fw: &mut SimulationFramework,
) -> Option<String> {
    let tool = fw.active_tool.as_ref()?;
    let caps = tool.export_capabilities();
    if !caps.figure {
        fw.set_export_status(ExportStatusSeverity::Warning, caps.figure_disabled_reason);
        return None;
    }
    Some(tool.name().to_string())
}

pub(in crate::framework) fn dispatch_png_export(fw: &mut SimulationFramework) {
    let Some(tool_name) = ensure_figure_exportable(fw) else {
        return;
    };
    let filename =
        crate::framework::export_persistence::build_export_filename(&tool_name, ExportFormat::Png);
    let fallback = crate::framework::export_dataset::export_datasets_with_fallback(fw);
    let plot_ctx = fw.recovery.last_plot_ctx.as_ref();
    let tool = fw
        .active_tool
        .as_ref()
        .expect("verified active tool")
        .as_ref();
    match render_tool_png_with_fallback(tool, &fallback, &fw.export.options, plot_ctx) {
        Ok(bytes) => crate::framework::export_persistence::complete_file_export(
            fw,
            ExportFormat::Png,
            &filename,
            &bytes,
            None,
            "PNG image",
            "Export failed",
        ),
        Err(err) => {
            fw.set_export_status(ExportStatusSeverity::Error, format!("Export failed: {err}"))
        }
    }
}

pub(in crate::framework) fn dispatch_png_clipboard_export(
    fw: &mut SimulationFramework,
    ctx: Option<&egui::Context>,
) {
    if ensure_figure_exportable(fw).is_none() {
        return;
    };
    let fallback = crate::framework::export_dataset::export_datasets_with_fallback(fw);
    let scope_id = fw
        .url_sync
        .sync_state
        .last_modal_scope_id
        .unwrap_or_else(|| {
            crate::framework::export_modal_host::export_modal_scope_id(fw, &fw.domain)
        });
    let effective_ctx = ctx.or(fw.recovery.last_plot_ctx.as_ref());
    let tool = fw
        .active_tool
        .as_ref()
        .expect("verified active tool")
        .as_ref();
    match copy_tool_image_to_clipboard_scoped(
        tool,
        &fallback,
        &fw.export.options,
        effective_ctx,
        scope_id,
    ) {
        Ok(msg) => fw.set_export_status(ExportStatusSeverity::Success, msg),
        Err(err) => fw.set_export_status(
            ExportStatusSeverity::Error,
            format!("Clipboard copy failed: {err}"),
        ),
    }
}

pub(in crate::framework) fn dispatch_svg_export(fw: &mut SimulationFramework) {
    let Some(tool_name) = ensure_figure_exportable(fw) else {
        return;
    };
    let filename =
        crate::framework::export_persistence::build_export_filename(&tool_name, ExportFormat::Svg);
    let fallback = crate::framework::export_dataset::export_datasets_with_fallback(fw);
    let plot_ctx = fw.recovery.last_plot_ctx.as_ref();
    let tool = fw
        .active_tool
        .as_ref()
        .expect("verified active tool")
        .as_ref();
    match render_tool_svg_with_fallback(tool, &fallback, &fw.export.options, plot_ctx) {
        Ok(svg) => {
            let bytes = svg.as_bytes().to_vec();
            crate::framework::export_persistence::complete_file_export(
                fw,
                ExportFormat::Svg,
                &filename,
                &bytes,
                Some(svg),
                "SVG image",
                "Export failed",
            );
        }
        Err(err) => {
            fw.set_export_status(ExportStatusSeverity::Error, format!("Export failed: {err}"))
        }
    }
}
