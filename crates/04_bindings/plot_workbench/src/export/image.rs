//! Offscreen SVG, PNG, and animated GIF rendering for 2D plot datasets.

use crate::export_primitives::{
    bounds::{
        PrimitiveCanvasLayout, is_valid_coord_pair, project_coord, resolve_canvas_dimensions,
    },
    pixel_ops::{draw_dot, draw_segment},
    raster::background_pixel,
    svg::{escape_xml, svg_document_header},
};
use crate::gif_stream::{
    DEFAULT_GIF_SPEED, StreamingGifEncoder, color32_images_to_gif_with_speed, pack_color_image_rgba,
};

use super::{DatasetFrame, EXPORT_PALETTE, ExportDataset, ExportOptions};

fn resolve_custom_log_axis(
    bound_min: f64,
    bound_max: f64,
    data_min: f64,
    data_max: f64,
    is_log: bool,
) -> (f64, f64) {
    let b0 = if is_log && (!bound_min.is_finite() || bound_min <= 0.0) {
        if data_min.is_finite() { data_min } else { 1e-6 }
    } else {
        bound_min
    };
    let b1 = if is_log && (!bound_max.is_finite() || bound_max <= b0) {
        if data_max > b0 { data_max } else { b0 * 10.0 }
    } else {
        bound_max
    };
    (b0, b1)
}

fn project_axis_bounds(raw_min: f64, raw_max: f64, is_log: bool) -> (f64, f64) {
    if raw_min.is_finite() && raw_max.is_finite() {
        (
            project_coord(raw_min, is_log),
            project_coord(raw_max, is_log),
        )
    } else if is_log {
        (-6.0, 0.0)
    } else {
        (-1.0, 1.0)
    }
}

fn compute_export_bounds(
    datasets: &[(String, Vec<[f64; 2]>)],
    options: &ExportOptions,
    custom_bounds: Option<[f64; 4]>,
) -> [f64; 4] {
    let mut data_min_x = f64::INFINITY;
    let mut data_max_x = -f64::INFINITY;
    let mut data_min_y = f64::INFINITY;
    let mut data_max_y = -f64::INFINITY;

    for (_, pts) in datasets {
        for &p in pts {
            if is_valid_coord_pair(p, options.log_x, options.log_y) {
                data_min_x = data_min_x.min(p[0]);
                data_max_x = data_max_x.max(p[0]);
                data_min_y = data_min_y.min(p[1]);
                data_max_y = data_max_y.max(p[1]);
            }
        }
    }

    let (raw_min_x, raw_max_x, raw_min_y, raw_max_y) = if let Some(b) = custom_bounds {
        let (bx0, bx1) = resolve_custom_log_axis(b[0], b[1], data_min_x, data_max_x, options.log_x);
        let (by0, by1) = resolve_custom_log_axis(b[2], b[3], data_min_y, data_max_y, options.log_y);
        (bx0, bx1, by0, by1)
    } else {
        (data_min_x, data_max_x, data_min_y, data_max_y)
    };

    let (min_x, max_x) = project_axis_bounds(raw_min_x, raw_max_x, options.log_x);
    let (min_y, max_y) = project_axis_bounds(raw_min_y, raw_max_y, options.log_y);
    [min_x, max_x, min_y, max_y]
}

fn flush_svg_segment(
    segment: &mut Vec<(f64, f64)>,
    svg: &mut String,
    hex_color: &str,
    stroke_width: f32,
    marker_radius: f32,
) {
    if segment.is_empty() {
        return;
    }
    if segment.len() == 1 {
        let (px, py) = segment[0];
        svg.push_str(&format!(
            "    <circle cx=\"{px:.2}\" cy=\"{py:.2}\" r=\"{marker_radius:.2}\" fill=\"{hex_color}\" />\n"
        ));
    } else {
        let points_str: Vec<String> = segment
            .iter()
            .map(|(px, py)| format!("{px:.2},{py:.2}"))
            .collect();
        svg.push_str(&format!(
            "    <polyline points=\"{}\" fill=\"none\" stroke=\"{hex_color}\" stroke-width=\"{stroke_width:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\" />\n",
            points_str.join(" ")
        ));
        for (px, py) in segment.iter() {
            svg.push_str(&format!(
                "    <circle cx=\"{px:.2}\" cy=\"{py:.2}\" r=\"{marker_radius:.2}\" fill=\"{hex_color}\" />\n"
            ));
        }
    }
    segment.clear();
}

/// Render plot datasets into vector SVG XML string.
pub fn export_custom_svg(
    datasets: &[(String, Vec<[f64; 2]>)],
    options: &ExportOptions,
) -> Result<String, crate::PlotWorkbenchError> {
    let (width, height) =
        resolve_canvas_dimensions(options).map_err(crate::PlotWorkbenchError::Export)?;
    let projected = compute_export_bounds(datasets, options, None);
    let layout = PrimitiveCanvasLayout::from_projected_bounds(width, height, projected, options);

    let stroke_width = (options.line_thickness * options.scale).max(1.0);
    let marker_radius = (stroke_width / 2.0).max(1.5);

    let mut svg = svg_document_header(width, height, options);

    for (d_idx, (name, pts)) in datasets.iter().enumerate() {
        if pts.is_empty() {
            continue;
        }
        let color = EXPORT_PALETTE[d_idx % EXPORT_PALETTE.len()];
        let hex_color = format!("#{:02x}{:02x}{:02x}", color.r(), color.g(), color.b());
        let escaped_name = escape_xml(name);

        svg.push_str(&format!(
            "  <g id=\"dataset-{d_idx}\" data-name=\"{escaped_name}\">\n"
        ));

        let mut current_segment: Vec<(f64, f64)> = Vec::new();
        for &p in pts {
            if layout.is_valid_point(p) {
                current_segment.push(layout.to_pixel(p));
            } else {
                flush_svg_segment(
                    &mut current_segment,
                    &mut svg,
                    &hex_color,
                    stroke_width,
                    marker_radius,
                );
            }
        }
        flush_svg_segment(
            &mut current_segment,
            &mut svg,
            &hex_color,
            stroke_width,
            marker_radius,
        );
        svg.push_str("  </g>\n");
    }

    svg.push_str("</svg>\n");
    Ok(svg)
}

/// Render plot datasets into an `egui::ColorImage` buffer using offscreen rasterization.
pub fn export_custom_image(
    datasets: &[(String, Vec<[f64; 2]>)],
    options: &ExportOptions,
) -> Result<egui::ColorImage, crate::PlotWorkbenchError> {
    export_custom_image_with_bounds(datasets, options, None)
}

/// Render plot datasets into an `egui::ColorImage` buffer with custom bounding box override.
pub fn export_custom_image_with_bounds(
    datasets: &[(String, Vec<[f64; 2]>)],
    options: &ExportOptions,
    custom_bounds: Option<[f64; 4]>,
) -> Result<egui::ColorImage, crate::PlotWorkbenchError> {
    let (width, height) =
        resolve_canvas_dimensions(options).map_err(crate::PlotWorkbenchError::Export)?;
    let mut pixels = vec![background_pixel(options); width * height];
    let projected = compute_export_bounds(datasets, options, custom_bounds);
    let layout = PrimitiveCanvasLayout::from_projected_bounds(width, height, projected, options);
    let line_radius = (options.line_thickness * options.scale / 2.0).max(0.5) as f64;

    for (d_idx, (_, pts)) in datasets.iter().enumerate() {
        if pts.is_empty() {
            continue;
        }
        let color = EXPORT_PALETTE[d_idx % EXPORT_PALETTE.len()];

        let mut prev_pixel: Option<(f64, f64)> = None;
        for &p in pts {
            if !layout.is_valid_point(p) {
                prev_pixel = None;
                continue;
            }
            let curr = layout.to_pixel(p);
            if let Some(prev) = prev_pixel {
                draw_segment(&mut pixels, width, height, prev, curr, line_radius, color);
            } else {
                draw_dot(&mut pixels, width, height, curr, line_radius, color);
            }
            prev_pixel = Some(curr);
        }
    }

    Ok(egui::ColorImage::new([width, height], pixels))
}

/// Convert a sequence of `egui::ColorImage` frames into an animated GIF byte stream.
pub fn color32_images_to_gif(
    images: &[egui::ColorImage],
    fps: u32,
) -> Result<Vec<u8>, crate::PlotWorkbenchError> {
    color32_images_to_gif_with_speed(images, fps, DEFAULT_GIF_SPEED)
}

/// Sample progressive frame steps across a dataset for time-evolution animations.
pub fn sample_progressive_frames(
    datasets: &[ExportDataset],
    num_frames: usize,
) -> Vec<DatasetFrame> {
    let count = num_frames.max(1);
    let mut frames = Vec::with_capacity(count);

    for frame_idx in 1..=count {
        let mut frame_datasets = Vec::with_capacity(datasets.len());
        for (name, pts) in datasets {
            if pts.is_empty() {
                frame_datasets.push((name.clone(), Vec::new()));
            } else {
                let keep_count = ((pts.len() * frame_idx) / count).max(1).min(pts.len());
                frame_datasets.push((name.clone(), pts[..keep_count].to_vec()));
            }
        }
        frames.push(frame_datasets);
    }

    frames
}

/// Compute shared `[min_x, max_x, min_y, max_y]` bounds across all valid points in `frames`.
#[must_use]
pub fn compute_dataset_frames_bounds(
    frames: &[DatasetFrame],
    options: &ExportOptions,
) -> Option<[f64; 4]> {
    let mut min_x = f64::INFINITY;
    let mut max_x = -f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = -f64::INFINITY;

    for frame in frames {
        for (_, pts) in frame {
            for &p in pts {
                if is_valid_coord_pair(p, options.log_x, options.log_y) {
                    min_x = min_x.min(p[0]);
                    max_x = max_x.max(p[0]);
                    min_y = min_y.min(p[1]);
                    max_y = max_y.max(p[1]);
                }
            }
        }
    }

    (min_x < max_x && min_y < max_y).then_some([min_x, max_x, min_y, max_y])
}

/// Render a sequence of plot frame datasets into an animated GIF byte stream one frame at a time.
pub fn export_custom_gif(
    frames: &[DatasetFrame],
    options: &ExportOptions,
    fps: u32,
) -> Result<Vec<u8>, crate::PlotWorkbenchError> {
    if frames.is_empty() {
        return Err(crate::PlotWorkbenchError::Export(
            "No dataset frames provided for GIF export".to_string(),
        ));
    }

    let custom_bounds = compute_dataset_frames_bounds(frames, options);
    let mut encoder = StreamingGifEncoder::new(fps)?;
    for frame in frames {
        let image = export_custom_image_with_bounds(frame, options, custom_bounds)?;
        encoder.encode_color_image(image)?;
    }
    encoder.finish()
}

/// Render plot datasets into a high-resolution PNG image byte buffer using offscreen rasterization.
pub fn export_custom_png(
    datasets: &[(String, Vec<[f64; 2]>)],
    options: &ExportOptions,
) -> Result<Vec<u8>, crate::PlotWorkbenchError> {
    let image = export_custom_image(datasets, options)?;
    color32_image_to_png(&image)
}

/// Convert an `egui::ColorImage` into PNG encoded bytes.
pub fn color32_image_to_png(
    image: &egui::ColorImage,
) -> Result<Vec<u8>, crate::PlotWorkbenchError> {
    let width = image.width() as u32;
    let height = image.height() as u32;
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|e| crate::PlotWorkbenchError::Export(e.to_string()))?;

    let raw_rgba = pack_color_image_rgba(image);
    writer
        .write_image_data(&raw_rgba)
        .map_err(|e| crate::PlotWorkbenchError::Export(e.to_string()))?;
    drop(writer);
    Ok(bytes)
}
