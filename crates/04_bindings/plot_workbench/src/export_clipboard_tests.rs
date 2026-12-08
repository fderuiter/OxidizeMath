use super::{
    clipboard::{color_image_to_rgba_bytes, has_non_empty_display_vars},
    image::compute_export_bounds,
    *,
};
use crate::export_primitives::{PrimitiveCanvasLayout, resolve_canvas_dimensions};

#[test]
fn test_export_custom_svg_max_dimension_cap() {
    let datasets = vec![("Cap".to_string(), vec![[0.0, 0.0]])];
    let options = ExportOptions {
        width: MAX_EXPORT_DIMENSION + 100,
        ..Default::default()
    };
    let result = export_custom_svg(&datasets, &options);
    assert!(result.is_err());
    assert!(result.unwrap_err().contains("exceed maximum limit"));
}

#[test]
fn test_color32_images_to_gif_header_and_delay() {
    let frame1 = egui::ColorImage::new([10, 10], vec![egui::Color32::RED; 100]);
    let frame2 = egui::ColorImage::new([10, 10], vec![egui::Color32::BLUE; 100]);
    let frame3 = egui::ColorImage::new([10, 10], vec![egui::Color32::GREEN; 100]);

    let gif_bytes =
        color32_images_to_gif(&[frame1, frame2, frame3], 15).expect("GIF encoding failed");
    assert!(!gif_bytes.is_empty());
    assert_eq!(&gif_bytes[0..6], b"GIF89a");
}

#[test]
fn test_export_custom_gif_multiframe() {
    let frame1 = vec![("Line".to_string(), vec![[0.0, 0.0], [1.0, 1.0]])];
    let frame2 = vec![("Line".to_string(), vec![[0.0, 0.0], [1.0, 1.0], [2.0, 4.0]])];
    let frame3 = vec![(
        "Line".to_string(),
        vec![[0.0, 0.0], [1.0, 1.0], [2.0, 4.0], [3.0, 9.0]],
    )];

    let options = ExportOptions {
        width: 400,
        height: 300,
        ..Default::default()
    };

    let gif_bytes = export_custom_gif(&[frame1.clone(), frame2, frame3], &options, 10)
        .expect("Multi-frame GIF export failed");
    assert!(!gif_bytes.is_empty());
    assert_eq!(&gif_bytes[0..6], b"GIF89a");

    let _ = std::fs::write("/tmp/simulation_export.gif", &gif_bytes);
    let _ = std::fs::write("/tmp/sample_export.gif", &gif_bytes);

    if let Ok(png_bytes) = export_custom_png(&frame1, &options) {
        let _ = std::fs::write("/tmp/gif_frame_preview.png", &png_bytes);
    }
}

#[test]
fn test_export_custom_gif_empty_handling() {
    let options = ExportOptions::default();
    let result = export_custom_gif(&[], &options, 10);
    assert!(result.is_err());
    let err_msg = result.unwrap_err();
    assert!(
        err_msg.contains("No dataset frames provided")
            || err_msg.contains("No animation frames provided")
    );
}

#[test]
fn test_export_custom_gif_single_frame_fallback() {
    let frame1 = vec![("Single".to_string(), vec![[0.0, 1.0], [1.0, 2.0]])];
    let options = ExportOptions {
        width: 100,
        height: 100,
        ..Default::default()
    };

    let gif_bytes = export_custom_gif(&[frame1], &options, 10)
        .expect("Single-frame fallback GIF export failed");
    assert!(!gif_bytes.is_empty());
    assert_eq!(&gif_bytes[0..6], b"GIF89a");
}

#[test]
fn test_export_custom_gif_max_dimension_cap() {
    let frame1 = vec![("Series".to_string(), vec![[0.0, 0.0]])];
    let options = ExportOptions {
        width: 5000,
        height: 5000,
        scale: 1.0,
        ..Default::default()
    };
    let result = export_custom_gif(&[frame1], &options, 10);
    assert!(result.is_err());
    assert!(result.unwrap_err().contains("exceed maximum limit"));
}

#[test]
fn test_sample_progressive_frames() {
    let datasets = vec![(
        "Trace".to_string(),
        vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
    )];

    let frames = sample_progressive_frames(&datasets, 4);
    assert_eq!(frames.len(), 4);
    assert_eq!(frames[0][0].1.len(), 1);
    assert_eq!(frames[1][0].1.len(), 2);
    assert_eq!(frames[2][0].1.len(), 3);
    assert_eq!(frames[3][0].1.len(), 4);
}

#[test]
fn test_copy_image_to_clipboard_callback_invoked() {
    let img = egui::ColorImage::new([10, 10], vec![egui::Color32::RED; 100]);
    let callback_called = std::sync::Arc::new(std::sync::Mutex::new(false));
    let flag = callback_called.clone();
    let _ = copy_image_to_clipboard_with_callback(&img, move |_res| {
        *flag.lock().unwrap() = true;
    });
    #[cfg(not(target_arch = "wasm32"))]
    assert!(*callback_called.lock().unwrap());
}

#[test]
fn test_copy_image_to_clipboard_pipeline_consistency() {
    let img = egui::ColorImage::new([2, 2], vec![egui::Color32::BLUE; 4]);
    let res_direct = copy_image_to_clipboard(&img);
    let callback_res = std::sync::Arc::new(std::sync::Mutex::new(None));
    let res_slot = callback_res.clone();
    let res_cb = copy_image_to_clipboard_with_callback(&img, move |r| {
        *res_slot.lock().unwrap() = Some(r);
    });
    assert_eq!(res_direct.is_ok(), res_cb.is_ok());
    #[cfg(not(target_arch = "wasm32"))]
    assert!(callback_res.lock().unwrap().is_some());
}

#[test]
fn test_copy_text_to_clipboard_callback_invoked() {
    let datasets = vec![("Series 1".to_string(), vec![[0.0, 1.0], [2.0, 3.0]])];
    let csv = format_csv(&datasets);
    let callback_called = std::sync::Arc::new(std::sync::Mutex::new(false));
    let flag = callback_called.clone();
    let _ = copy_text_to_clipboard_with_callback(&csv, move |_res| {
        *flag.lock().unwrap() = true;
    });
    #[cfg(not(target_arch = "wasm32"))]
    assert!(*callback_called.lock().unwrap());
}

#[test]
fn test_copy_text_to_clipboard_pipeline_consistency() {
    let text = "Dataset,X,Y\nTrajectory,0.5,1.25\n";
    let res_direct = copy_text_to_clipboard(text);
    let callback_res = std::sync::Arc::new(std::sync::Mutex::new(None));
    let res_slot = callback_res.clone();
    let res_cb = copy_text_to_clipboard_with_callback(text, move |r| {
        *res_slot.lock().unwrap() = Some(r);
    });
    assert_eq!(res_direct.is_ok(), res_cb.is_ok());
    #[cfg(not(target_arch = "wasm32"))]
    assert!(callback_res.lock().unwrap().is_some());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_concurrent_clipboard_image_and_text_copies_thread_safe() {
    let baseline_ok = copy_text_to_clipboard("probe").is_ok();
    let img = egui::ColorImage::new([4, 4], vec![egui::Color32::GREEN; 16]);
    std::thread::scope(|scope| {
        for worker in 0..8 {
            let img_ref = &img;
            scope.spawn(move || {
                for iter in 0..6 {
                    let payload = format!("Dataset,X,Y\nWorker{worker},{iter},1.0\n");
                    let text_res = copy_text_to_clipboard(&payload);
                    let text_cb = copy_text_to_clipboard_with_callback(&payload, |_| {});
                    let img_res = copy_image_to_clipboard(img_ref);
                    let img_cb = copy_image_to_clipboard_with_callback(img_ref, |_| {});
                    assert_eq!(text_res.is_ok(), baseline_ok);
                    assert_eq!(text_cb.is_ok(), baseline_ok);
                    assert_eq!(img_res.is_ok(), baseline_ok);
                    assert_eq!(img_cb.is_ok(), baseline_ok);
                }
            });
        }
    });
}

#[test]
fn test_export_custom_svg_logarithmic_spacing_and_splitting() {
    let datasets = vec![(
        "Decades".to_string(),
        vec![
            [1.0, 1.0],
            [10.0, 100.0],
            [0.0, -5.0],
            [100.0, 10_000.0],
            [1000.0, 1_000_000.0],
        ],
    )];
    let options = ExportOptions {
        width: 800,
        height: 600,
        log_x: true,
        log_y: true,
        ..Default::default()
    };
    let svg = export_custom_svg(&datasets, &options).expect("Log SVG export failed");
    let polylines: Vec<&str> = svg.matches("<polyline ").collect();
    assert_eq!(polylines.len(), 2, "Non-positive point must split polyline");

    let parse_segment = |tag_start: &str| -> Vec<[f64; 2]> {
        let p_attr = tag_start.split("points=\"").nth(1).unwrap();
        let pts_str = p_attr.split('"').next().unwrap();
        pts_str
            .split_whitespace()
            .map(|pair| {
                let mut it = pair.split(',');
                [
                    it.next().unwrap().parse::<f64>().unwrap(),
                    it.next().unwrap().parse::<f64>().unwrap(),
                ]
            })
            .collect()
    };
    let mut chunks = svg.split("<polyline ").skip(1);
    let seg1 = parse_segment(chunks.next().unwrap());
    let seg2 = parse_segment(chunks.next().unwrap());
    let dx1 = seg1[1][0] - seg1[0][0];
    let dx2 = seg2[1][0] - seg2[0][0];
    let dy1 = (seg1[1][1] - seg1[0][1]).abs();
    let dy2 = (seg2[1][1] - seg2[0][1]).abs();
    assert!(
        (dx1 - dx2).abs() < 0.05,
        "Equal X decades in SVG: {dx1} vs {dx2}"
    );
    assert!(
        (dy1 - dy2).abs() < 0.05,
        "Equal Y decades in SVG: {dy1} vs {dy2}"
    );
}

#[test]
fn test_export_custom_png_and_gif_logarithmic() {
    let sample_pts: Vec<[f64; 2]> = (0..=30)
        .map(|i| {
            let exp = -1.0 + (i as f64) * (4.0 / 30.0);
            let x = 10.0_f64.powf(exp);
            let wobble = 1.0 + 0.18 * ((i as f64) * 0.9).sin();
            [x, 2.5 * x.powf(1.6) * wobble]
        })
        .collect();
    let fit = crate::fit::fit_model_with_axes(
        &sample_pts,
        crate::FitType::Linear,
        "PowerLaw",
        true,
        true,
        false,
    )
    .unwrap();
    let fit_pts: Vec<[f64; 2]> = (0..=100)
        .map(|i| {
            let exp = -1.0 + (i as f64) * (4.0 / 100.0);
            let x = 10.0_f64.powf(exp);
            [x, fit.eval(x)]
        })
        .collect();
    let datasets = vec![
        ("Power-Law Measurements".to_string(), sample_pts.clone()),
        (format!("Log-Log Fit ({})", fit.formula), fit_pts),
    ];
    let options = ExportOptions {
        width: 960,
        height: 540,
        line_thickness: 3.0,
        background_color: egui::Color32::from_rgb(18, 22, 30),
        log_x: true,
        log_y: true,
        ..Default::default()
    };
    let png = export_custom_png(&datasets, &options).expect("Log PNG export failed");
    assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");
    let _ = std::fs::write("/tmp/log_space_projection_verification.png", &png);
    if let Ok(svg_log) = export_custom_svg(&datasets, &options) {
        let _ = std::fs::write("/tmp/log_space_projection_log.svg", svg_log);
    }
    let lin_opts = ExportOptions {
        log_x: false,
        log_y: false,
        ..options
    };
    if let Ok(svg_lin) = export_custom_svg(&datasets, &lin_opts) {
        let _ = std::fs::write("/tmp/log_space_projection_linear.svg", svg_lin);
    }

    let frames = sample_progressive_frames(&datasets, 3);
    let gif_opts = ExportOptions {
        width: 240,
        height: 135,
        ..options
    };
    let gif = export_custom_gif(&frames, &gif_opts, 10).expect("Log GIF export failed");
    assert_eq!(&gif[0..6], b"GIF89a");
}

#[test]
fn test_color_image_to_rgba_bytes_packing_and_empty() {
    let empty = egui::ColorImage::new([0, 0], vec![]);
    assert!(color_image_to_rgba_bytes(&empty).is_empty());

    let p0 = egui::Color32::from_rgba_unmultiplied(12, 34, 56, 255);
    let p1 = egui::Color32::from_rgba_unmultiplied(200, 100, 50, 128);
    let p2 = egui::Color32::TRANSPARENT;
    let p3 = egui::Color32::from_rgb(7, 8, 9);
    let img = egui::ColorImage::new([2, 2], vec![p0, p1, p2, p3]);

    let packed = color_image_to_rgba_bytes(&img);
    assert_eq!(
        packed,
        vec![
            p0.r(),
            p0.g(),
            p0.b(),
            p0.a(),
            p1.r(),
            p1.g(),
            p1.b(),
            p1.a(),
            0,
            0,
            0,
            0,
            7,
            8,
            9,
            255,
        ]
    );
}

#[test]
fn test_compute_export_bounds_log_fallbacks_and_empty_defaults() {
    let empty: Vec<ExportDataset> = Vec::new();
    let lin_opts = ExportOptions::default();
    assert_eq!(
        compute_export_bounds(&empty, &lin_opts, None),
        [-1.0, 1.0, -1.0, 1.0]
    );

    let log_opts = ExportOptions {
        log_x: true,
        log_y: true,
        ..ExportOptions::default()
    };
    assert_eq!(
        compute_export_bounds(&empty, &log_opts, None),
        [-6.0, 0.0, -6.0, 0.0]
    );
    assert_eq!(
        compute_export_bounds(&empty, &log_opts, Some([0.0, -5.0, -2.0, 0.0])),
        [-6.0, -5.0, -6.0, -5.0]
    );

    let datasets = vec![(
        "Decades".to_string(),
        vec![[-1.0, 5.0], [10.0, 100.0], [1000.0, 10_000.0]],
    )];
    assert_eq!(
        compute_export_bounds(&datasets, &log_opts, Some([0.0, -1.0, -3.0, 50.0])),
        [1.0, 3.0, 2.0, 4.0]
    );
}

#[test]
fn test_dataset_and_primitive_layout_pixel_parity() {
    use crate::export_primitives::{
        compute_primitive_bounds_for_options, datasets_to_primitives, export_primitives_svg,
    };

    let datasets = vec![(
        "Signal".to_string(),
        vec![[1.0, 10.0], [10.0, 100.0], [100.0, 1000.0]],
    )];
    let prims = datasets_to_primitives(&datasets);
    for log_axes in [false, true] {
        let opts = ExportOptions {
            width: 640,
            height: 360,
            log_x: log_axes,
            log_y: log_axes,
            ..ExportOptions::default()
        };
        let (w, h) = resolve_canvas_dimensions(&opts).unwrap();
        let ds_layout = PrimitiveCanvasLayout::from_projected_bounds(
            w,
            h,
            compute_export_bounds(&datasets, &opts, None),
            &opts,
        );
        let prim_bounds = compute_primitive_bounds_for_options(&prims, &opts).unwrap();
        let prim_layout = PrimitiveCanvasLayout::new(w, h, prim_bounds, &opts);

        for pt in &datasets[0].1 {
            assert_eq!(ds_layout.to_pixel(*pt), prim_layout.to_pixel(*pt));
        }
        let ds_svg = export_custom_svg(&datasets, &opts).unwrap();
        let prim_svg = export_primitives_svg(&prims, &opts).unwrap();
        let ds_pts = ds_svg
            .split("<polyline points=\"")
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap();
        let prim_pts = prim_svg
            .split("<polyline points=\"")
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap();
        assert_eq!(ds_pts, prim_pts);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_has_non_empty_display_vars_rejects_unset_and_empty_values() {
    use std::ffi::OsStr;

    assert!(!has_non_empty_display_vars(None, None));
    assert!(!has_non_empty_display_vars(Some(OsStr::new("")), None));
    assert!(!has_non_empty_display_vars(
        Some(OsStr::new("")),
        Some(OsStr::new(""))
    ));
    assert!(has_non_empty_display_vars(Some(OsStr::new(":0")), None));
    assert!(has_non_empty_display_vars(
        Some(OsStr::new("")),
        Some(OsStr::new("wayland-0"))
    ));
}
