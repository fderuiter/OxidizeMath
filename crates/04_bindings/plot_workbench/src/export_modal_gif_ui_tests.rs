use super::*;

#[test]
fn test_plot_integration_opens_unified_modal_and_polls_clipboard() {
    let ctx = egui::Context::default();
    crate::install_plot_workbench(&ctx);
    let plot_id = egui::Id::new("plot_unified_export_test");

    let show_plot = |ctx: &egui::Context| {
        egui::CentralPanel::default().show(ctx, |ui| {
            egui_plot::Plot::new(plot_id)
                .id(plot_id)
                .show(ui, |plot_ui| {
                    plot_ui.line(egui_plot::Line::new(
                        "Series",
                        vec![[1.0, 1.0], [10.0, 100.0]],
                    ));
                });
        });
    };

    let out1 = ctx.run(screen_input(), show_plot);
    let mut mem = egui_plot::PlotMemory::load(&ctx, plot_id).expect("PlotMemory initialized");
    mem.log_x = true;
    mem.log_y = true;
    mem.store(&ctx, plot_id);

    let save_png_btn =
        find_text_center(&out1, "Save PNG").expect("Plot overlay Save PNG button must render");
    let (down, up) = click_input(save_png_btn);
    let _ = ctx.run(down, show_plot);
    let _ = ctx.run(up, show_plot);
    let out_open = ctx.run(screen_input(), show_plot);

    assert!(find_text_center(&out_open, MODAL_HEADER_TEXT).is_some());
    assert!(find_text_center(&out_open, "Target Canvas Size: 1920 x 1080 px").is_some());

    let svg_btn = find_text_center(&out_open, "Save SVG").expect("Modal Save SVG button");
    let (down_svg, up_svg) = click_input(svg_btn);
    let _ = ctx.run(down_svg, show_plot);
    let _ = ctx.run(up_svg, show_plot);
    let out_saved = ctx.run(screen_input(), show_plot);
    assert!(find_text_center(&out_saved, "SVG image saved successfully.").is_some());

    let close_pos = find_text_center(&out_saved, "Close").expect("Plot modal Close button");
    let (down_close, up_close) = click_input(close_pos);
    let _ = ctx.run(down_close, show_plot);
    let _ = ctx.run(up_close, show_plot);

    ctx.data_mut(|d| {
        d.insert_temp(
            clipboard_status_id(plot_id),
            "Async clipboard ready".to_string(),
        );
    });
    let _ = ctx.run(screen_input(), show_plot);
    assert!(
        ctx.data(|d| d.get_temp::<String>(clipboard_status_id(plot_id)))
            .is_none()
    );
}

fn srgb_luminance(c: egui::Color32) -> f64 {
    let ch = |v: u8| {
        let s = f64::from(v) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * ch(c.r()) + 0.7152 * ch(c.g()) + 0.0722 * ch(c.b())
}

fn wcag_contrast(a: egui::Color32, b: egui::Color32) -> f64 {
    let (l1, l2) = (srgb_luminance(a), srgb_luminance(b));
    (l1.max(l2) + 0.05) / (l1.min(l2) + 0.05)
}

fn find_text_color(output: &egui::FullOutput, needle: &str) -> Option<egui::Color32> {
    let mut stack: Vec<&egui::epaint::Shape> = output.shapes.iter().map(|c| &c.shape).collect();
    while let Some(shape) = stack.pop() {
        match shape {
            egui::epaint::Shape::Text(t) if t.galley.job.text.contains(needle) => {
                return t
                    .galley
                    .job
                    .sections
                    .first()
                    .map(|s| s.format.color)
                    .or(Some(t.fallback_color));
            }
            egui::epaint::Shape::Vec(v) => stack.extend(v.iter()),
            _ => {}
        }
    }
    None
}

#[test]
fn test_export_modal_warning_and_status_colors_meet_wcag_aa() {
    for visuals in [egui::Visuals::dark(), egui::Visuals::light()] {
        let ctx = egui::Context::default();
        ctx.set_visuals(visuals.clone());
        let bg = visuals.window_fill();
        let mut state = ExportModalState {
            open: true,
            options: ExportOptions {
                scale: 4.0,
                ..Default::default()
            },
            status_message: Some("PNG image saved successfully.".to_string()),
            ..Default::default()
        };
        let config = ExportModalConfig {
            window_title: "Export Contrast Test",
            id: egui::Id::new(("export_contrast", visuals.dark_mode)),
            png_filename: "plot.png",
            svg_filename: "plot.svg",
            gif_filename: "plot.gif",
        };
        let mut source = CallbackExportSource {
            datasets_fn: Vec::new,
            sample_frames_fn: |_| Vec::new(),
        };
        let _ = ctx.run(screen_input(), |ctx| {
            show_export_modal(ctx, state.bindings(), &config, &mut source);
        });
        let out = ctx.run(screen_input(), |ctx| {
            show_export_modal(ctx, state.bindings(), &config, &mut source);
        });
        let warn_c = find_text_color(&out, "Capped at max dimension").expect("warn text");
        let ok_c = find_text_color(&out, "PNG image saved successfully.").expect("status text");
        assert!(wcag_contrast(warn_c, bg) >= 4.5, "warn contrast < 4.5");
        assert!(wcag_contrast(ok_c, bg) >= 4.5, "status contrast < 4.5");
    }
}

#[test]
fn test_standalone_modal_gif_progress_duplicate_click_guard_and_cancel() {
    let ctx = egui::Context::default();
    let mut state = ExportModalState {
        open: true,
        options: ExportOptions {
            width: 1280,
            height: 720,
            ..Default::default()
        },
        gif_frames: 20,
        ..Default::default()
    };
    let config = ExportModalConfig {
        window_title: "Export Cancel Test",
        id: egui::Id::new("modal_cancel_test"),
        png_filename: "plot.png",
        svg_filename: "plot.svg",
        gif_filename: "plot.gif",
    };
    let sample_calls = Cell::new(0usize);
    let pts: Vec<[f64; 2]> = (0..500)
        .map(|i| [f64::from(i), (f64::from(i) * 0.1).sin()])
        .collect();
    let sample_data = vec![("DenseWave".to_string(), pts)];
    let run_frame = |raw: egui::RawInput, state: &mut ExportModalState| {
        let mut source = CallbackExportSource {
            datasets_fn: || sample_data.clone(),
            sample_frames_fn: |n| {
                sample_calls.set(sample_calls.get() + 1);
                sample_progressive_frames(&sample_data, n)
            },
        };
        ctx.run(raw, |ctx| {
            show_export_modal(ctx, state.bindings(), &config, &mut source);
        })
    };

    let _ = run_frame(screen_input(), &mut state);
    let out1 = run_frame(screen_input(), &mut state);
    let gif_pos = find_text_center(&out1, "Save GIF").expect("Save GIF button");
    let (down, up) = click_input(gif_pos);
    let _ = run_frame(down, &mut state);
    let _ = run_frame(up, &mut state);
    assert_eq!(sample_calls.get(), 1);
    assert!(state.gif_job.is_active());

    // Duplicate click on Save GIF while active must be ignored
    let (dup_down, dup_up) = click_input(gif_pos);
    let _ = run_frame(dup_down, &mut state);
    let out_active = run_frame(dup_up, &mut state);
    assert_eq!(
        sample_calls.get(),
        1,
        "Duplicate Save GIF click must be ignored"
    );
    assert!(find_text_center(&out_active, "GIF Progress:").is_some());

    let cancel_pos = find_text_center(&out_active, "Cancel GIF").expect("Cancel GIF button");
    let (c_down, c_up) = click_input(cancel_pos);
    let _ = run_frame(c_down, &mut state);
    let _ = run_frame(c_up, &mut state);
    assert!(!state.gif_job.is_active());
    assert_eq!(
        state.status_message.as_deref(),
        Some("GIF export canceled.")
    );
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn wasm_export_modal_uses_async_clipboard_initial_status() {
    assert_eq!(
        INITIAL_CLIPBOARD_STATUS,
        "Copying plot image to clipboard..."
    );
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn wasm_standalone_modal_encodes_at_most_one_gif_frame_per_repaint_tick() {
    let ctx = egui::Context::default();
    let mut state = ExportModalState {
        open: true,
        options: ExportOptions {
            width: 160,
            height: 120,
            aspect_ratio: AspectRatioOption::Free,
            ..Default::default()
        },
        gif_frames: 4,
        ..Default::default()
    };
    let config = ExportModalConfig {
        window_title: "WASM Incremental GIF",
        id: egui::Id::new("wasm_inc_gif"),
        png_filename: "p.png",
        svg_filename: "p.svg",
        gif_filename: "p.gif",
    };
    let data = vec![(
        "S".to_string(),
        vec![[0.0, 0.0], [1.0, 1.0], [2.0, 0.5], [3.0, 1.5]],
    )];
    let step = |raw: egui::RawInput, state: &mut ExportModalState| {
        let mut src = CallbackExportSource {
            datasets_fn: || data.clone(),
            sample_frames_fn: |n| sample_progressive_frames(&data, n),
        };
        ctx.run(raw, |ctx| {
            show_export_modal(ctx, state.bindings(), &config, &mut src)
        })
    };

    let _ = step(screen_input(), &mut state);
    let out = step(screen_input(), &mut state);
    let gif_pos = find_text_center(&out, "Save GIF").expect("Save GIF");
    let (down, up) = click_input(gif_pos);
    let _ = step(down, &mut state);
    let _ = step(up, &mut state);
    assert_eq!(state.gif_job.progress(), Some((0, 4)));

    let _ = step(screen_input(), &mut state);
    assert_eq!(state.gif_job.progress(), Some((1, 4)));
    let _ = step(screen_input(), &mut state);
    assert_eq!(state.gif_job.progress(), Some((2, 4)));
    let _ = step(screen_input(), &mut state);
    assert_eq!(state.gif_job.progress(), Some((3, 4)));
    let _ = step(screen_input(), &mut state);
    assert_eq!(state.gif_job.progress(), None);
    assert_eq!(
        state.status_message.as_deref(),
        Some("GIF animation saved successfully.")
    );
}
