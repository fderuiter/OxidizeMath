#[cfg(target_arch = "wasm32")]
use super::{ExportOptions, ModalGifJobHandle};
use egui_plot::{Line, Plot, PlotPoints};

#[test]
fn test_standalone_plot_show_save_gif_returns_without_blocking_inline() {
    let ctx = egui::Context::default();
    crate::install_plot_workbench(&ctx);
    ctx.enable_accesskit();
    let plot_id = egui::Id::new("standalone_plot_async_gif");
    let raw = || egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(960.0, 640.0),
        )),
        ..Default::default()
    };
    let step_plot = |input: egui::RawInput| {
        ctx.run(input, |c| {
            egui::CentralPanel::default().show(c, |ui| {
                let pts: PlotPoints<'_> = (0..40)
                    .map(|i| [f64::from(i), (f64::from(i) * 0.2).sin()])
                    .collect();
                Plot::new(plot_id).id(plot_id).show(ui, |plot_ui| {
                    plot_ui.line(Line::new("Wave", pts));
                });
            });
        })
    };

    let _ = step_plot(raw());
    ctx.data_mut(|d| {
        let mut st = d
            .get_temp::<crate::AccessState>(plot_id)
            .unwrap_or_default();
        st.export_modal.open = true;
        st.export_modal.options.width = 640;
        st.export_modal.options.height = 480;
        st.export_modal.gif_frames = 12;
        d.insert_temp(plot_id, st);
    });
    let _ = step_plot(raw());
    let out_open = step_plot(raw());
    let save_pos = out_open
        .platform_output
        .accesskit_update
        .as_ref()
        .and_then(|u| {
            u.nodes.iter().find_map(|(_, n)| {
                n.label()
                    .is_some_and(|l| l.contains("Save GIF"))
                    .then(|| n.bounds())
                    .flatten()
                    .map(|b| egui::pos2(((b.x0 + b.x1) * 0.5) as f32, ((b.y0 + b.y1) * 0.5) as f32))
            })
        })
        .expect("Save GIF button in standalone Plot::show modal");

    let click = |pressed: bool| {
        let mut r = raw();
        r.events = vec![
            egui::Event::PointerMoved(save_pos),
            egui::Event::PointerButton {
                pos: save_pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            },
        ];
        r
    };
    let _ = step_plot(click(true));
    let _ = step_plot(click(false));
    let active_after_click = ctx
        .data(|d| d.get_temp::<crate::AccessState>(plot_id))
        .is_some_and(|st| st.export_modal.gif_job.is_active());
    assert!(
        active_after_click,
        "Standalone Plot::show must start async GIF job without blocking inline"
    );

    for _ in 0..250 {
        let still_active = ctx
            .data(|d| d.get_temp::<crate::AccessState>(plot_id))
            .is_some_and(|st| st.export_modal.gif_job.is_active());
        if !still_active {
            break;
        }
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::sleep(std::time::Duration::from_millis(10));
        let _ = step_plot(raw());
    }
    let final_status = ctx
        .data(|d| d.get_temp::<crate::AccessState>(plot_id))
        .and_then(|st| st.export_modal.status_message);
    assert_eq!(
        final_status.as_deref(),
        Some("GIF animation saved successfully.")
    );
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn wasm_modal_gif_job_handle_steps_incrementally_and_cancels() {
    let ctx = egui::Context::default();
    let mut handle = ModalGifJobHandle::default();
    let mut status = None;
    let opts = ExportOptions {
        width: 120,
        height: 90,
        ..Default::default()
    };
    let frames = crate::export::sample_progressive_frames(
        &[("W".to_string(), vec![[0.0, 0.0], [1.0, 1.0], [2.0, 0.5]])],
        3,
    );
    handle.start(&ctx, frames, &opts, 15, &mut status);
    assert_eq!(handle.progress(), Some((0, 3)));
    handle.poll(&ctx, "w.gif", &mut status);
    assert_eq!(handle.progress(), Some((1, 3)));
    assert!(handle.cancel());
    assert_eq!(handle.progress(), None);
}
