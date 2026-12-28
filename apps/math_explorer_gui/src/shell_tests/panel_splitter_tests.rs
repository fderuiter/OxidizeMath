#![cfg_attr(any(), verified(opt_out = "tests"))]

use crate::accessibility::{all_announcements, clear_test_announcements};
use crate::framework::{
    panel_splitter_id, PaneBottomPanel, PaneSidePanel, PANEL_SPLITTER_COARSE_STEP,
    PANEL_SPLITTER_FINE_STEP,
};
use eframe::egui;

fn screen_raw(events: Vec<egui::Event>) -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1200.0, 800.0),
        )),
        events,
        ..Default::default()
    }
}

fn key_evt(key: egui::Key, modifiers: egui::Modifiers) -> egui::Event {
    egui::Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers,
    }
}

fn click_events(pos: egui::Pos2) -> Vec<egui::Event> {
    vec![
        egui::Event::PointerMoved(pos),
        egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        },
        egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        },
    ]
}

fn splitter_nodes(out: &egui::FullOutput) -> Vec<(egui::accesskit::NodeId, egui::accesskit::Node)> {
    out.platform_output
        .accesskit_update
        .as_ref()
        .map_or_else(Vec::new, |upd| {
            upd.nodes
                .iter()
                .filter(|(_, n)| n.role() == egui::accesskit::Role::Splitter)
                .map(|(id, n)| (*id, n.clone()))
                .collect()
        })
}

fn run_side_panel_frame(
    ctx: &egui::Context,
    panel_id: egui::Id,
    events: Vec<egui::Event>,
) -> (egui::FullOutput, f32) {
    let mut width = 0.0;
    let out = gui_framework::headless::run_central(ctx, screen_raw(events), |ui| {
        let resp = PaneSidePanel::left(panel_id)
            .default_width(240.0)
            .min_width(120.0)
            .show_inside(ui, |ui| {
                ui.label("Controls");
            });
        width = resp.response.rect.width();
        egui::CentralPanel::default().show(ui, |ui| {
            ui.label("Canvas");
        });
    });
    (out, width)
}

#[test]
fn test_pane_side_panel_keyboard_resize_cap_reset_and_live_announcement() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let panel_id = egui::Id::unique("test_kb_side_panel");
    let splitter_id = panel_splitter_id(panel_id);

    let (out, initial_w) = run_side_panel_frame(&ctx, panel_id, Vec::new());
    let splitters = splitter_nodes(&out);
    assert_eq!(
        splitters.len(),
        1,
        "PaneSidePanel must expose exactly one Role::Splitter"
    );
    let (_, node) = &splitters[0];
    assert!(node.supports_action(egui::accesskit::Action::Increment));
    assert!(node.supports_action(egui::accesskit::Action::Decrement));
    assert!(node.supports_action(egui::accesskit::Action::SetValue));

    ctx.memory_mut(|m| m.request_focus(splitter_id));
    clear_test_announcements();
    let _ = run_side_panel_frame(
        &ctx,
        panel_id,
        vec![key_evt(egui::Key::ArrowRight, egui::Modifiers::NONE)],
    );
    let (_, after_coarse) = run_side_panel_frame(&ctx, panel_id, Vec::new());
    assert!((after_coarse - (initial_w + PANEL_SPLITTER_COARSE_STEP)).abs() <= 2.0);
    assert!(ctx.memory(|m| m.has_focus(splitter_id)));
    assert!(all_announcements()
        .iter()
        .any(|(msg, _)| msg.contains("px")));

    let _ = run_side_panel_frame(
        &ctx,
        panel_id,
        vec![key_evt(egui::Key::ArrowRight, egui::Modifiers::SHIFT)],
    );
    let (_, after_fine) = run_side_panel_frame(&ctx, panel_id, Vec::new());
    assert!((after_fine - (after_coarse + PANEL_SPLITTER_FINE_STEP)).abs() <= 2.0);

    let _ = run_side_panel_frame(
        &ctx,
        panel_id,
        vec![key_evt(egui::Key::Home, egui::Modifiers::NONE)],
    );
    let (_, after_reset) = run_side_panel_frame(&ctx, panel_id, Vec::new());
    assert!((after_reset - 240.0).abs() <= 2.0);
}

#[test]
fn test_pane_side_panel_accesskit_actions_and_single_pointer_nudge_buttons() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let panel_id = egui::Id::unique("test_ak_side_panel");
    let splitter_id = panel_splitter_id(panel_id);

    ctx.memory_mut(|m| m.request_focus(splitter_id));
    let _ = run_side_panel_frame(&ctx, panel_id, Vec::new());
    let (out, initial_w) = run_side_panel_frame(&ctx, panel_id, Vec::new());
    let (ak_id, _) = splitter_nodes(&out)[0].clone();

    let _ = run_side_panel_frame(
        &ctx,
        panel_id,
        vec![egui::Event::AccessKitActionRequest(
            egui::accesskit::ActionRequest {
                action: egui::accesskit::Action::SetValue,
                target_tree: eframe::egui::accesskit::TreeId::ROOT,
                target_node: ak_id,
                data: Some(egui::accesskit::ActionData::NumericValue(300.0)),
            },
        )],
    );
    let (out_after_set, after_set) = run_side_panel_frame(&ctx, panel_id, Vec::new());
    assert!((after_set - 300.0).abs() <= 2.0);
    assert!(after_set > initial_w);

    let upd = out_after_set
        .platform_output
        .accesskit_update
        .as_ref()
        .unwrap();
    let (_, inc_btn) = upd
        .nodes
        .iter()
        .find(|(_, n)| {
            n.role() == egui::accesskit::Role::Button
                && n.label().is_some_and(|l| l.starts_with("Increase "))
        })
        .expect("Focused panel splitter must expose Increase single-pointer button");
    let b = inc_btn.bounds().expect("button bounds");
    let center = egui::pos2(((b.x0 + b.x1) * 0.5) as f32, ((b.y0 + b.y1) * 0.5) as f32);
    let _ = run_side_panel_frame(&ctx, panel_id, click_events(center));
    let (_, after_click) = run_side_panel_frame(&ctx, panel_id, Vec::new());
    assert!(
        after_click > after_set,
        "Clicking single-pointer Increase button must widen panel without dragging"
    );
}

#[test]
fn test_pane_bottom_panel_and_issues_panel_keyboard_and_modal_guard() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let panel_id = egui::Id::unique("test_kb_bottom_panel");
    let splitter_id = panel_splitter_id(panel_id);

    let run_bottom = |events: Vec<egui::Event>, show_modal: bool| {
        let mut height = 0.0;
        let out = gui_framework::headless::run(&ctx, screen_raw(events), |c| {
            c.root_ui(|root_ui| {
                egui::CentralPanel::default().show(root_ui, |ui| {
                    let resp = PaneBottomPanel::bottom(panel_id)
                        .default_height(180.0)
                        .height_range(120.0..=360.0)
                        .splitter_label("Test bottom panel resize handle")
                        .show_inside(ui, |ui| {
                            ui.label("Bottom content");
                        });
                    height = resp.response.rect.height();
                })
            });
            if show_modal {
                let _ = egui::Modal::new(egui::Id::unique("blocking_modal")).show(c, |ui| {
                    ui.label("Modal open");
                });
            }
        });
        (out, height)
    };

    let (out, initial_h) = run_bottom(Vec::new(), false);
    assert_eq!(splitter_nodes(&out).len(), 1);

    ctx.memory_mut(|m| m.request_focus(splitter_id));
    let _ = run_bottom(
        vec![key_evt(egui::Key::ArrowUp, egui::Modifiers::NONE)],
        false,
    );
    let (_, after_up) = run_bottom(Vec::new(), false);
    assert!(
        after_up > initial_h,
        "ArrowUp must increase bottom panel height"
    );

    let _ = run_bottom(Vec::new(), true);
    let _ = run_bottom(
        vec![key_evt(egui::Key::ArrowUp, egui::Modifiers::NONE)],
        true,
    );
    let (_, after_modal_up) = run_bottom(Vec::new(), false);
    assert!(
        (after_modal_up - after_up).abs() <= 1.0,
        "Open modal must block splitter keyboard resizing"
    );
}

#[test]
fn test_issues_panel_keyboard_resize_and_side_panel_35_percent_cap() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut events = Vec::new();
    let (mut e, mut w, mut i, mut show) = (true, true, true, true);
    let mut run_issues = |evts: Vec<egui::Event>| {
        gui_framework::headless::run(&ctx, screen_raw(evts), |c| {
            c.root_ui(|ui| {
                crate::app::ui_panels::render_issues_panel(
                    ui,
                    &mut events,
                    &mut e,
                    &mut w,
                    &mut i,
                    &mut show,
                )
            });
        })
    };
    let out = run_issues(Vec::new());
    let splitters = splitter_nodes(&out);
    assert_eq!(
        splitters.len(),
        1,
        "issues_panel must expose exactly one Role::Splitter"
    );
    let issues_panel_id = egui::Id::unique("issues_panel");
    let issues_state_id = egui::ViewportId::ROOT.root_ui_id().with(issues_panel_id);
    let panel_height = || {
        egui::containers::panel::PanelState::load(&ctx, issues_state_id)
            .unwrap()
            .outer_rect
            .height()
    };
    let before_h = panel_height();
    let issues_splitter = panel_splitter_id(issues_panel_id);
    ctx.memory_mut(|m| m.request_focus(issues_splitter));
    let _ = run_issues(vec![key_evt(egui::Key::ArrowUp, egui::Modifiers::NONE)]);
    let after_h = panel_height();
    assert!(
        after_h > before_h,
        "ArrowUp must expand Issues & Diagnostics panel"
    );

    let side_ctx = egui::Context::default();
    let side_id = egui::Id::unique("cap_check_side_panel");
    let side_splitter = panel_splitter_id(side_id);
    let _ = run_side_panel_frame(&side_ctx, side_id, Vec::new());
    side_ctx.memory_mut(|m| m.request_focus(side_splitter));
    for _ in 0..20 {
        let _ = run_side_panel_frame(
            &side_ctx,
            side_id,
            vec![key_evt(egui::Key::ArrowRight, egui::Modifiers::NONE)],
        );
    }
    let (_, capped_w) = run_side_panel_frame(&side_ctx, side_id, Vec::new());
    assert!(
        capped_w <= 1200.0 * crate::framework::MAX_PANE_SIDE_PANEL_WIDTH_RATIO + 1.0,
        "PaneSidePanel splitter must enforce 35% cap (got {capped_w})"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_render_panel_splitter_and_plot_axis_slider_preview_png() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let out_path = std::env::temp_dir().join("panel_splitter_and_axis_slider_preview.png");
    let side_id = egui::Id::unique("preview_side_panel");
    let side_splitter = panel_splitter_id(side_id);
    let mut frame_idx = 0usize;
    crate::test_rasterizer::render_ui_to_png(
        crate::app::ThemeMode::Dark,
        [1024, 640],
        &out_path,
        |ui| {
            if frame_idx == 0 {
                ui.ctx().memory_mut(|m| m.request_focus(side_splitter));
            }
            frame_idx += 1;
            PaneSidePanel::left(side_id)
                .default_width(240.0)
                .min_width(140.0)
                .show_inside(ui, |ui| {
                    ui.heading("Controls");
                    ui.label("Focusable panel splitter preview");
                });
            egui::CentralPanel::default().show(ui, |ui| {
                egui_plot::Plot::new("preview_axis_slider_plot")
                    .x_axis_label("Time t")
                    .y_axis_label("Amplitude")
                    .show(ui, |plot_ui| {
                        let pts: Vec<[f64; 2]> = (0..=80)
                            .map(|k| {
                                let x = k as f64 * 0.1;
                                [x, x.sin()]
                            })
                            .collect();
                        plot_ui.line(egui_plot::Line::new("sin(t)", pts));
                    });
            });
        },
    );
    assert!(out_path.exists(), "Preview PNG must be rendered");
}
