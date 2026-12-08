use crate::accessibility::{clear_test_announcements, is_tooltip_dismissed, AccessibleHoverText};
use crate::reflective_ui::AnimatedSlider;
use eframe::egui;

use super::{escape_key_events, raw_frame_input};

fn run_modal_escape_frame(
    ctx: &egui::Context,
    is_open: &mut bool,
    events: Vec<egui::Event>,
) -> (egui::Id, bool) {
    let mut btn_state = (egui::Id::NULL, false);
    let _ = ctx.run(raw_frame_input(None, events), |ctx| {
        plot_workbench::ModalLifecycle::new("test_modal_escape").show(
            ctx,
            is_open,
            |ui, modal_ctx| {
                let resp = ui
                    .button("Modal Action")
                    .accessible_hover_text("Modal action tooltip");
                btn_state = (resp.id, resp.has_focus());
                if ui.button("Close").clicked() {
                    modal_ctx.close();
                }
            },
        );
    });
    btn_state
}

#[test]
fn test_escape_inside_modal_lifecycle_dismisses_tooltip_and_keeps_modal_open() {
    let ctx = egui::Context::default();
    clear_test_announcements();
    let mut is_open = true;

    let _ = run_modal_escape_frame(&ctx, &mut is_open, Vec::new());
    let (btn_id, _) = run_modal_escape_frame(&ctx, &mut is_open, Vec::new());
    let (_, focused) = run_modal_escape_frame(&ctx, &mut is_open, Vec::new());
    assert!(focused);
    assert!(is_open);
    assert!(egui::Tooltip::was_tooltip_open_last_frame(&ctx, btn_id));

    let (_, focused_after_first_esc) =
        run_modal_escape_frame(&ctx, &mut is_open, escape_key_events());
    assert!(
        is_open,
        "First Escape must dismiss only the active tooltip and keep ModalLifecycle open"
    );
    assert!(focused_after_first_esc);
    assert!(is_tooltip_dismissed(&ctx, btn_id));

    let _ = run_modal_escape_frame(&ctx, &mut is_open, escape_key_events());
    assert!(
        !is_open,
        "Second Escape after tooltip dismissal must close ModalLifecycle"
    );
}

fn run_slider_popover_frame(
    ctx: &egui::Context,
    val: &mut f64,
    hover: Option<egui::Pos2>,
    events: Vec<egui::Event>,
) -> egui::FullOutput {
    ctx.run(raw_frame_input(hover, events), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.add(AnimatedSlider::new(val, 0.0..=5.0).text("gain"));
        });
    })
}

fn find_ak_button_node(
    out: &egui::FullOutput,
    label_needle: &str,
) -> (egui::accesskit::NodeId, egui::Pos2) {
    let ak = out
        .platform_output
        .accesskit_update
        .as_ref()
        .expect("AccessKit tree");
    ak.nodes
        .iter()
        .find_map(|(id, n)| {
            (n.role() == egui::accesskit::Role::Button
                && n.label().is_some_and(|l| l.contains(label_needle)))
            .then(|| {
                n.bounds().map(|b| {
                    (
                        *id,
                        egui::pos2(((b.x0 + b.x1) * 0.5) as f32, ((b.y0 + b.y1) * 0.5) as f32),
                    )
                })
            })
            .flatten()
        })
        .unwrap_or_else(|| panic!("Expected button '{label_needle}'"))
}

#[test]
fn test_escape_inside_slider_settings_popup_dismisses_tooltip_and_keeps_popup_open() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    clear_test_announcements();
    let mut val = 1.0_f64;

    let out0 = run_slider_popover_frame(&ctx, &mut val, None, Vec::new());
    let (_, gear_center) = find_ak_button_node(&out0, "Configure range and animation");
    let click = vec![
        egui::Event::PointerButton {
            pos: gear_center,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        },
        egui::Event::PointerButton {
            pos: gear_center,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        },
    ];
    let _ = run_slider_popover_frame(&ctx, &mut val, Some(gear_center), click);
    assert!(egui::Popup::is_any_open(&ctx));

    let out_open = run_slider_popover_frame(&ctx, &mut val, None, Vec::new());
    let (reset_ak_id, _) = find_ak_button_node(&out_open, "Reset defaults");
    let focus_ev = vec![egui::Event::AccessKitActionRequest(
        egui::accesskit::ActionRequest {
            action: egui::accesskit::Action::Focus,
            target: reset_ak_id,
            data: None,
        },
    )];
    let _ = run_slider_popover_frame(&ctx, &mut val, None, focus_ev);
    let reset_btn_id = ctx.memory(|m| m.focused()).expect("Reset defaults focused");
    let _ = run_slider_popover_frame(&ctx, &mut val, None, Vec::new());
    assert!(egui::Tooltip::was_tooltip_open_last_frame(
        &ctx,
        reset_btn_id
    ));

    let _ = run_slider_popover_frame(&ctx, &mut val, None, escape_key_events());
    assert!(
        egui::Popup::is_any_open(&ctx),
        "First Escape must dismiss tooltip without closing Slider Settings popup"
    );
    assert!(is_tooltip_dismissed(&ctx, reset_btn_id));
    assert_eq!(ctx.memory(|m| m.focused()), Some(reset_btn_id));

    let _ = run_slider_popover_frame(&ctx, &mut val, None, escape_key_events());
    assert!(!egui::Popup::is_any_open(&ctx));
}
