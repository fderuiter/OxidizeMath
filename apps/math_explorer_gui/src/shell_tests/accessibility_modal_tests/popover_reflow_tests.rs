use eframe::egui;

use super::{ak_click, find_ak_button_node};
use crate::shell_tests::{escape_key_events, raw_frame_input};

#[test]
fn test_menu_bar_pinned_popover_restores_focus_on_escape_and_close() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut open = false;
    let run = |events, open: &mut bool| {
        gui_framework::headless::run(&ctx, raw_frame_input(None, events), |ctx| {
            ctx.root_ui(|r| {
                egui::Panel::top("a11y_menu_bar").show(r, |ui| {
                    crate::accessibility::popover::render_menu_bar_accessibility_button(
                        ui, open, ctx,
                    );
                });
            });
            crate::accessibility::popover::render_accessibility_popover(ctx, open);
        })
    };
    let (menu_id, _) = find_ak_button_node(&run(Vec::new(), &mut open), "Accessibility");
    for use_esc in [true, false] {
        let _ = run(ak_click(menu_id), &mut open);
        let menu_out = run(Vec::new(), &mut open);
        let pin_id = menu_out
            .platform_output
            .accesskit_update
            .as_ref()
            .unwrap()
            .nodes
            .iter()
            .find_map(|(id, n)| {
                n.label()
                    .is_some_and(|l| l.contains("Pin Floating"))
                    .then_some(*id)
            })
            .expect("Pin Floating checkbox");
        let _ = run(ak_click(pin_id), &mut open);
        assert!(open, "Pin checkbox must open floating popover");
        let out = run(Vec::new(), &mut open);
        let (close_id, _) = find_ak_button_node(&out, "Close");
        assert_eq!(
            out.platform_output.accesskit_update.as_ref().unwrap().focus,
            close_id,
            "Pinned popover must move initial focus to Close after sizing pass"
        );
        let dismiss_ev = if use_esc {
            escape_key_events()
        } else {
            ak_click(close_id)
        };
        let _ = run(dismiss_ev, &mut open);
        assert!(!open, "Dismissing pinned popover must close it");
        let after = run(Vec::new(), &mut open);
        assert_eq!(
            after
                .platform_output
                .accesskit_update
                .as_ref()
                .unwrap()
                .focus,
            menu_id,
            "Dismissing menu-pinned popover must restore focus to menu bar Accessibility button"
        );
    }
}

#[test]
fn test_accessibility_popover_320x256_reflow_and_vertical_scroll() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut open = true;
    let run_320 = |open: &mut bool| {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(320.0, 256.0),
            )),
            focused: true,
            ..Default::default()
        };
        gui_framework::headless::run(&ctx, input, |ctx| {
            crate::accessibility::popover::render_accessibility_popover(ctx, open);
        })
    };
    let _ = run_320(&mut open);
    let out = run_320(&mut open);
    let ak = out.platform_output.accesskit_update.as_ref().unwrap();
    let rect = ctx
        .memory(|m| m.area_rect(egui::Id::unique("accessibility_speech_popover")))
        .expect("Popover area rect");
    assert!(
        rect.min.x >= 0.0 && rect.max.x <= 320.0 && rect.max.y <= 256.0,
        "Popover overflowed 320x256 viewport: {rect:?}"
    );
    assert!(
        ak.nodes
            .iter()
            .any(|(_, n)| n.role() == egui::accesskit::Role::ScrollBar),
        "320x256 popover must expose vertical scroll bar"
    );
    for (_, n) in &ak.nodes {
        if matches!(
            n.role(),
            egui::accesskit::Role::Button
                | egui::accesskit::Role::CheckBox
                | egui::accesskit::Role::Slider
        ) {
            let b = n.bounds().expect("Control bounds");
            assert!(
                b.x0 >= 0.0 && b.x1 <= 320.0,
                "Control {:?} overflowed 320px width: {b:?}",
                n.label()
            );
        }
    }
}
