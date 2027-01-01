use crate::accessibility::{clear_test_announcements, is_tooltip_dismissed, AccessibleHoverText};
use crate::reflective_ui::AnimatedSlider;
use eframe::egui;

use super::{escape_key_events, raw_frame_input};

mod popover_reflow_tests;

fn run_modal_escape_frame(
    ctx: &egui::Context,
    is_open: &mut bool,
    events: Vec<egui::Event>,
) -> (egui::Id, bool) {
    let mut btn_state = (egui::Id::NULL, false);
    let _ = gui_framework::headless::run(ctx, raw_frame_input(None, events), |ctx| {
        plot_workbench::ModalLifecycle::new(egui::Id::unique("test_modal_escape")).show(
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
    gui_framework::headless::run_central(ctx, raw_frame_input(hover, events), |ui| {
        ui.add(AnimatedSlider::new(val, 0.0..=5.0).text("gain"));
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
            target_tree: eframe::egui::accesskit::TreeId::ROOT,
            target_node: reset_ak_id,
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

fn assert_dialog_node(out: &egui::FullOutput, expected_label: &str, expected_modal: bool) {
    let ak = out
        .platform_output
        .accesskit_update
        .as_ref()
        .expect("AccessKit update expected");
    let found = ak.nodes.iter().find(|(_, n)| {
        n.role() == egui::accesskit::Role::Dialog
            && n.is_modal() == expected_modal
            && n.label() == Some(expected_label)
    });
    assert!(
        found.is_some(),
        "Expected Role::Dialog(modal={expected_modal}, label={expected_label:?}) in AccessKit tree"
    );
}

/// Runs `show` twice, since a new window is measured invisibly on its first frame.
fn run_settled(ctx: &egui::Context, mut show: impl FnMut(&egui::Context)) -> egui::FullOutput {
    let _ = gui_framework::headless::run(ctx, raw_frame_input(None, Vec::new()), &mut show);
    gui_framework::headless::run(ctx, raw_frame_input(None, Vec::new()), &mut show)
}

#[test]
fn test_custom_header_modals_emit_dialog_role_and_names() {
    let ctx_palette = egui::Context::default();
    ctx_palette.enable_accesskit();
    let mut palette = crate::command_palette::CommandPalette::default();
    palette.open();
    let out_palette = run_settled(&ctx_palette, |ctx| {
        let _ = palette.show(ctx, &[]);
    });
    assert_dialog_node(&out_palette, "Command Palette", true);

    let ctx_gallery = egui::Context::default();
    ctx_gallery.enable_accesskit();
    let mut cards = crate::starter_gallery::get_all_starter_cards();
    if cards.is_empty() {
        cards.push(crate::starter_gallery::StarterCard {
            id: "test_starter",
            title: "Test Starter",
            description: "Synthetic starter card for core-only builds",
            category: "Test",
            icon: "*",
            domain: "physics",
            tool_name: None,
            preset_json: None,
        });
    }
    let challenges = crate::starter_gallery::get_all_challenge_cards();
    let mut gallery_open = true;
    let out_gallery = run_settled(&ctx_gallery, |ctx| {
        let _ = crate::starter_gallery::show_starter_gallery_with_challenges(
            ctx,
            "test_gallery",
            &cards,
            &challenges,
            &mut gallery_open,
        );
    });
    assert_dialog_node(&out_gallery, "Starter Template Gallery", true);

    let ctx_help = egui::Context::default();
    ctx_help.enable_accesskit();
    let mut help_open = true;
    let mut char_shortcuts = true;
    let mut motion = crate::app::MotionPreference::System;
    let out_help = run_settled(&ctx_help, |ctx| {
        crate::app::ui_panels::render_help_window_with_preferences(
            ctx,
            &mut help_open,
            &mut char_shortcuts,
            &mut motion,
        );
    });
    assert_dialog_node(&out_help, "Keyboard Shortcuts", true);
}

#[cfg(feature = "physics")]
#[test]
fn test_pane_starter_gallery_restores_trigger_focus_on_closed_frame() {
    let ctx = egui::Context::default();
    let mut fw = crate::framework::SimulationFramework::new("fluid_dynamics");
    let mut trigger_id = egui::Id::NULL;

    let run = |fw: &mut crate::framework::SimulationFramework,
               events: Vec<egui::Event>,
               trigger_id: &mut egui::Id| {
        let _ = gui_framework::headless::run(&ctx, raw_frame_input(None, events), |ctx| {
            ctx.root_ui(|root_ui| {
                egui::Panel::top("starter_trigger_bar").show(root_ui, |ui| {
                    *trigger_id = ui.button("Open Starter Gallery").id;
                })
            });
            fw.show(ctx, "fluid_dynamics");
        });
    };

    run(&mut fw, Vec::new(), &mut trigger_id);
    ctx.memory_mut(|m| m.request_focus(trigger_id));
    run(&mut fw, Vec::new(), &mut trigger_id);
    assert_eq!(ctx.memory(|m| m.focused()), Some(trigger_id));

    fw.show_starter_gallery = true;
    run(&mut fw, Vec::new(), &mut trigger_id);
    run(&mut fw, Vec::new(), &mut trigger_id);
    assert!(fw.show_starter_gallery);
    assert_ne!(ctx.memory(|m| m.focused()), Some(trigger_id));

    run(&mut fw, escape_key_events(), &mut trigger_id);
    assert!(!fw.show_starter_gallery);
    run(&mut fw, Vec::new(), &mut trigger_id);
    assert_eq!(
        ctx.memory(|m| m.focused()),
        Some(trigger_id),
        "Closing pane starter gallery must restore focus to trigger on the closed frame"
    );
}

struct StackedOverlayState {
    popover_open: bool,
    modal_open: bool,
    trigger_id: egui::Id,
}

fn run_stacked_popover_modal_frame(
    ctx: &egui::Context,
    events: Vec<egui::Event>,
    state: &mut StackedOverlayState,
) -> bool {
    let mut escape_remaining = false;
    let _ = gui_framework::headless::run(ctx, raw_frame_input(None, events), |ctx| {
        ctx.root_ui(|root_ui| {
            egui::CentralPanel::default().show(root_ui, |ui| {
                state.trigger_id = ui.button("Accessibility Trigger").id;
            })
        });
        plot_workbench::ModalLifecycle::new(egui::Id::unique("stacked_popover_modal"))
            .title("Stacked Modal")
            .show(ctx, &mut state.modal_open, |ui, _| {
                let _ = ui.button("Modal OK");
            });
        crate::accessibility::popover::render_accessibility_popover(ctx, &mut state.popover_open);
        escape_remaining = ctx.input(|i| i.key_pressed(egui::Key::Escape));
    });
    escape_remaining
}

#[test]
fn test_stacked_modal_and_accessibility_popover_escape_priority() {
    let ctx = egui::Context::default();
    let mut st = StackedOverlayState {
        popover_open: false,
        modal_open: false,
        trigger_id: egui::Id::NULL,
    };

    run_stacked_popover_modal_frame(&ctx, Vec::new(), &mut st);
    ctx.memory_mut(|m| m.request_focus(st.trigger_id));
    run_stacked_popover_modal_frame(&ctx, Vec::new(), &mut st);

    st.popover_open = true;
    run_stacked_popover_modal_frame(&ctx, Vec::new(), &mut st);
    st.modal_open = true;
    run_stacked_popover_modal_frame(&ctx, Vec::new(), &mut st);

    run_stacked_popover_modal_frame(&ctx, escape_key_events(), &mut st);
    assert!(!st.modal_open, "First Escape must close the stacked modal");
    assert!(
        st.popover_open,
        "First Escape must keep Accessibility & Speech popover open"
    );

    let escape_remaining = run_stacked_popover_modal_frame(&ctx, escape_key_events(), &mut st);
    assert!(
        !st.popover_open,
        "Second Escape must dismiss Accessibility & Speech popover"
    );
    assert!(
        !escape_remaining,
        "Popover must consume Key::Escape on dismissal"
    );
    assert_eq!(
        ctx.memory(|m| m.focused()),
        Some(st.trigger_id),
        "Popover Escape dismissal must restore focus to trigger"
    );
}

#[test]
fn test_accessibility_popover_dialog_semantics_close_button_and_focus_restore() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut popover_open = false;
    let mut trigger_id = egui::Id::NULL;

    let run = |events: Vec<egui::Event>,
               popover_open: &mut bool,
               trigger_id: &mut egui::Id|
     -> egui::FullOutput {
        gui_framework::headless::run(&ctx, raw_frame_input(None, events), |ctx| {
            ctx.root_ui(|root_ui| {
                egui::CentralPanel::default().show(root_ui, |ui| {
                    *trigger_id = ui.button("Open Accessibility").id;
                })
            });
            crate::accessibility::popover::render_accessibility_popover(ctx, popover_open);
        })
    };

    let _ = run(Vec::new(), &mut popover_open, &mut trigger_id);
    ctx.memory_mut(|m| m.request_focus(trigger_id));
    let _ = run(Vec::new(), &mut popover_open, &mut trigger_id);

    popover_open = true;
    let _ = run(Vec::new(), &mut popover_open, &mut trigger_id);
    let out = run(Vec::new(), &mut popover_open, &mut trigger_id);
    assert_dialog_node(&out, "Accessibility & Speech", false);

    let (close_node_id, _) = find_ak_button_node(&out, "Close");
    let ak = out.platform_output.accesskit_update.as_ref().unwrap();
    assert_eq!(
        ak.focus, close_node_id,
        "Popover must focus Close after sizing pass"
    );
    assert_ne!(ctx.memory(|m| m.focused()), Some(trigger_id));
    let (_, close_node) = ak
        .nodes
        .iter()
        .find(|(id, _)| *id == close_node_id)
        .unwrap();
    assert!(close_node.supports_action(egui::accesskit::Action::Focus));
    ctx.memory_mut(|m| m.request_focus(trigger_id));
    let _ = run(Vec::new(), &mut popover_open, &mut trigger_id);
    assert_eq!(
        ctx.memory(|m| m.focused()),
        Some(trigger_id),
        "Later frames keep user focus"
    );

    let _ = run(ak_click(close_node_id), &mut popover_open, &mut trigger_id);
    assert!(!popover_open, "Clicking Close button must dismiss popover");
    assert_eq!(
        ctx.memory(|m| m.focused()),
        Some(trigger_id),
        "Clicking Close button must restore focus to trigger"
    );
}

#[test]
fn test_theory_portal_respects_active_modal_and_closes_after_modal_dismissal() {
    let ctx = egui::Context::default();
    let mut fw = crate::framework::SimulationFramework::new("physics");
    fw.show_theory_portal = true;
    let mut modal_open = true;

    let run = |fw: &mut crate::framework::SimulationFramework,
               modal_open: &mut bool,
               events: Vec<egui::Event>| {
        let _ = gui_framework::headless::run(&ctx, raw_frame_input(None, events), |ctx| {
            plot_workbench::ModalLifecycle::new(egui::Id::unique("theory_portal_blocking_modal"))
                .title("Blocking Modal")
                .show(ctx, modal_open, |ui, _| {
                    let _ = ui.button("Dismiss");
                });
            fw.show(ctx, "physics");
        });
    };

    run(&mut fw, &mut modal_open, Vec::new());
    run(&mut fw, &mut modal_open, Vec::new());
    assert!(modal_open && fw.show_theory_portal);

    run(&mut fw, &mut modal_open, escape_key_events());
    assert!(!modal_open, "First Escape must close active modal");
    assert!(
        fw.show_theory_portal,
        "Theory portal must stay open when first Escape closes a modal"
    );

    run(&mut fw, &mut modal_open, escape_key_events());
    assert!(
        !fw.show_theory_portal,
        "Second Escape must close Theory portal cleanly after modal closed on prior pass"
    );
}

fn ak_click(target_node: egui::accesskit::NodeId) -> Vec<egui::Event> {
    vec![egui::Event::AccessKitActionRequest(
        egui::accesskit::ActionRequest {
            action: egui::accesskit::Action::Click,
            target_tree: egui::accesskit::TreeId::ROOT,
            target_node,
            data: None,
        },
    )]
}
