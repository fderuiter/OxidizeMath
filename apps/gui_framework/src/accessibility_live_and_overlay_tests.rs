#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::dom_overlay::{
    install_accesskit_dom_overlay, project_accesskit_update, queue_click_action,
    queue_focus_action, queue_numeric_value_action,
};
use super::*;
use eframe::egui;

fn screen_input() -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1024.0, 768.0),
        )),
        focused: true,
        ..Default::default()
    }
}

#[test]
fn test_twin_slot_separates_polite_and_assertive_channels() {
    let mut region = TwinSlotLiveRegion::new();
    region.dispatch_with_priority("Tab switched", false);
    assert_eq!(
        region.polite_slots[region.polite_active_slot],
        "Tab switched"
    );
    assert!(region.assertive_slots[0].is_empty() && region.assertive_slots[1].is_empty());

    region.dispatch_with_priority("Solver diverged", true);
    assert_eq!(
        region.assertive_slots[region.assertive_active_slot],
        "Solver diverged"
    );
    assert_eq!(
        region.polite_slots[region.polite_active_slot], "Tab switched",
        "Assertive dispatch must not clobber polite channel"
    );
    assert_eq!(
        region.slots[region.active_slot], "Solver diverged",
        "Unified active_slot view must still reflect latest announcement"
    );

    let prev_assertive_slot = region.assertive_active_slot;
    region.dispatch_with_priority("Solver diverged", true);
    assert_ne!(region.assertive_active_slot, prev_assertive_slot);
    assert!(region.assertive_slots[prev_assertive_slot].is_empty());
    assert_eq!(
        region.assertive_slots[region.assertive_active_slot],
        "Solver diverged"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_native_passes_mount_persistent_polite_status_and_assertive_alert_nodes() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    clear_test_announcements();

    let out = crate::headless::run(&ctx, screen_input(), |ctx| {
        sync_context_live_messages(ctx, true);
        announce_live_status(ctx, "Simulation ready");
        announce_live_assertive_status(ctx, "NaN divergence detected");
        sync_context_live_messages(ctx, false);
    });

    let ak = out
        .platform_output
        .accesskit_update
        .as_ref()
        .expect("AccessKit update expected");
    let has_polite_status = ak.nodes.iter().any(|(_, n)| {
        n.role() == egui::accesskit::Role::Status
            && n.live() == Some(egui::accesskit::Live::Polite)
            && n.is_live_atomic()
            && n.label() == Some("Simulation ready")
            && n.value() == Some("Simulation ready")
    });
    let has_assertive_alert = ak.nodes.iter().any(|(_, n)| {
        n.role() == egui::accesskit::Role::Alert
            && n.live() == Some(egui::accesskit::Live::Assertive)
            && n.is_live_atomic()
            && n.label() == Some("NaN divergence detected")
            && n.value() == Some("NaN divergence detected")
    });
    assert!(
        has_polite_status,
        "Persistent polite Role::Status live node must be mounted"
    );
    assert!(
        has_assertive_alert,
        "Persistent assertive Role::Alert live node must be mounted"
    );
}

#[test]
fn test_dom_overlay_projects_standard_widgets_and_custom_canvases() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut slider_val = 4.5_f64;
    let mut checked = false;

    let out = crate::headless::run_central(&ctx, screen_input(), |ui| {
        let _ = ui.button("Play Simulation");
        let _ = ui.add(egui::Slider::new(&mut slider_val, 0.0..=10.0).text("Barrier"));
        let _ = ui.checkbox(&mut checked, "Show Grid");
        let (_, resp) = ui.allocate_exact_size(
            egui::vec2(240.0, 160.0),
            egui::Sense::focusable_noninteractive(),
        );
        register_canvas_accessibility(
            ui,
            &resp,
            crate::accessibility::CanvasSemanticRole::GraphicsDocument,
            "Quantum Wavepacket Canvas",
            Some("t = 0.00 fs"),
        );
    });

    let ak = out
        .platform_output
        .accesskit_update
        .as_ref()
        .expect("AccessKit update expected");
    let specs = project_accesskit_update(ak, out.pixels_per_point);

    assert!(specs.iter().any(|s| {
        s.tag == "button" && s.label.contains("Play Simulation") && s.bounds_css.is_some()
    }));
    assert!(specs.iter().any(|s| {
        s.tag == "input"
            && s.input_type == Some("range")
            && s.label.contains("Barrier")
            && s.numeric_value.is_some()
    }));
    assert!(specs.iter().any(|s| {
        s.tag == "input"
            && s.input_type == Some("checkbox")
            && s.label.contains("Show Grid")
            && s.checked == Some(false)
    }));
    assert!(specs.iter().any(|s| {
        s.aria_role == Some("img")
            && s.label.contains("Quantum Wavepacket Canvas")
            && s.value.as_deref() == Some("t = 0.00 fs")
            && s.focusable
            && s.bounds_css.is_some()
    }));
}

#[test]
fn test_dom_overlay_projects_dialog_and_alert_dialog_roles() {
    let mut dialog = egui::accesskit::Node::new(egui::accesskit::Role::Dialog);
    dialog.set_label("Command Palette");
    dialog.set_modal();
    let mut alert_dialog = egui::accesskit::Node::new(egui::accesskit::Role::AlertDialog);
    alert_dialog.set_label("Unsaved Changes");
    let dialog_update = egui::accesskit::TreeUpdate {
        nodes: vec![
            (egui::accesskit::NodeId(100), dialog),
            (egui::accesskit::NodeId(101), alert_dialog),
        ],
        tree: None,
        tree_id: egui::accesskit::TreeId::ROOT,
        focus: egui::accesskit::NodeId(100),
    };
    let dialog_specs = project_accesskit_update(&dialog_update, 1.0);
    assert!(dialog_specs
        .iter()
        .any(|s| s.tag == "div" && s.aria_role == Some("dialog") && s.label == "Command Palette"));
    assert!(dialog_specs
        .iter()
        .any(|s| s.tag == "div" && s.aria_role == Some("dialog") && s.label == "Unsaved Changes"));
}

#[test]
fn test_dom_overlay_projects_disclosure_triangle_with_expanded_state() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let out = crate::headless::run_central(&ctx, screen_input(), |ui| {
        let _ = ui.button("Run Solver");
        egui::CollapsingHeader::new("Collapsed Section")
            .default_open(false)
            .show(ui, |ui| {
                ui.label("Hidden");
            });
        egui::CollapsingHeader::new("Expanded Section")
            .default_open(true)
            .show(ui, |ui| {
                ui.label("Visible");
            });
    });

    let ak = out
        .platform_output
        .accesskit_update
        .as_ref()
        .expect("AccessKit update expected");
    let specs = project_accesskit_update(ak, out.pixels_per_point);

    assert!(specs.iter().any(|s| {
        s.tag == "button"
            && s.input_type.is_none()
            && s.aria_role.is_none()
            && s.label.contains("Collapsed Section")
            && s.expanded == Some(false)
    }));
    assert!(specs.iter().any(|s| {
        s.tag == "button"
            && s.input_type.is_none()
            && s.aria_role.is_none()
            && s.label.contains("Expanded Section")
            && s.expanded == Some(true)
    }));
    assert!(specs
        .iter()
        .any(|s| { s.tag == "button" && s.label.contains("Run Solver") && s.expanded.is_none() }));
}

#[test]
fn test_dom_overlay_plugin_queues_focus_click_and_value_actions() {
    let ctx = egui::Context::default();
    install_accesskit_dom_overlay(&ctx);
    let mut clicks = 0usize;
    let mut slider_val = 2.0_f64;

    let out0 = crate::headless::run_central(&ctx, screen_input(), |ui| {
        if ui.button("Step Solver").clicked() {
            clicks += 1;
        }
        let _ = ui.add(egui::Slider::new(&mut slider_val, 0.0..=10.0).text("Gain"));
    });
    let ak0 = out0.platform_output.accesskit_update.as_ref().unwrap();
    let specs = project_accesskit_update(ak0, out0.pixels_per_point);
    let btn_spec = specs
        .iter()
        .find(|s| s.label.contains("Step Solver"))
        .expect("Step Solver button projected");
    let slider_spec = specs
        .iter()
        .find(|s| s.input_type == Some("range") && s.label.contains("Gain"))
        .expect("Gain slider projected");

    queue_focus_action(btn_spec.node_id);
    queue_click_action(btn_spec.node_id);
    queue_numeric_value_action(slider_spec.node_id, 7.5);

    let out1 = crate::headless::run_central(&ctx, screen_input(), |ui| {
        if ui.button("Step Solver").clicked() {
            clicks += 1;
        }
        let _ = ui.add(egui::Slider::new(&mut slider_val, 0.0..=10.0).text("Gain"));
    });

    assert_eq!(clicks, 1, "Queued DOM click must activate egui button");
    assert!(
        (slider_val - 7.5).abs() < 1e-6,
        "Queued DOM SetValue must update slider"
    );
    let ak1 = out1.platform_output.accesskit_update.as_ref().unwrap();
    assert_eq!(
        ak1.focus, btn_spec.node_id,
        "Queued DOM focus must move egui focus"
    );
}

#[test]
fn test_opt_in_browser_speech_defaults_off_and_cancels_on_mute_pause_blur_webgl() {
    crate::audio::reset_browser_speech_for_test();
    let ctx = egui::Context::default();
    ctx.options_mut(|o| o.screen_reader = false);

    assert!(!crate::audio::is_browser_speech_enabled());
    assert!(!ctx.options(|o| o.screen_reader));

    let json = serde_json::to_string(&crate::audio::AcousticSettings::default()).unwrap();
    assert!(!json.contains("speech"));
    assert!(serde_json::from_str::<crate::audio::AcousticSettings>(
        r#"{"gain":0.5,"pitch_scale":1.0,"browser_speech":true}"#
    )
    .is_err());

    crate::audio::set_browser_speech_enabled(&ctx, true);
    assert!(crate::audio::is_browser_speech_enabled());
    assert!(ctx.options(|o| o.screen_reader));

    let before_pause = crate::audio::speech_cancel_count();
    crate::audio::notify_playback_paused();
    assert!(crate::audio::speech_cancel_count() > before_pause);

    let before_blur = crate::audio::speech_cancel_count();
    crate::audio::notify_window_blurred();
    assert!(crate::audio::speech_cancel_count() > before_blur);

    let before_mute = crate::audio::speech_cancel_count();
    crate::audio::set_muted_from_user_gesture_target(true);
    crate::audio::sync_browser_speech_option(&ctx);
    assert!(crate::audio::speech_cancel_count() > before_mute);
    assert!(!crate::audio::is_browser_speech_enabled());
    assert!(!ctx.options(|o| o.screen_reader));

    crate::audio::set_browser_speech_enabled(&ctx, true);
    let before_webgl = crate::audio::speech_cancel_count();
    crate::audio::on_webgl_context_lost();
    crate::audio::sync_browser_speech_option(&ctx);
    assert!(crate::audio::speech_cancel_count() > before_webgl);
    assert!(!crate::audio::is_browser_speech_enabled());
    assert!(!ctx.options(|o| o.screen_reader));
}

#[test]
fn test_canvas_focus_ring_tokens_meet_wcag_3_to_1_across_themes() {
    use crate::app::theme::contrast_ratio;
    let dark_ring = contrast_ratio(
        egui::Color32::from_rgb(0xf5, 0x9e, 0x0b),
        egui::Color32::from_rgb(0x12, 0x12, 0x14),
    );
    let light_ring = contrast_ratio(
        egui::Color32::from_rgb(0x00, 0x48, 0xba),
        egui::Color32::from_rgb(0xf8, 0xf8, 0xf8),
    );
    let hc_ring = contrast_ratio(
        egui::Color32::from_rgb(0xff, 0xff, 0x00),
        egui::Color32::BLACK,
    );
    assert!(
        dark_ring >= 3.0,
        "Dark canvas focus ring contrast {dark_ring:.2} < 3.0"
    );
    assert!(
        light_ring >= 3.0,
        "Light canvas focus ring contrast {light_ring:.2} < 3.0"
    );
    assert!(
        hc_ring >= 3.0,
        "HighContrast canvas focus ring contrast {hc_ring:.2} < 3.0"
    );
}
