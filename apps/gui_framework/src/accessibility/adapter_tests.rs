#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::speech::{
    self, notify_live_announcement, on_audio_muted, reset_speech_controller_for_test,
    speak_focused_widget, SpeechController, LIVE_ALERT_DUCK_SECONDS,
};
use super::tree_adapter::{translate_shadow_event, AccessKitTreeAdapter, DomPatch, ShadowDomEvent};
use super::*;
use crate::audio::settings::AcousticSettings;
use eframe::egui;
use egui::accesskit::{
    Action, ActionData, Live, Node, NodeId, Rect, Role, TreeId, TreeInfo, TreeUpdate,
};

fn make_tree_update(root_id: NodeId, nodes: Vec<(NodeId, Node)>, focus: NodeId) -> TreeUpdate {
    TreeUpdate {
        nodes,
        tree: Some(TreeInfo::new(root_id)),
        tree_id: TreeId::ROOT,
        focus,
    }
}

#[test]
fn test_twin_slot_live_region_separates_polite_and_assertive_channels() {
    let mut region = TwinSlotLiveRegion::new();
    region.dispatch_with_priority("Polite telemetry ready", false);
    region.dispatch_with_priority("Solver diverged", true);

    assert_eq!(region.active_polite_message(), "Polite telemetry ready");
    assert_eq!(region.active_assertive_message(), "Solver diverged");
    assert_eq!(
        region.slots[region.active_slot], "Solver diverged",
        "Legacy viewport slot contract must continue reflecting the latest announcement"
    );
}

#[test]
fn test_native_accesskit_projects_polite_status_and_assertive_alert_nodes() {
    clear_test_announcements();
    announce_status("Viewport zoomed to 150%");
    announce_status_with_priority("WebGL context lost", "assertive");

    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(800.0, 600.0),
        )),
        ..Default::default()
    };

    let output = crate::headless::run(&ctx, raw, |ctx| {
        ctx.root_ui(|root_ui| {
            egui::CentralPanel::default().show(root_ui, |ui| {
                ui.label("Main surface");
            })
        });
        emit_live_region_accesskit_nodes(ctx);
    });

    let update = output
        .platform_output
        .accesskit_update
        .expect("AccessKit update must be emitted when enabled");

    let polite_node = update.nodes.iter().find(|(_, n)| {
        n.role() == Role::Status
            && n.live() == Some(Live::Polite)
            && n.label() == Some("Viewport zoomed to 150%")
    });
    let assertive_node = update.nodes.iter().find(|(_, n)| {
        n.role() == Role::Alert
            && n.live() == Some(Live::Assertive)
            && n.label() == Some("WebGL context lost")
    });

    let (_, polite) = polite_node.expect("Polite Role::Status node must be projected");
    assert!(polite.is_live_atomic());

    let (_, assertive) = assertive_node.expect("Assertive Role::Alert node must be projected");
    assert!(assertive.is_live_atomic());

    clear_test_announcements();
}

fn build_sample_tree() -> (NodeId, NodeId, NodeId, NodeId, Node, Node, Node, Node) {
    let (root_id, btn_id, slider_id, plot_id) = (NodeId(1), NodeId(2), NodeId(3), NodeId(4));
    let mut root = Node::new(Role::Window);
    root.set_children(vec![btn_id, slider_id, plot_id]);

    let mut btn = Node::new(Role::Button);
    btn.set_label("Run Simulation");
    btn.add_action(Action::Focus);
    btn.add_action(Action::Click);
    btn.set_bounds(Rect::new(10.0, 10.0, 120.0, 40.0));

    let mut slider = Node::new(Role::Slider);
    slider.set_label("Damping Ratio");
    slider.set_numeric_value(0.25);
    slider.set_min_numeric_value(0.0);
    slider.set_max_numeric_value(1.0);
    slider.add_action(Action::Focus);
    slider.add_action(Action::Increment);
    slider.add_action(Action::Decrement);

    let mut plot = Node::new(Role::GraphicsDocument);
    plot.set_label("Phase Portrait");
    (root_id, btn_id, slider_id, plot_id, root, btn, slider, plot)
}

#[test]
fn test_tree_adapter_emits_incremental_diffs_and_focus_updates() {
    let (root_id, btn_id, slider_id, plot_id, mut root, btn, mut slider, plot) =
        build_sample_tree();

    let mut adapter = AccessKitTreeAdapter::new(true);
    let initial_patches = adapter.process_update(make_tree_update(
        root_id,
        vec![
            (root_id, root.clone()),
            (btn_id, btn),
            (slider_id, slider.clone()),
            (plot_id, plot),
        ],
        btn_id,
    ));

    assert!(initial_patches
        .iter()
        .any(|p| matches!(p, DomPatch::Create(n) if n.id == btn_id && n.mapping.tag == "button")));
    assert!(initial_patches.iter().any(|p| matches!(
        p,
        DomPatch::Create(n) if n.id == slider_id && n.mapping.tag == "input" && n.mapping.input_type == Some("range")
    )));
    assert!(initial_patches.iter().any(|p| matches!(
        p,
        DomPatch::Create(n) if n.id == plot_id && n.mapping.aria_role == Some("graphics-document")
    )));
    assert!(initial_patches.iter().any(|p| matches!(
        p,
        DomPatch::SetFocus { node_id: Some(id), .. } if *id == btn_id
    )));

    slider.set_numeric_value(0.75);
    root.set_children(vec![btn_id, slider_id]);
    let delta_patches = adapter.process_update(TreeUpdate {
        nodes: vec![(root_id, root), (slider_id, slider)],
        tree: None,
        tree_id: TreeId::ROOT,
        focus: slider_id,
    });

    assert!(delta_patches.iter().any(|p| matches!(
        p,
        DomPatch::Update(n) if n.id == slider_id && n.numeric_value == Some(0.75)
    )));
    assert!(delta_patches
        .iter()
        .any(|p| matches!(p, DomPatch::Remove(id) if *id == plot_id)));
    assert!(delta_patches.iter().any(|p| matches!(
        p,
        DomPatch::SetFocus { node_id: Some(id), .. } if *id == slider_id
    )));
}

#[test]
fn test_shadow_dom_events_translate_to_accesskit_action_requests() {
    let target = NodeId(42);

    let focus = translate_shadow_event(ShadowDomEvent::Focus(target));
    assert_eq!(focus.action, Action::Focus);
    assert_eq!(focus.target_node, target);

    let click = translate_shadow_event(ShadowDomEvent::Click(target));
    assert_eq!(click.action, Action::Click);

    let inc = translate_shadow_event(ShadowDomEvent::Increment(target));
    assert_eq!(inc.action, Action::Increment);

    let dec = translate_shadow_event(ShadowDomEvent::Decrement(target));
    assert_eq!(dec.action, Action::Decrement);

    let set_num = translate_shadow_event(ShadowDomEvent::SetNumericValue(target, 0.65));
    assert_eq!(set_num.action, Action::SetValue);
    assert_eq!(set_num.data, Some(ActionData::NumericValue(0.65)));
}

#[test]
fn test_tree_adapter_projects_application_role_selected_and_orientation() {
    use egui::accesskit::Orientation;

    let (root_id, app_id, tablist_id, tab_id, sash_id) =
        (NodeId(1), NodeId(2), NodeId(3), NodeId(4), NodeId(5));
    let mut root = Node::new(Role::Window);
    root.set_children(vec![app_id, tablist_id, sash_id]);

    let mut app_pad = Node::new(Role::Application);
    app_pad.set_label("Keyboard Sculpt Pad");
    app_pad.add_action(Action::Focus);

    let mut tablist = Node::new(Role::TabList);
    tablist.set_orientation(Orientation::Horizontal);
    tablist.set_children(vec![tab_id]);

    let mut tab = Node::new(Role::Tab);
    tab.set_label("Plot");
    tab.set_selected(true);
    tab.add_action(Action::Focus);

    let mut sash = Node::new(Role::Splitter);
    sash.set_label("Viewport Divider");
    sash.set_orientation(Orientation::Vertical);
    sash.add_action(Action::Focus);

    let mut adapter = AccessKitTreeAdapter::new(true);
    let patches = adapter.process_update(make_tree_update(
        root_id,
        vec![
            (root_id, root),
            (app_id, app_pad),
            (tablist_id, tablist),
            (tab_id, tab),
            (sash_id, sash),
        ],
        tab_id,
    ));

    assert!(patches.iter().any(|p| matches!(
        p,
        DomPatch::Create(n) if n.id == app_id && n.mapping.aria_role == Some("application")
    )));
    assert!(patches.iter().any(|p| matches!(
        p,
        DomPatch::Create(n) if n.id == tablist_id && n.orientation == Some("horizontal")
    )));
    assert!(patches.iter().any(|p| matches!(
        p,
        DomPatch::Create(n) if n.id == tab_id && n.selected == Some(true)
    )));
    assert!(patches.iter().any(|p| matches!(
        p,
        DomPatch::Create(n) if n.id == sash_id && n.orientation == Some("vertical")
    )));
}

#[test]
fn test_tree_adapter_maps_all_extended_aria_roles_and_selected_states() {
    use super::tree_adapter::map_role_to_dom;

    for (role, expected_aria) in [
        (Role::SpinButton, "spinbutton"),
        (Role::ListBox, "listbox"),
        (Role::ListBoxOption, "option"),
        (Role::ScrollBar, "scrollbar"),
        (Role::Application, "application"),
        (Role::TabPanel, "tabpanel"),
        (Role::ColumnHeader, "columnheader"),
        (Role::RowHeader, "rowheader"),
    ] {
        let mapped = map_role_to_dom(role);
        assert_eq!(mapped.tag, "div", "role={role:?}");
        assert_eq!(mapped.input_type, None, "role={role:?}");
        assert_eq!(mapped.aria_role, Some(expected_aria), "role={role:?}");
    }

    let (root_id, list_id, opt_true, opt_false, opt_none) =
        (NodeId(1), NodeId(2), NodeId(3), NodeId(4), NodeId(5));
    let mut root = Node::new(Role::Window);
    root.set_children(vec![list_id]);
    let mut listbox = Node::new(Role::ListBox);
    listbox.set_children(vec![opt_true, opt_false, opt_none]);
    let mut selected_opt = Node::new(Role::ListBoxOption);
    selected_opt.set_selected(true);
    let mut unselected_opt = Node::new(Role::ListBoxOption);
    unselected_opt.set_selected(false);
    let plain_opt = Node::new(Role::ListBoxOption);

    let mut adapter = AccessKitTreeAdapter::new(true);
    let patches = adapter.process_update(make_tree_update(
        root_id,
        vec![
            (root_id, root),
            (list_id, listbox),
            (opt_true, selected_opt),
            (opt_false, unselected_opt),
            (opt_none, plain_opt),
        ],
        opt_true,
    ));

    assert!(patches.iter().any(|p| matches!(
        p,
        DomPatch::Create(n) if n.id == opt_true && n.selected == Some(true)
    )));
    assert!(patches.iter().any(|p| matches!(
        p,
        DomPatch::Create(n) if n.id == opt_false && n.selected == Some(false)
    )));
    assert!(patches.iter().any(|p| matches!(
        p,
        DomPatch::Create(n) if n.id == opt_none && n.selected.is_none()
    )));
}

#[test]
fn test_tree_adapter_maps_disclosure_triangle_to_button_with_expanded_state() {
    use super::tree_adapter::map_role_to_dom;

    let mapped = map_role_to_dom(Role::DisclosureTriangle);
    assert_eq!(mapped.tag, "button");
    assert_eq!(mapped.input_type, None);
    assert_eq!(mapped.aria_role, None);

    let (root_id, hdr_id, btn_id) = (NodeId(1), NodeId(2), NodeId(3));
    let mut root = Node::new(Role::Window);
    root.set_children(vec![hdr_id, btn_id]);

    let mut hdr = Node::new(Role::DisclosureTriangle);
    hdr.set_label("Solver Options");
    hdr.set_expanded(false);
    hdr.add_action(Action::Focus);
    hdr.add_action(Action::Click);

    let mut btn = Node::new(Role::Button);
    btn.set_label("Run");

    let mut adapter = AccessKitTreeAdapter::new(true);
    let initial = adapter.process_update(make_tree_update(
        root_id,
        vec![(root_id, root), (hdr_id, hdr.clone()), (btn_id, btn)],
        hdr_id,
    ));

    assert!(initial.iter().any(|p| matches!(
        p,
        DomPatch::Create(n)
            if n.id == hdr_id
                && n.mapping.tag == "button"
                && n.mapping.aria_role.is_none()
                && n.expanded == Some(false)
                && !n.disabled
    )));
    assert!(initial.iter().any(|p| matches!(
        p,
        DomPatch::Create(n)
            if n.id == btn_id && n.mapping.tag == "button" && n.expanded.is_none()
    )));

    hdr.set_expanded(true);
    hdr.set_disabled();
    let delta = adapter.process_update(TreeUpdate {
        nodes: vec![(hdr_id, hdr)],
        tree: None,
        tree_id: TreeId::ROOT,
        focus: hdr_id,
    });
    assert!(delta.iter().any(|p| matches!(
        p,
        DomPatch::Update(n) if n.id == hdr_id && n.expanded == Some(true) && n.disabled
    )));
}

#[test]
fn test_speech_controller_silent_cold_boot_gain_scaling_ducking_and_mute() {
    reset_speech_controller_for_test();

    // Cold boot must be muted and emit zero utterances.
    let mut ctrl = SpeechController::default();
    assert!(!ctrl.voice_readout_enabled);
    assert!(!ctrl.speak_widget("Run Simulation", 1.0, false, 1.0));
    assert_eq!(ctrl.utterance_count(), 0);
    assert!(!speak_focused_widget("Run Simulation"));

    // AcousticSettings must NOT carry opt-in voice readout flags.
    let gain_settings = AcousticSettings {
        gain: 0.5,
        ..AcousticSettings::default()
    };
    let serialized = serde_json::to_string(&gain_settings).expect("serialize AcousticSettings");
    assert!(
        !serialized.contains("voice_readout"),
        "Opt-in voice readout flag must not be stored in AcousticSettings"
    );

    // Opt-in voice readout scales volume with master gain.
    ctrl.voice_readout_enabled = true;
    ctrl.speech_volume = 0.8;
    ctrl.speech_rate = 1.1;
    ctrl.duck_during_live_alerts = true;

    assert!(ctrl.speak_widget("Damping Ratio, 0.25", gain_settings.gain, false, 1.0));
    assert_eq!(ctrl.utterance_count(), 1);
    assert!((ctrl.last_effective_volume() - 0.4).abs() < 1e-4);
    assert_eq!(ctrl.last_spoken_text(), Some("Damping Ratio, 0.25"));

    // Live alert ducks concurrent widget speech for LIVE_ALERT_DUCK_SECONDS.
    assert!(ctrl.on_live_announcement(true, 2.0));
    assert!(ctrl.is_ducked(2.5));
    assert!(!ctrl.speak_widget("Suppressed during alert", 0.5, false, 2.5));
    assert!(!ctrl.is_ducked(2.0 + LIVE_ALERT_DUCK_SECONDS + 0.1));

    // Mute Audio silences speech immediately and increments cancel_count.
    ctrl.on_audio_muted();
    assert!(!ctrl.speak_widget("Ignored while muted", 0.5, true, 10.0));
    assert_eq!(ctrl.effective_volume(0.5, true), 0.0);

    // Thread-local hooks also respect ducking and mute without panicking.
    speech::with_speech_controller_mut(|c| c.voice_readout_enabled = true);
    notify_live_announcement(true);
    on_audio_muted();
    assert!(speech::with_speech_controller(|c| c.cancel_count() >= 2));

    reset_speech_controller_for_test();
}

#[test]
fn test_canvas_focus_visible_tokens_meet_wcag_3_to_1_contrast() {
    fn rel_lum(hex: &str) -> f64 {
        let hex = hex.trim_start_matches('#');
        let r = u8::from_str_radix(&hex[0..2], 16).unwrap() as f64 / 255.0;
        let g = u8::from_str_radix(&hex[2..4], 16).unwrap() as f64 / 255.0;
        let b = u8::from_str_radix(&hex[4..6], 16).unwrap() as f64 / 255.0;
        let lin = |c: f64| {
            if c <= 0.03928 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
    }

    fn contrast(a: &str, b: &str) -> f64 {
        let (la, lb) = (rel_lum(a), rel_lum(b));
        let (hi, lo) = if la > lb { (la, lb) } else { (lb, la) };
        (hi + 0.05) / (lo + 0.05)
    }

    let pairs = [
        ("Dark", "#121214", "#facc38"),
        ("Light", "#f8f8f8", "#985200"),
        ("HighContrast", "#000000", "#ffe600"),
    ];
    for (theme, bg, ring) in pairs {
        let ratio = contrast(bg, ring);
        assert!(
            ratio >= 3.0,
            "{theme} canvas focus outline {ring} vs {bg} must meet >= 3:1 contrast (got {ratio:.2}:1)"
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_accessibility_popover_renders_controls_and_matches_themes() {
    reset_speech_controller_for_test();
    clear_test_announcements();
    announce_status("Simulation ready");

    for theme in [
        crate::app::ThemeMode::Dark,
        crate::app::ThemeMode::Light,
        crate::app::ThemeMode::HighContrast,
    ] {
        let out = std::env::temp_dir().join(format!("a11y_popover_{theme:?}.png"));
        let mut open = true;
        crate::test_rasterizer::render_ui_to_png(theme, [640, 420], &out, |ui| {
            let ctx = ui.ctx().clone();
            ui.horizontal(|ui| {
                ui.label("Math Explorer");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    popover::render_domain_bar_accessibility_button(ui, &mut open, &ctx);
                });
            });
            ui.separator();
            popover::render_accessibility_popover(&ctx, &mut open);
        });
        assert!(out.exists(), "Popover PNG must be written for {theme:?}");
    }
    reset_speech_controller_for_test();
    clear_test_announcements();
}
