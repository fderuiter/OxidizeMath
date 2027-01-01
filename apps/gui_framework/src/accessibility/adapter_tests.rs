#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::speech::{self, reset_speech_controller_for_test};
use super::tree_adapter::{
    accessible_name, translate_shadow_event, AccessKitTreeAdapter, DomPatch, ShadowDomEvent,
};
use super::*;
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

fn assert_popover_controls_named(update: &TreeUpdate, expect_volume_disabled: bool) {
    let expected = [
        (Role::CheckBox, "Voice Readout", false),
        (
            Role::Slider,
            "Speech Volume (Linked to Gain)",
            expect_volume_disabled,
        ),
        (Role::Slider, "Speech Rate", false),
        (Role::CheckBox, "Duck Speech During Live Alerts", false),
    ];
    for (role, label, expected_disabled) in expected {
        let matched = update
            .nodes
            .iter()
            .find(|(_, node)| node.role() == role && accessible_name(node, update) == label);
        let (_, node) = matched
            .unwrap_or_else(|| panic!("Expected {role:?} control with accessible_name '{label}'"));
        assert!(
            !accessible_name(node, update).is_empty(),
            "Control '{label}' must expose a non-empty accessible_name"
        );
        assert_eq!(
            node.is_disabled(),
            expected_disabled,
            "Control '{label}' disabled state mismatch"
        );
    }
}

fn run_headless_popover_frame(
    ctx: &egui::Context,
    floating: bool,
    open: &mut bool,
) -> Option<TreeUpdate> {
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(800.0, 600.0),
        )),
        ..Default::default()
    };
    let output = crate::headless::run(ctx, raw, |ctx| {
        if floating {
            popover::render_accessibility_popover(ctx, open);
        } else {
            ctx.root_ui(|root_ui| {
                egui::CentralPanel::default().show(root_ui, |ui| {
                    popover::render_accessibility_popover_contents(ui, ctx);
                })
            });
        }
    });
    output.platform_output.accesskit_update
}

#[test]
fn test_accessibility_popover_controls_expose_accessible_names() {
    reset_speech_controller_for_test();
    for (voice_enabled, audio_muted, expect_volume_disabled) in [
        (false, true, true),
        (true, true, true),
        (true, false, false),
    ] {
        crate::audio::set_muted_from_user_gesture_target(audio_muted);
        speech::with_speech_controller_mut(|c| c.voice_readout_enabled = voice_enabled);

        let contents_ctx = egui::Context::default();
        contents_ctx.enable_accesskit();
        let mut open = true;
        let contents_update = run_headless_popover_frame(&contents_ctx, false, &mut open)
            .expect("AccessKit update must be emitted for popover contents");
        assert_popover_controls_named(&contents_update, expect_volume_disabled);

        // Two frames for `egui::Area`: the first frame sizes the area and omits widgets from AccessKit.
        let area_ctx = egui::Context::default();
        area_ctx.enable_accesskit();
        let _ = run_headless_popover_frame(&area_ctx, true, &mut open);
        let area_update = run_headless_popover_frame(&area_ctx, true, &mut open)
            .expect("AccessKit update must be emitted on second frame of floating popover");
        assert_popover_controls_named(&area_update, expect_volume_disabled);
    }
    crate::audio::set_muted_from_user_gesture_target(true);
    reset_speech_controller_for_test();
}
