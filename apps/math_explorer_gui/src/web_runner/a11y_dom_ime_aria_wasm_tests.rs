//! Headless browser `#[wasm_bindgen_test]` suite for Shadow DOM ARIA projection,
//! spinbutton stepping, live-region text, range step/cleanup, and delegated IME composition.

#![cfg_attr(any(), verified(opt_out = "tests"))]
use super::a11y_dom_wasm_tests::{
    attr, cleanup_shadow_runner, dispatch_key, drain_runner_events, mount_focusable_roles,
    setup_canvas_and_adapter, shadow_node, start_shadow_runner,
};
use eframe::egui;
use eframe::egui::accesskit::{
    Action, ActionData, Node, NodeId, Role, TreeId, TreeInfo, TreeUpdate,
};
use wasm_bindgen::JsCast;
use wasm_bindgen_test::wasm_bindgen_test;
use web_sys::{Event, HtmlElement, HtmlInputElement, HtmlTextAreaElement};

fn construct_dom_event(ctor_name: &str, event_type: &str, json_init: &str) -> Event {
    let win = web_sys::window().expect("window");
    let ctor: js_sys::Function = js_sys::Reflect::get(win.as_ref(), &ctor_name.into())
        .expect("event ctor")
        .unchecked_into();
    let init = js_sys::JSON::parse(json_init).expect("event init JSON");
    let args = js_sys::Array::of2(&event_type.into(), &init);
    js_sys::Reflect::construct(&ctor, &args)
        .expect("Reflect::construct event")
        .unchecked_into()
}

fn make_shadow_composition_event(kind: &str, data: &str) -> Event {
    let escaped = data.replace('\\', "\\\\").replace('"', "\\\"");
    let json = format!(r#"{{"bubbles":true,"composed":true,"data":"{escaped}"}}"#);
    construct_dom_event("CompositionEvent", kind, &json)
}

fn make_shadow_input_event(is_composing: bool, input_type: &str) -> Event {
    let json = format!(
        r#"{{"bubbles":true,"composed":true,"isComposing":{is_composing},"inputType":"{input_type}"}}"#
    );
    construct_dom_event("InputEvent", "input", &json)
}

#[wasm_bindgen_test]
fn test_shadow_dom_toggles_aria_selected() {
    let (doc, _canvas, mut adapter) = setup_canvas_and_adapter();
    let (root_id, opt_id) = (NodeId(100), NodeId(101));
    let mut root = Node::new(Role::Window);
    root.set_children(vec![opt_id]);
    let mut opt = Node::new(Role::ListBoxOption);
    opt.set_selected(true);

    adapter.apply_update(
        TreeUpdate {
            tree_id: TreeId::ROOT,
            nodes: vec![(root_id, root), (opt_id, opt)],
            tree: Some(TreeInfo::new(root_id)),
            focus: root_id,
        },
        1.0,
    );
    let host = doc.get_element_by_id("canvas_host").expect("canvas_host");
    let shadow = host.shadow_root().expect("shadow_root");
    assert_eq!(attr(&shadow, 101, "role").as_deref(), Some("option"));
    assert_eq!(attr(&shadow, 101, "aria-selected").as_deref(), Some("true"));

    let mut opt_false = Node::new(Role::ListBoxOption);
    opt_false.set_selected(false);
    adapter.apply_update(
        TreeUpdate {
            tree_id: TreeId::ROOT,
            nodes: vec![(opt_id, opt_false)],
            tree: None,
            focus: root_id,
        },
        1.0,
    );
    assert_eq!(
        attr(&shadow, 101, "aria-selected").as_deref(),
        Some("false")
    );

    adapter.apply_update(
        TreeUpdate {
            tree_id: TreeId::ROOT,
            nodes: vec![(opt_id, Node::new(Role::ListBoxOption))],
            tree: None,
            focus: root_id,
        },
        1.0,
    );
    assert_eq!(attr(&shadow, 101, "aria-selected"), None);
    adapter.destroy();
    host.remove();
}

#[wasm_bindgen_test]
fn test_shadow_dom_syncs_native_disabled_and_removes_tabindex() {
    let (doc, _canvas, mut adapter) = setup_canvas_and_adapter();
    let (root_id, btn_id, inp_id, ta_id) = (NodeId(110), NodeId(111), NodeId(112), NodeId(113));
    let mut root = Node::new(Role::Window);
    root.set_children(vec![btn_id, inp_id, ta_id]);
    let mut nodes = vec![(root_id, root)];
    for (id, role) in [
        (btn_id, Role::Button),
        (inp_id, Role::TextInput),
        (ta_id, Role::MultilineTextInput),
    ] {
        let mut node = Node::new(role);
        node.set_disabled();
        node.add_action(Action::Focus);
        nodes.push((id, node));
    }
    adapter.apply_update(
        TreeUpdate {
            tree_id: TreeId::ROOT,
            nodes,
            tree: Some(TreeInfo::new(root_id)),
            focus: root_id,
        },
        1.0,
    );
    let host = doc.get_element_by_id("canvas_host").expect("canvas_host");
    let shadow = host.shadow_root().expect("shadow_root");
    for id in [111, 112, 113] {
        let el = shadow_node(&shadow, id);
        assert_eq!(el.get_attribute("aria-disabled").as_deref(), Some("true"));
        assert!(el.has_attribute("disabled"));
        assert!(!el.has_attribute("tabindex"));
    }

    let mut btn_enabled = Node::new(Role::Button);
    btn_enabled.add_action(Action::Focus);
    adapter.apply_update(
        TreeUpdate {
            tree_id: TreeId::ROOT,
            nodes: vec![(btn_id, btn_enabled)],
            tree: None,
            focus: root_id,
        },
        1.0,
    );
    assert!(!shadow_node(&shadow, 111).has_attribute("disabled"));
    assert_eq!(attr(&shadow, 111, "aria-disabled"), None);
    assert_eq!(attr(&shadow, 111, "tabindex").as_deref(), Some("0"));
    adapter.destroy();
    host.remove();
}

#[wasm_bindgen_test]
fn test_shadow_dom_syncs_alert_and_status_text_content() {
    let (doc, _canvas, mut adapter) = setup_canvas_and_adapter();
    let (root_id, alert_id, status_id) = (NodeId(200), NodeId(201), NodeId(202));
    let mut root = Node::new(Role::Window);
    root.set_children(vec![alert_id, status_id]);

    let mut alert = Node::new(Role::Alert);
    alert.set_label("Divergence detected");
    let mut status = Node::new(Role::Status);
    status.set_label("Idle");
    status.set_value("Running step 4");

    adapter.apply_update(
        TreeUpdate {
            tree_id: TreeId::ROOT,
            nodes: vec![(root_id, root), (alert_id, alert), (status_id, status)],
            tree: Some(TreeInfo::new(root_id)),
            focus: root_id,
        },
        1.0,
    );
    let host = doc.get_element_by_id("canvas_host").expect("canvas_host");
    let shadow = host.shadow_root().expect("shadow_root");
    assert_eq!(
        shadow_node(&shadow, 201).text_content().as_deref(),
        Some("Divergence detected")
    );
    assert_eq!(
        shadow_node(&shadow, 202).text_content().as_deref(),
        Some("Running step 4")
    );

    let mut updated_alert = Node::new(Role::Alert);
    updated_alert.set_label("Recovered");
    adapter.apply_update(
        TreeUpdate {
            tree_id: TreeId::ROOT,
            nodes: vec![(alert_id, updated_alert)],
            tree: None,
            focus: root_id,
        },
        1.0,
    );
    assert_eq!(
        shadow_node(&shadow, 201).text_content().as_deref(),
        Some("Recovered")
    );
    adapter.destroy();
    host.remove();
}

#[wasm_bindgen_test]
fn test_shadow_dom_range_step_any_and_stale_numeric_cleanup() {
    let (doc, _canvas, mut adapter) = setup_canvas_and_adapter();
    let (root_id, slider_id, spin_id) = (NodeId(210), NodeId(211), NodeId(212));
    let mut root = Node::new(Role::Window);
    root.set_children(vec![slider_id, spin_id]);

    let mut slider = Node::new(Role::Slider);
    slider.set_min_numeric_value(0.0);
    slider.set_max_numeric_value(1.0);
    slider.set_numeric_value(0.25);
    let mut spin = Node::new(Role::SpinButton);
    spin.set_min_numeric_value(1.0);
    spin.set_max_numeric_value(10.0);
    spin.set_numeric_value_step(0.5);
    spin.set_numeric_value(3.5);

    adapter.apply_update(
        TreeUpdate {
            tree_id: TreeId::ROOT,
            nodes: vec![(root_id, root), (slider_id, slider), (spin_id, spin)],
            tree: Some(TreeInfo::new(root_id)),
            focus: root_id,
        },
        1.0,
    );
    let host = doc.get_element_by_id("canvas_host").expect("canvas_host");
    let shadow = host.shadow_root().expect("shadow_root");
    let slider_el: HtmlInputElement = shadow_node(&shadow, 211).dyn_into().expect("range input");
    assert_eq!(slider_el.get_attribute("step").as_deref(), Some("any"));
    assert_eq!(slider_el.value(), "0.25");
    assert_eq!(attr(&shadow, 212, "role").as_deref(), Some("spinbutton"));
    assert_eq!(attr(&shadow, 212, "step").as_deref(), Some("0.5"));
    assert_eq!(attr(&shadow, 212, "aria-valuenow").as_deref(), Some("3.5"));

    adapter.apply_update(
        TreeUpdate {
            tree_id: TreeId::ROOT,
            nodes: vec![(spin_id, Node::new(Role::SpinButton))],
            tree: None,
            focus: root_id,
        },
        1.0,
    );
    for stale in [
        "aria-valuenow",
        "aria-valuemin",
        "aria-valuemax",
        "min",
        "max",
        "step",
    ] {
        assert_eq!(attr(&shadow, 212, stale), None, "stale={stale}");
    }
    adapter.destroy();
    host.remove();
}

#[wasm_bindgen_test]
async fn test_shadow_dom_spinbutton_dispatches_increment_and_decrement() {
    let (runner, canvas, shadow) = start_shadow_runner().await;
    mount_focusable_roles(&runner, &[Role::SpinButton]);
    let spin_el = shadow_node(&shadow, 2);
    assert_eq!(spin_el.get_attribute("role").as_deref(), Some("spinbutton"));

    assert!(dispatch_key(&spin_el, "ArrowUp", false, false).default_prevented());
    let inc_events = drain_runner_events(&runner);
    assert!(inc_events.iter().any(|e| matches!(
        e,
        egui::Event::AccessKitActionRequest(r)
            if r.action == Action::Increment && r.target_node == NodeId(2)
    )));

    assert!(dispatch_key(&spin_el, "ArrowDown", false, false).default_prevented());
    let dec_events = drain_runner_events(&runner);
    assert!(dec_events.iter().any(|e| matches!(
        e,
        egui::Event::AccessKitActionRequest(r)
            if r.action == Action::Decrement && r.target_node == NodeId(2)
    )));

    cleanup_shadow_runner(runner, canvas);
}

#[wasm_bindgen_test]
async fn test_shadow_dom_ime_composition_routes_events_and_guards_value() {
    let (runner, canvas, shadow) = start_shadow_runner().await;
    mount_focusable_roles(&runner, &[Role::TextInput, Role::MultilineTextInput]);

    let input_el: HtmlInputElement = shadow_node(&shadow, 2)
        .dyn_into()
        .expect("shadow text input");
    let input_html: &HtmlElement = input_el.as_ref();
    let _ = input_html.focus();
    drain_runner_events(&runner);

    let _ = input_el.dispatch_event(&make_shadow_composition_event("compositionstart", ""));
    input_el.set_value("ni");
    let _ = input_el.dispatch_event(&make_shadow_composition_event("compositionupdate", "ni"));
    let _ = input_el.dispatch_event(&make_shadow_input_event(true, "insertCompositionText"));

    {
        let mut stale_input = Node::new(Role::TextInput);
        stale_input.add_action(Action::Focus);
        stale_input.set_value("old_server_value");
        let mut guard = runner.core.borrow_mut();
        guard.as_mut().expect("RunnerCore").a11y_dom.apply_update(
            TreeUpdate {
                tree_id: TreeId::ROOT,
                nodes: vec![(NodeId(2), stale_input)],
                tree: None,
                focus: NodeId(2),
            },
            1.0,
        );
    }
    assert_eq!(input_el.value(), "ni");

    let mid_events = drain_runner_events(&runner);
    assert!(
        mid_events.contains(&egui::Event::Ime(egui::ImeEvent::Preedit {
            text: "ni".into(),
            active_range_chars: None,
        }))
    );
    assert!(!mid_events.iter().any(|e| matches!(
        e,
        egui::Event::AccessKitActionRequest(r) if r.action == Action::SetValue
    )));

    let _ = input_el.dispatch_event(&make_shadow_composition_event("compositionend", "你"));
    let end_events = drain_runner_events(&runner);
    assert!(end_events.contains(&egui::Event::Ime(egui::ImeEvent::Commit("你".into()))));

    input_el.set_value("你!");
    let _ = input_el.dispatch_event(&make_shadow_input_event(false, "insertText"));
    let post_events = drain_runner_events(&runner);
    assert!(post_events.iter().any(|e| matches!(
        e,
        egui::Event::AccessKitActionRequest(r)
            if r.action == Action::SetValue
                && r.target_node == NodeId(2)
                && matches!(&r.data, Some(ActionData::Value(v)) if v.as_ref() == "你!")
    )));

    let ta_el: HtmlTextAreaElement = shadow_node(&shadow, 3).dyn_into().expect("shadow textarea");
    assert_eq!(ta_el.value(), "");
    cleanup_shadow_runner(runner, canvas);
}
