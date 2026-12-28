//! Headless browser `#[wasm_bindgen_test]` suite for Shadow DOM focus, reconciliation,
//! control state/geometry sync, and modal overlay inertness.

#![cfg_attr(any(), verified(opt_out = "tests"))]
use super::a11y_dom::ShadowDomA11yAdapter;
use super::WebRunner;
use crate::app::MathExplorerApp;
use eframe::egui;
use eframe::egui::accesskit::{
    Action, Node, NodeId, Orientation, Rect, Role, Toggled, TreeId, TreeInfo, TreeUpdate,
};
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::JsCast;
use wasm_bindgen_test::wasm_bindgen_test;
use web_sys::{
    Element, Event, HtmlCanvasElement, HtmlElement, HtmlInputElement, HtmlTextAreaElement,
    ShadowRoot,
};

fn make_shadow_kb_event(kind: &str, key: &str, ctrl: bool, shift: bool, composing: bool) -> Event {
    let win = web_sys::window().expect("window");
    let ctor: js_sys::Function = js_sys::Reflect::get(win.as_ref(), &"KeyboardEvent".into())
        .expect("KeyboardEvent ctor")
        .unchecked_into();
    let escaped = key.replace('\\', "\\\\").replace('"', "\\\"");
    let json = format!(
        r#"{{"bubbles":true,"cancelable":true,"composed":true,"key":"{escaped}","ctrlKey":{ctrl},"shiftKey":{shift},"isComposing":{composing}}}"#
    );
    let init = js_sys::JSON::parse(&json).expect("KeyboardEventInit JSON");
    let args = js_sys::Array::of2(&kind.into(), &init);
    js_sys::Reflect::construct(&ctor, &args)
        .expect("new KeyboardEvent")
        .unchecked_into()
}

pub(super) async fn start_shadow_runner() -> (WebRunner, HtmlCanvasElement, ShadowRoot) {
    let doc = web_sys::window()
        .and_then(|w| w.document())
        .expect("document");
    if let Some(existing) = doc.get_element_by_id("canvas_host") {
        existing.remove();
    }
    let canvas: HtmlCanvasElement = doc
        .create_element("canvas")
        .expect("canvas")
        .dyn_into()
        .expect("HtmlCanvasElement");
    canvas.set_id("the_canvas_id");
    canvas.set_width(320);
    canvas.set_height(240);
    doc.body()
        .expect("body")
        .append_child(&canvas)
        .expect("append");
    let runner = WebRunner::new();
    runner
        .start(canvas.clone(), MathExplorerApp::new)
        .await
        .expect("WebRunner::start");
    let shadow = doc
        .get_element_by_id("canvas_host")
        .expect("canvas_host")
        .shadow_root()
        .expect("shadow_root");
    (runner, canvas, shadow)
}

fn rooted_update(root_id: NodeId, nodes: Vec<(NodeId, Node)>, focus: NodeId) -> TreeUpdate {
    TreeUpdate {
        tree_id: TreeId::ROOT,
        nodes,
        tree: Some(TreeInfo::new(root_id)),
        focus,
    }
}

pub(super) fn mount_focusable_roles(runner: &WebRunner, roles: &[Role]) {
    let root_id = NodeId(1);
    let child_ids: Vec<NodeId> = (0..roles.len()).map(|i| NodeId((i + 2) as u64)).collect();
    let mut root = Node::new(Role::Window);
    root.set_children(child_ids.clone());
    let mut nodes = vec![(root_id, root)];
    for (&id, &role) in child_ids.iter().zip(roles.iter()) {
        let mut node = Node::new(role);
        node.add_action(Action::Focus);
        nodes.push((id, node));
    }
    let focus = child_ids.first().copied().unwrap_or(root_id);
    let mut guard = runner.core.borrow_mut();
    let core = guard.as_mut().expect("RunnerCore");
    core.a11y_dom
        .apply_update(rooted_update(root_id, nodes, focus), 1.0);
    core.input.raw.events.clear();
}

pub(super) fn drain_runner_events(runner: &WebRunner) -> Vec<egui::Event> {
    let mut guard = runner.core.borrow_mut();
    std::mem::take(&mut guard.as_mut().expect("RunnerCore").input.raw.events)
}

pub(super) fn cleanup_shadow_runner(runner: WebRunner, canvas: HtmlCanvasElement) {
    runner.destroy();
    if let Some(host) = web_sys::window()
        .and_then(|w| w.document())
        .and_then(|d| d.get_element_by_id("canvas_host"))
    {
        host.remove();
    }
    canvas.remove();
}

pub(super) fn attr(shadow: &ShadowRoot, id: u64, name: &str) -> Option<String> {
    shadow_node(shadow, id).get_attribute(name)
}

pub(super) fn shadow_node(shadow: &ShadowRoot, id: u64) -> Element {
    shadow
        .query_selector(&format!("[data-accesskit-id='{id}']"))
        .ok()
        .flatten()
        .expect("projected shadow node")
}

pub(super) fn dispatch_key(el: &Element, key: &str, ctrl: bool, shift: bool) -> Event {
    let ev = make_shadow_kb_event("keydown", key, ctrl, shift, false);
    let _ = el.dispatch_event(&ev).expect("dispatch keydown");
    ev
}

fn has_key_press(events: &[egui::Event], expected: egui::Key, ctrl: bool, shift: bool) -> bool {
    events.iter().any(|e| {
        matches!(
            e,
            egui::Event::Key {
                key,
                pressed: true,
                modifiers,
                ..
            } if *key == expected && modifiers.ctrl == ctrl && modifiers.shift == shift
        )
    })
}

pub(super) fn setup_canvas_and_adapter(
) -> (web_sys::Document, HtmlCanvasElement, ShadowDomA11yAdapter) {
    let doc = web_sys::window()
        .and_then(|w| w.document())
        .expect("document");
    if let Some(existing) = doc.get_element_by_id("canvas_host") {
        existing.remove();
    }
    let canvas: HtmlCanvasElement = doc
        .create_element("canvas")
        .expect("canvas")
        .dyn_into()
        .expect("HtmlCanvasElement");
    canvas.set_id("the_canvas_id");
    canvas.set_tab_index(0);
    doc.body()
        .expect("body")
        .append_child(&canvas)
        .expect("append");
    let core = Rc::new(RefCell::new(None));
    let adapter = ShadowDomA11yAdapter::attach(&canvas, None, &core).expect("attach");
    (doc, canvas, adapter)
}

#[wasm_bindgen_test]
fn test_shadow_dom_focus_transfer_and_reconcile_preserve_focus() {
    let (doc, canvas, mut adapter) = setup_canvas_and_adapter();
    let _ = canvas.focus();
    assert!(adapter.has_focus());

    let (root_id, btn_id, txt_id) = (NodeId(1), NodeId(2), NodeId(3));
    let mut root = Node::new(Role::Window);
    root.set_children(vec![btn_id, txt_id]);
    let mut btn = Node::new(Role::Button);
    btn.set_label("Run");
    btn.add_action(Action::Focus);
    let mut txt = Node::new(Role::MultilineTextInput);
    txt.set_label("Notes");
    txt.set_value("hello");
    txt.add_action(Action::Focus);

    adapter.apply_update(
        rooted_update(
            root_id,
            vec![
                (root_id, root.clone()),
                (btn_id, btn.clone()),
                (txt_id, txt),
            ],
            btn_id,
        ),
        1.0,
    );

    let host = doc.get_element_by_id("canvas_host").expect("canvas_host");
    let shadow = host.shadow_root().expect("shadow_root");
    let active = shadow.active_element().expect("shadow active element");
    assert_eq!(
        active.get_attribute("data-accesskit-id").as_deref(),
        Some("2")
    );

    btn.set_label("Running");
    adapter.apply_update(
        TreeUpdate {
            tree_id: TreeId::ROOT,
            nodes: vec![(root_id, root), (btn_id, btn)],
            tree: None,
            focus: btn_id,
        },
        1.0,
    );
    let active_after = shadow.active_element().expect("still focused");
    assert_eq!(
        active_after.get_attribute("data-accesskit-id").as_deref(),
        Some("2")
    );

    adapter.destroy();
    host.remove();
}

#[wasm_bindgen_test]
fn test_shadow_dom_syncs_checked_indeterminate_value_and_bounds() {
    let (doc, _canvas, mut adapter) = setup_canvas_and_adapter();
    let (root_id, cb_id, ta_id) = (NodeId(10), NodeId(11), NodeId(12));
    let mut root = Node::new(Role::Window);
    root.set_children(vec![cb_id, ta_id]);

    let mut cb = Node::new(Role::CheckBox);
    cb.set_label("Enable");
    cb.set_toggled(Toggled::Mixed);
    cb.add_action(Action::Focus);
    cb.set_bounds(Rect::new(10.0, 20.0, 30.0, 44.0));

    let mut ta = Node::new(Role::MultilineTextInput);
    ta.set_label("Formula");
    ta.set_value("sin(x)");
    ta.add_action(Action::Focus);

    let nodes = vec![(root_id, root), (cb_id, cb), (ta_id, ta)];
    adapter.apply_update(rooted_update(root_id, nodes, root_id), 1.0);

    let host = doc.get_element_by_id("canvas_host").expect("canvas_host");
    let shadow = host.shadow_root().expect("shadow_root");
    let cb_el: HtmlInputElement = shadow
        .query_selector("[data-accesskit-id='11']")
        .ok()
        .flatten()
        .expect("checkbox")
        .dyn_into()
        .expect("HtmlInputElement");
    assert!(cb_el.indeterminate());
    assert!(!cb_el.checked());

    let cb_html: HtmlElement = cb_el.unchecked_into();
    let cb_width = cb_html.style().get_property_value("width");
    assert!(
        matches!(cb_width.as_deref(), Ok("20px" | "20.0px")),
        "unexpected checkbox width style: {cb_width:?}"
    );
    let cb_height = cb_html.style().get_property_value("height");
    assert!(
        matches!(cb_height.as_deref(), Ok("24px" | "24.0px")),
        "unexpected checkbox height style: {cb_height:?}"
    );

    let ta_el: HtmlTextAreaElement = shadow
        .query_selector("[data-accesskit-id='12']")
        .ok()
        .flatten()
        .expect("textarea")
        .dyn_into()
        .expect("HtmlTextAreaElement");
    assert_eq!(ta_el.value(), "sin(x)");

    adapter.destroy();
    host.remove();
}

#[wasm_bindgen_test]
fn test_shadow_dom_overlay_inert_toggles_host_and_tree_root() {
    let (doc, _canvas, mut adapter) = setup_canvas_and_adapter();
    let host = doc.get_element_by_id("canvas_host").expect("canvas_host");
    let shadow = host.shadow_root().expect("shadow_root");
    let tree_root = shadow
        .get_element_by_id("a11y_tree_root")
        .expect("tree_root");

    crate::accessibility::dom_overlay_wasm::set_overlay_inert(&doc, true);
    assert!(host.has_attribute("inert"));
    assert_eq!(host.get_attribute("aria-hidden").as_deref(), Some("true"));
    assert!(tree_root.has_attribute("inert"));
    assert_eq!(
        tree_root.get_attribute("aria-hidden").as_deref(),
        Some("true")
    );

    crate::accessibility::dom_overlay_wasm::set_overlay_inert(&doc, false);
    assert!(!host.has_attribute("inert"));
    assert!(!tree_root.has_attribute("inert"));

    adapter.destroy();
    host.remove();
}

#[wasm_bindgen_test]
async fn test_host_router_forwards_global_shortcuts_from_shadow_button() {
    let (runner, canvas, shadow) = start_shadow_runner().await;
    mount_focusable_roles(&runner, &[Role::Button]);
    let btn_el = shadow_node(&shadow, 2);
    for (dom_key, ctrl, shift, expected, expect_prevent) in [
        ("k", true, false, egui::Key::K, true),
        ("G", true, true, egui::Key::G, true),
        ("/", true, false, egui::Key::Slash, true),
        ("?", false, true, egui::Key::Questionmark, false),
        ("D", true, true, egui::Key::D, true),
        ("F6", false, false, egui::Key::F6, true),
        ("z", true, false, egui::Key::Z, false),
    ] {
        let ev = dispatch_key(&btn_el, dom_key, ctrl, shift);
        assert_eq!(ev.default_prevented(), expect_prevent, "key={dom_key}");
        let events = drain_runner_events(&runner);
        assert!(
            has_key_press(&events, expected, ctrl, shift),
            "key={dom_key}"
        );
        assert!(!events.iter().any(|e| matches!(e, egui::Event::Text(_))));
    }
    cleanup_shadow_runner(runner, canvas);
}

#[wasm_bindgen_test]
async fn test_host_router_forwards_sash_and_tablist_keys() {
    let (runner, canvas, shadow) = start_shadow_runner().await;
    mount_focusable_roles(&runner, &[Role::Splitter, Role::Tab]);
    let sash_el = shadow_node(&shadow, 2);
    for (k, exp) in [
        ("ArrowLeft", egui::Key::ArrowLeft),
        ("ArrowRight", egui::Key::ArrowRight),
        ("ArrowUp", egui::Key::ArrowUp),
        ("ArrowDown", egui::Key::ArrowDown),
        ("Home", egui::Key::Home),
    ] {
        assert!(dispatch_key(&sash_el, k, false, false).default_prevented());
        assert!(has_key_press(
            &drain_runner_events(&runner),
            exp,
            false,
            false
        ));
    }
    let tab_el = shadow_node(&shadow, 3);
    for (k, exp) in [
        ("ArrowLeft", egui::Key::ArrowLeft),
        ("ArrowRight", egui::Key::ArrowRight),
    ] {
        assert!(dispatch_key(&tab_el, k, false, false).default_prevented());
        assert!(has_key_press(
            &drain_runner_events(&runner),
            exp,
            false,
            false
        ));
    }
    cleanup_shadow_runner(runner, canvas);
}

#[wasm_bindgen_test]
async fn test_host_router_forwards_graphics_document_keys() {
    let (runner, canvas, shadow) = start_shadow_runner().await;
    mount_focusable_roles(&runner, &[Role::GraphicsDocument]);
    let doc_el = shadow_node(&shadow, 2);
    for (k, exp) in [
        ("c", egui::Key::C),
        ("e", egui::Key::E),
        ("Delete", egui::Key::Delete),
        ("w", egui::Key::W),
        ("a", egui::Key::A),
        ("s", egui::Key::S),
        ("d", egui::Key::D),
        ("q", egui::Key::Q),
        ("r", egui::Key::R),
        ("p", egui::Key::P),
        ("1", egui::Key::Num1),
        ("2", egui::Key::Num2),
        ("3", egui::Key::Num3),
        ("4", egui::Key::Num4),
        ("[", egui::Key::OpenBracket),
        ("]", egui::Key::CloseBracket),
    ] {
        let _ = dispatch_key(&doc_el, k, false, false);
        let events = drain_runner_events(&runner);
        assert!(has_key_press(&events, exp, false, false), "key={k}");
        assert!(!events.iter().any(|e| matches!(e, egui::Event::Text(_))));
    }
    cleanup_shadow_runner(runner, canvas);
}

#[wasm_bindgen_test]
async fn test_host_router_preserves_slider_step_and_native_text_entry() {
    let (runner, canvas, shadow) = start_shadow_runner().await;
    mount_focusable_roles(
        &runner,
        &[Role::Slider, Role::TextInput, Role::MultilineTextInput],
    );
    let slider_el = shadow_node(&shadow, 2);
    assert!(dispatch_key(&slider_el, "ArrowUp", false, false).default_prevented());
    let _ = slider_el.dispatch_event(&make_shadow_kb_event(
        "keyup", "ArrowUp", false, false, false,
    ));
    let sev = drain_runner_events(&runner);
    assert!(sev.iter().any(|e| matches!(
        e,
        egui::Event::AccessKitActionRequest(r) if r.action == Action::Increment && r.target_node == NodeId(2)
    )));
    assert!(!sev.iter().any(|e| matches!(e, egui::Event::Key { .. })));

    let input_el = shadow_node(&shadow, 3);
    for (k, ctrl) in [
        ("a", false),
        ("ArrowLeft", false),
        ("Backspace", false),
        (" ", false),
        ("c", true),
    ] {
        assert!(!dispatch_key(&input_el, k, ctrl, false).default_prevented());
        assert!(drain_runner_events(&runner).is_empty());
    }
    assert!(!dispatch_key(&shadow_node(&shadow, 4), "Enter", false, false).default_prevented());
    assert!(drain_runner_events(&runner).is_empty());
    assert!(dispatch_key(&input_el, "k", true, false).default_prevented());
    assert!(has_key_press(
        &drain_runner_events(&runner),
        egui::Key::K,
        true,
        false
    ));
    let _ = dispatch_key(&input_el, "Escape", false, false);
    assert!(has_key_press(
        &drain_runner_events(&runner),
        egui::Key::Escape,
        false,
        false
    ));
    let _ = slider_el.dispatch_event(&make_shadow_kb_event("keydown", "a", false, false, true));
    assert!(drain_runner_events(&runner).is_empty());
    cleanup_shadow_runner(runner, canvas);
}

#[wasm_bindgen_test]
fn test_shadow_dom_projects_application_selected_and_orientation() {
    let (doc, _canvas, mut adapter) = setup_canvas_and_adapter();
    let (root_id, app_id, tablist_id, tab_id, sash_id) =
        (NodeId(20), NodeId(21), NodeId(22), NodeId(23), NodeId(24));
    let mut root = Node::new(Role::Window);
    root.set_children(vec![app_id, tablist_id, sash_id]);
    let mut tablist = Node::new(Role::TabList);
    tablist.set_orientation(Orientation::Horizontal);
    tablist.set_children(vec![tab_id]);
    let mut tab = Node::new(Role::Tab);
    tab.set_selected(true);
    let mut sash = Node::new(Role::Splitter);
    sash.set_orientation(Orientation::Vertical);
    adapter.apply_update(
        rooted_update(
            root_id,
            vec![
                (root_id, root),
                (app_id, Node::new(Role::Application)),
                (tablist_id, tablist),
                (tab_id, tab),
                (sash_id, sash),
            ],
            root_id,
        ),
        1.0,
    );
    let host = doc.get_element_by_id("canvas_host").expect("canvas_host");
    let shadow = host.shadow_root().expect("shadow_root");
    assert_eq!(attr(&shadow, 21, "role").as_deref(), Some("application"));
    assert_eq!(
        attr(&shadow, 22, "aria-orientation").as_deref(),
        Some("horizontal")
    );
    assert_eq!(attr(&shadow, 23, "aria-selected").as_deref(), Some("true"));
    assert_eq!(
        attr(&shadow, 24, "aria-orientation").as_deref(),
        Some("vertical")
    );
    adapter.destroy();
    host.remove();
}
