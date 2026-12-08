//! Headless browser `#[wasm_bindgen_test]` suite for Shadow DOM focus, reconciliation,
//! control state/geometry sync, and modal overlay inertness.

#![cfg_attr(any(), verified(opt_out = "tests"))]
use super::a11y_dom::ShadowDomA11yAdapter;
use eframe::egui::accesskit::{Action, Node, NodeId, Rect, Role, Toggled, Tree, TreeUpdate};
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::JsCast;
use wasm_bindgen_test::wasm_bindgen_test;
use web_sys::{HtmlCanvasElement, HtmlElement, HtmlInputElement, HtmlTextAreaElement};

fn setup_canvas_and_adapter() -> (web_sys::Document, HtmlCanvasElement, ShadowDomA11yAdapter) {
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
        TreeUpdate {
            nodes: vec![
                (root_id, root.clone()),
                (btn_id, btn.clone()),
                (txt_id, txt),
            ],
            tree: Some(Tree::new(root_id)),
            focus: btn_id,
        },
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

    adapter.apply_update(
        TreeUpdate {
            nodes: vec![(root_id, root), (cb_id, cb), (ta_id, ta)],
            tree: Some(Tree::new(root_id)),
            focus: root_id,
        },
        1.0,
    );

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
    assert_eq!(
        cb_html.style().get_property_value("width").as_deref(),
        Ok("20.0px")
    );
    assert_eq!(
        cb_html.style().get_property_value("height").as_deref(),
        Ok("24.0px")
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
