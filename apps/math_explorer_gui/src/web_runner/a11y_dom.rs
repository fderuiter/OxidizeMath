//! Open Shadow DOM mirror for incremental `accesskit_consumer` diffs and action routing.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use crate::accessibility::speech;
use crate::accessibility::tree_adapter::{
    AccessKitTreeAdapter, DomPatch, DomRoleMapping, ProjectedNode,
};
use eframe::egui::accesskit::{NodeId, Rect, TreeUpdate};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    Document, Element, HtmlCanvasElement, HtmlElement, HtmlInputElement, HtmlTextAreaElement,
    ShadowRoot, ShadowRootInit, ShadowRootMode,
};

use super::a11y_dom_events::{bind_shadow_action_listeners, DATA_AK_ID};
use super::events::ListenerHandle;
use super::RunnerCore;

const SHADOW_HOST_ID: &str = "canvas_host";
const A11Y_ROOT_ID: &str = "a11y_tree_root";

/// Projects incremental `AccessKit` tree diffs into an open Shadow DOM around `#the_canvas_id`.
pub(crate) struct ShadowDomA11yAdapter {
    document: Document,
    canvas: HtmlCanvasElement,
    ime_input: Option<HtmlInputElement>,
    tree_root: Element,
    adapter: AccessKitTreeAdapter,
    nodes: HashMap<NodeId, Element>,
    suppress_focus_echo: Rc<Cell<bool>>,
    listeners: Vec<ListenerHandle>,
    zoom_factor: f32,
}

impl ShadowDomA11yAdapter {
    /// Mounts or reuses the open Shadow DOM around `canvas` and binds assistive action listeners.
    pub(crate) fn attach(
        canvas: &HtmlCanvasElement,
        ime_input: Option<HtmlInputElement>,
        core: &Rc<RefCell<Option<RunnerCore>>>,
    ) -> Result<Self, JsValue> {
        let document = web_sys::window()
            .and_then(|w| w.document())
            .ok_or_else(|| JsValue::from_str("Document unavailable for ShadowDomA11yAdapter"))?;
        let shadow_root = ensure_shadow_root(&document, canvas)?;
        let tree_root = ensure_tree_root(&document, &shadow_root)?;
        let suppress_focus_echo = Rc::new(Cell::new(false));
        let listeners = bind_shadow_action_listeners(&tree_root, core, &suppress_focus_echo)?;

        Ok(Self {
            document,
            canvas: canvas.clone(),
            ime_input,
            tree_root,
            adapter: AccessKitTreeAdapter::new(true),
            nodes: HashMap::new(),
            suppress_focus_echo,
            listeners,
            zoom_factor: 1.0,
        })
    }

    /// Consumes a post-pass `AccessKit` `TreeUpdate` and applies incremental Shadow DOM diffs.
    pub(crate) fn apply_update(&mut self, update: TreeUpdate, zoom_factor: f32) {
        self.zoom_factor = zoom_factor;
        let patches = self.adapter.process_update(update);
        for patch in patches {
            self.apply_patch(patch);
        }
    }

    /// Synchronizes host focus state with the `accesskit_consumer::Tree`.
    pub(crate) fn set_host_focused(&mut self, focused: bool) {
        let patches = self.adapter.set_host_focused(focused);
        for patch in patches {
            self.apply_patch(patch);
        }
    }

    /// Returns `true` when focus is inside the Shadow DOM, on `#the_canvas_id`, on `#canvas_host`,
    /// or on the active IME `<input>`.
    pub(crate) fn has_focus(&self) -> bool {
        if self.shadow_active_element().is_some() {
            return true;
        }
        let Some(active) = self.document.active_element() else {
            return false;
        };
        if active == *self.canvas.as_ref() || active.id() == SHADOW_HOST_ID {
            return true;
        }
        self.ime_input
            .as_ref()
            .is_some_and(|ime| active == *ime.as_ref())
    }

    /// Unsubscribes delegated listeners and clears projected Shadow DOM nodes.
    pub(crate) fn destroy(&mut self) {
        for handle in self.listeners.drain(..) {
            handle.unsubscribe();
        }
        self.nodes.clear();
        self.tree_root.set_inner_html("");
    }

    fn shadow_active_element(&self) -> Option<Element> {
        self.tree_root
            .get_root_node()
            .dyn_into::<ShadowRoot>()
            .ok()
            .and_then(|sr| sr.active_element())
    }

    fn apply_patch(&mut self, patch: DomPatch) {
        match patch {
            DomPatch::Create(projected) | DomPatch::Update(projected) => {
                self.upsert_node(&projected);
            }
            DomPatch::Remove(id) => {
                if let Some(el) = self.nodes.remove(&id) {
                    el.remove();
                }
            }
            DomPatch::SetFocus {
                node_id,
                spoken_label,
            } => {
                self.sync_dom_focus(node_id);
                if let Some(label) = spoken_label {
                    let _ = speech::speak_focused_widget(&label);
                }
            }
        }
    }

    fn upsert_node(&mut self, projected: &ProjectedNode) {
        let el = match self.nodes.get(&projected.id).cloned() {
            Some(existing) if element_matches_mapping(&existing, projected.mapping) => existing,
            existing_mismatch => {
                let Ok(created) = create_projected_element(&self.document, projected) else {
                    return;
                };
                if let Some(old) = existing_mismatch {
                    if let Some(old_parent) = old.parent_node() {
                        let _ = old_parent.replace_child(&created, &old);
                    } else {
                        old.remove();
                    }
                }
                self.nodes.insert(projected.id, created.clone());
                created
            }
        };

        let rect = self.canvas.get_bounding_client_rect();
        let zoom = if self.zoom_factor.is_finite() && self.zoom_factor > 0.0 {
            f64::from(self.zoom_factor)
        } else {
            1.0
        };
        sync_element_attributes(&el, projected, (rect.left(), rect.top()), zoom);

        let parent = projected
            .parent_id
            .and_then(|pid| self.nodes.get(&pid).cloned())
            .unwrap_or_else(|| self.tree_root.clone());
        if el.parent_element().as_ref() != Some(&parent) {
            let _ = parent.append_child(&el);
        }
        reconcile_children(&el, &projected.child_ids, &self.nodes);
    }

    fn sync_dom_focus(&self, node_id: Option<NodeId>) {
        if !self.has_focus() {
            return;
        }
        if let Some(el) = node_id.and_then(|id| self.nodes.get(&id)) {
            if is_focusable_element(el) {
                if self.shadow_active_element().as_ref() == Some(el) {
                    return;
                }
                if let Ok(html_el) = el.clone().dyn_into::<HtmlElement>() {
                    self.suppress_focus_echo.set(true);
                    let _ = html_el.focus();
                    self.suppress_focus_echo.set(false);
                }
                return;
            }
        }
        if self.shadow_active_element().is_some() {
            let _ = self.canvas.focus();
        }
    }
}

fn element_matches_mapping(el: &Element, mapping: DomRoleMapping) -> bool {
    el.tag_name().eq_ignore_ascii_case(mapping.tag)
        && el.get_attribute("type").as_deref() == mapping.input_type
}

fn is_focusable_element(el: &Element) -> bool {
    if el.has_attribute("tabindex") {
        return true;
    }
    let tag = el.tag_name();
    tag.eq_ignore_ascii_case("button")
        || tag.eq_ignore_ascii_case("input")
        || tag.eq_ignore_ascii_case("textarea")
        || tag.eq_ignore_ascii_case("a")
}

fn reconcile_children(parent: &Element, child_ids: &[NodeId], nodes: &HashMap<NodeId, Element>) {
    let mut cursor = parent.first_element_child();
    for child_id in child_ids {
        let Some(desired) = nodes.get(child_id) else {
            continue;
        };
        if desired == parent {
            continue;
        }
        if cursor.as_ref() == Some(desired) {
            cursor = desired.next_element_sibling();
            continue;
        }
        let _ = parent.insert_before(desired, cursor.as_ref().map(AsRef::as_ref));
    }
}

fn ensure_shadow_root(doc: &Document, canvas: &HtmlCanvasElement) -> Result<ShadowRoot, JsValue> {
    let host = if let Some(existing) = doc.get_element_by_id(SHADOW_HOST_ID) {
        existing
    } else {
        let wrapper = doc.create_element("div")?;
        wrapper.set_id(SHADOW_HOST_ID);
        wrapper.set_attribute("class", "canvas-host")?;
        if let Some(parent) = canvas.parent_node() {
            parent.insert_before(&wrapper, Some(canvas))?;
            wrapper.append_child(canvas)?;
        }
        wrapper
    };

    if let Some(existing_shadow) = host.shadow_root() {
        return Ok(existing_shadow);
    }

    let shadow = host.attach_shadow(&ShadowRootInit::new(ShadowRootMode::Open))?;
    let style = doc.create_element("style")?;
    style.set_text_content(Some(
        ":host{display:block;position:relative;width:100%;height:100%;}\
         #a11y_tree_root{position:fixed;inset:0;pointer-events:none;overflow:hidden;opacity:0.001;}",
    ));
    shadow.append_child(&style)?;
    let slot = doc.create_element("slot")?;
    shadow.append_child(&slot)?;
    Ok(shadow)
}

fn ensure_tree_root(doc: &Document, shadow: &ShadowRoot) -> Result<Element, JsValue> {
    if let Some(existing) = shadow.get_element_by_id(A11Y_ROOT_ID) {
        existing.set_inner_html("");
        return Ok(existing);
    }
    let root = doc.create_element("div")?;
    root.set_id(A11Y_ROOT_ID);
    shadow.append_child(&root)?;
    Ok(root)
}

fn create_projected_element(doc: &Document, node: &ProjectedNode) -> Result<Element, JsValue> {
    let el = doc.create_element(node.mapping.tag)?;
    el.set_attribute(DATA_AK_ID, &node.id.0.to_string())?;
    if let Some(input_type) = node.mapping.input_type {
        el.set_attribute("type", input_type)?;
    }
    if let Some(role) = node.mapping.aria_role {
        el.set_attribute("role", role)?;
    }
    Ok(el)
}

fn sync_element_attributes(
    el: &Element,
    node: &ProjectedNode,
    canvas_origin: (f64, f64),
    zoom: f64,
) {
    set_or_remove_attr(el, "role", node.mapping.aria_role);
    set_or_remove_attr(
        el,
        "aria-label",
        (!node.label.is_empty()).then_some(node.label.as_str()),
    );
    set_or_remove_attr(el, "aria-checked", node.checked);
    set_or_remove_attr(
        el,
        "aria-selected",
        node.selected.map(|b| if b { "true" } else { "false" }),
    );
    set_or_remove_attr(el, "aria-orientation", node.orientation);
    set_or_remove_attr(
        el,
        "aria-expanded",
        node.expanded.map(|b| if b { "true" } else { "false" }),
    );
    set_or_remove_attr(el, "aria-disabled", node.disabled.then_some("true"));
    set_or_remove_attr(el, "aria-hidden", node.hidden.then_some("true"));
    set_or_remove_attr(el, "aria-live", node.aria_live);
    set_or_remove_attr(el, "aria-atomic", node.aria_atomic.then_some("true"));
    set_or_remove_attr(el, "tabindex", node.focusable.then_some("0"));

    sync_toggle_state(el, node);
    sync_numeric_and_text_value(el, node);
    sync_element_bounds(el, node.bounds, canvas_origin, zoom);
}

fn sync_toggle_state(el: &Element, node: &ProjectedNode) {
    if !matches!(node.mapping.input_type, Some("checkbox" | "radio")) {
        return;
    }
    let Ok(input) = el.clone().dyn_into::<HtmlInputElement>() else {
        return;
    };
    match node.checked {
        Some("true") => {
            input.set_checked(true);
            input.set_indeterminate(false);
        }
        Some("false") => {
            input.set_checked(false);
            input.set_indeterminate(false);
        }
        Some("mixed") => {
            input.set_checked(false);
            input.set_indeterminate(true);
        }
        _ => {
            input.set_indeterminate(false);
        }
    }
}

fn sync_numeric_and_text_value(el: &Element, node: &ProjectedNode) {
    set_or_remove_attr(el, "aria-valuetext", node.value.as_deref());
    if let Some(val) = &node.value {
        if node.mapping.tag == "span" {
            el.set_text_content(Some(val));
        }
    } else if node.mapping.tag == "button" && !node.label.is_empty() {
        el.set_text_content(Some(&node.label));
    }

    if let Some(num) = node.numeric_value {
        let s = num.to_string();
        let _ = el.set_attribute("aria-valuenow", &s);
        if let Ok(input) = el.clone().dyn_into::<HtmlInputElement>() {
            if input.value() != s {
                input.set_value(&s);
            }
        }
    } else if let Some(val) = &node.value {
        sync_text_control_value(el, node, val);
    }

    if let Some(min) = node.min_numeric_value {
        let s = min.to_string();
        let _ = el.set_attribute("aria-valuemin", &s);
        let _ = el.set_attribute("min", &s);
    }
    if let Some(max) = node.max_numeric_value {
        let s = max.to_string();
        let _ = el.set_attribute("aria-valuemax", &s);
        let _ = el.set_attribute("max", &s);
    }
    if let Some(step) = node.numeric_value_step {
        let _ = el.set_attribute("step", &step.to_string());
    }
}

fn sync_text_control_value(el: &Element, node: &ProjectedNode, val: &str) {
    if node.mapping.tag == "textarea" {
        if let Ok(textarea) = el.clone().dyn_into::<HtmlTextAreaElement>() {
            if textarea.value() != val {
                textarea.set_value(val);
            }
        }
    } else if node.mapping.tag == "input"
        && !matches!(node.mapping.input_type, Some("checkbox" | "radio"))
    {
        if let Ok(input) = el.clone().dyn_into::<HtmlInputElement>() {
            if input.value() != val {
                input.set_value(val);
            }
        }
    }
}

fn sync_element_bounds(el: &Element, bounds: Option<Rect>, canvas_origin: (f64, f64), zoom: f64) {
    let Ok(html_el) = el.clone().dyn_into::<HtmlElement>() else {
        return;
    };
    let style = html_el.style();
    if let Some(rect) = bounds {
        let left = canvas_origin.0 + rect.x0 * zoom;
        let top = canvas_origin.1 + rect.y0 * zoom;
        let width = (rect.x1 - rect.x0).max(0.0) * zoom;
        let height = (rect.y1 - rect.y0).max(0.0) * zoom;
        let _ = style.set_property("position", "fixed");
        let _ = style.set_property("left", &format!("{left:.1}px"));
        let _ = style.set_property("top", &format!("{top:.1}px"));
        let _ = style.set_property("width", &format!("{width:.1}px"));
        let _ = style.set_property("height", &format!("{height:.1}px"));
    } else {
        let _ = style.remove_property("position");
        let _ = style.remove_property("left");
        let _ = style.remove_property("top");
        let _ = style.remove_property("width");
        let _ = style.remove_property("height");
    }
}

fn set_or_remove_attr(el: &Element, name: &str, value: Option<&str>) {
    match value {
        Some(v) => {
            let _ = el.set_attribute(name, v);
        }
        None => {
            let _ = el.remove_attribute(name);
        }
    }
}
