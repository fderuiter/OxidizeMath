//! Open Shadow DOM mirror for incremental `accesskit_consumer` diffs and action routing.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use crate::accessibility::speech;
use crate::accessibility::tree_adapter::{
    translate_shadow_event, AccessKitTreeAdapter, DomPatch, ProjectedNode, ShadowDomEvent,
};
use eframe::egui;
use eframe::egui::accesskit::{NodeId, TreeUpdate};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    Document, Element, FocusEvent, HtmlCanvasElement, HtmlElement, HtmlInputElement, KeyboardEvent,
    ShadowRoot, ShadowRootInit, ShadowRootMode,
};

use super::events::{add_listener, ListenerHandle};
use super::RunnerCore;

const DATA_AK_ID: &str = "data-accesskit-id";
const SHADOW_HOST_ID: &str = "canvas_host";
const A11Y_ROOT_ID: &str = "a11y_tree_root";

/// Projects incremental `AccessKit` tree diffs into an open Shadow DOM around `#the_canvas_id`.
pub(crate) struct ShadowDomA11yAdapter {
    document: Document,
    tree_root: Element,
    adapter: AccessKitTreeAdapter,
    nodes: HashMap<NodeId, Element>,
    suppress_focus_echo: Rc<Cell<bool>>,
    listeners: Vec<ListenerHandle>,
}

impl ShadowDomA11yAdapter {
    /// Mounts or reuses the open Shadow DOM around `canvas` and binds assistive action listeners.
    pub(crate) fn attach(
        canvas: &HtmlCanvasElement,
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
            tree_root,
            adapter: AccessKitTreeAdapter::new(true),
            nodes: HashMap::new(),
            suppress_focus_echo,
            listeners,
        })
    }

    /// Consumes a post-pass `AccessKit` `TreeUpdate` and applies incremental Shadow DOM diffs.
    pub(crate) fn apply_update(&mut self, update: TreeUpdate) {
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

    /// Returns `true` if the active element inside the Shadow DOM holds focus.
    pub(crate) fn has_focus(&self) -> bool {
        self.tree_root
            .get_root_node()
            .dyn_into::<ShadowRoot>()
            .ok()
            .and_then(|sr| sr.active_element())
            .is_some()
    }

    /// Unsubscribes delegated listeners and clears projected Shadow DOM nodes.
    pub(crate) fn destroy(&mut self) {
        for handle in self.listeners.drain(..) {
            handle.unsubscribe();
        }
        self.nodes.clear();
        self.tree_root.set_inner_html("");
    }

    fn apply_patch(&mut self, patch: DomPatch) {
        match patch {
            DomPatch::Create(projected) => self.upsert_node(&projected, true),
            DomPatch::Update(projected) => self.upsert_node(&projected, false),
            DomPatch::Remove(id) => {
                if let Some(el) = self.nodes.remove(&id) {
                    el.remove();
                }
            }
            DomPatch::SetFocus {
                node_id,
                spoken_label,
            } => {
                if let Some(id) = node_id {
                    self.sync_dom_focus(id);
                }
                if let Some(label) = spoken_label {
                    let _ = speech::speak_focused_widget(&label);
                }
            }
        }
    }

    fn upsert_node(&mut self, projected: &ProjectedNode, is_new: bool) {
        let el = if is_new || !self.nodes.contains_key(&projected.id) {
            let Ok(created) = create_projected_element(&self.document, projected) else {
                return;
            };
            self.nodes.insert(projected.id, created.clone());
            created
        } else {
            self.nodes[&projected.id].clone()
        };

        sync_element_attributes(&el, projected);
        let parent = projected
            .parent_id
            .and_then(|pid| self.nodes.get(&pid).cloned())
            .unwrap_or_else(|| self.tree_root.clone());
        if el.parent_element().as_ref() != Some(&parent) {
            let _ = parent.append_child(&el);
        }
        for child_id in &projected.child_ids {
            if let Some(child_el) = self.nodes.get(child_id) {
                let _ = el.append_child(child_el);
            }
        }
    }

    fn sync_dom_focus(&self, node_id: NodeId) {
        let Some(el) = self.nodes.get(&node_id) else {
            return;
        };
        if !self.has_focus() {
            return;
        }
        if let Ok(html_el) = el.clone().dyn_into::<HtmlElement>() {
            self.suppress_focus_echo.set(true);
            let _ = html_el.focus();
            self.suppress_focus_echo.set(false);
        }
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

fn sync_element_attributes(el: &Element, node: &ProjectedNode) {
    set_or_remove_attr(
        el,
        "aria-label",
        (!node.label.is_empty()).then_some(node.label.as_str()),
    );
    set_or_remove_attr(el, "aria-checked", node.checked);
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

    sync_numeric_and_text_value(el, node);
}

fn sync_numeric_and_text_value(el: &Element, node: &ProjectedNode) {
    if let Some(val) = &node.value {
        let _ = el.set_attribute("aria-valuetext", val);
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
            input.set_value(&s);
        }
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

fn parse_target_node_id(event: &web_sys::Event) -> Option<NodeId> {
    let target = event.target()?.dyn_into::<Element>().ok()?;
    let raw = target.get_attribute(DATA_AK_ID)?;
    raw.parse::<u64>().ok().map(NodeId)
}

fn bind_shadow_input_listener(
    target: &web_sys::EventTarget,
    core: &Rc<RefCell<Option<RunnerCore>>>,
) -> Result<ListenerHandle, JsValue> {
    let core_input = Rc::clone(core);
    add_listener(target, "input", move |ev: web_sys::Event| {
        let Some(id) = parse_target_node_id(&ev) else {
            return;
        };
        let Some(input) = ev
            .target()
            .and_then(|t| t.dyn_into::<HtmlInputElement>().ok())
        else {
            return;
        };
        let shadow_ev = if input.type_() == "range" {
            input
                .value()
                .parse::<f64>()
                .ok()
                .map(|v| ShadowDomEvent::SetNumericValue(id, v))
        } else {
            Some(ShadowDomEvent::SetTextValue(id, input.value()))
        };
        if let Some(se) = shadow_ev {
            let req = translate_shadow_event(se);
            super::push_event_and_repaint(&core_input, egui::Event::AccessKitActionRequest(req));
        }
    })
}

fn bind_shadow_action_listeners(
    tree_root: &Element,
    core: &Rc<RefCell<Option<RunnerCore>>>,
    suppress_focus_echo: &Rc<Cell<bool>>,
) -> Result<Vec<ListenerHandle>, JsValue> {
    let target: web_sys::EventTarget = tree_root.clone().into();
    let mut handles = Vec::with_capacity(4);

    let core_focus = Rc::clone(core);
    let suppress = Rc::clone(suppress_focus_echo);
    handles.push(add_listener(&target, "focusin", move |ev: FocusEvent| {
        if suppress.get() {
            return;
        }
        if let Some(id) = parse_target_node_id(ev.as_ref()) {
            let req = translate_shadow_event(ShadowDomEvent::Focus(id));
            super::push_event_and_repaint(&core_focus, egui::Event::AccessKitActionRequest(req));
        }
    })?);

    let core_click = Rc::clone(core);
    handles.push(add_listener(
        &target,
        "click",
        move |ev: web_sys::MouseEvent| {
            if let Some(id) = parse_target_node_id(ev.as_ref()) {
                let req = translate_shadow_event(ShadowDomEvent::Click(id));
                super::push_event_and_repaint(
                    &core_click,
                    egui::Event::AccessKitActionRequest(req),
                );
            }
        },
    )?);

    let core_key = Rc::clone(core);
    handles.push(add_listener(
        &target,
        "keydown",
        move |ev: KeyboardEvent| {
            let Some(id) = parse_target_node_id(ev.as_ref()) else {
                return;
            };
            let shadow_ev = match ev.key().as_str() {
                "ArrowUp" | "ArrowRight" | "PageUp" => Some(ShadowDomEvent::Increment(id)),
                "ArrowDown" | "ArrowLeft" | "PageDown" => Some(ShadowDomEvent::Decrement(id)),
                _ => None,
            };
            if let Some(se) = shadow_ev {
                ev.prevent_default();
                let req = translate_shadow_event(se);
                super::push_event_and_repaint(&core_key, egui::Event::AccessKitActionRequest(req));
            }
        },
    )?);

    handles.push(bind_shadow_input_listener(&target, core)?);
    Ok(handles)
}
