//! Open Shadow DOM mirror for incremental `accesskit_consumer` diffs and action routing.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use crate::accessibility::speech;
use crate::accessibility::tree_adapter::{
    AccessKitTreeAdapter, DomPatch, DomRoleMapping, ProjectedNode,
};
use eframe::egui::accesskit::{NodeId, TreeUpdate};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    Document, Element, HtmlCanvasElement, HtmlElement, HtmlInputElement, ShadowRoot,
    ShadowRootInit, ShadowRootMode,
};

use super::a11y_dom_attrs::sync_element_attributes;
use super::a11y_dom_events::{bind_shadow_action_listeners, DATA_AK_ID};
use super::events::ListenerHandle;
use super::RunnerCore;

const SHADOW_HOST_ID: &str = crate::web_shell_contract::DOM_ID_CANVAS_HOST;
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
    is_composing: Rc<Cell<bool>>,
    shadow_focus_engaged: Cell<bool>,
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
        let is_composing = Rc::new(Cell::new(false));
        let listeners =
            bind_shadow_action_listeners(&tree_root, core, &suppress_focus_echo, &is_composing)?;

        Ok(Self {
            document,
            canvas: canvas.clone(),
            ime_input,
            tree_root,
            adapter: AccessKitTreeAdapter::new(true),
            nodes: HashMap::new(),
            suppress_focus_echo,
            is_composing,
            shadow_focus_engaged: Cell::new(true),
            listeners,
            zoom_factor: 1.0,
        })
    }

    /// Controls whether `AccessKit` focus patches transfer DOM focus from `#the_canvas_id`
    /// into projected `#a11y_tree_root` controls.
    pub(crate) fn set_shadow_focus_engaged(&self, engaged: bool) {
        self.shadow_focus_engaged.set(engaged);
    }

    /// Consumes a post-pass `AccessKit` `TreeUpdate` and applies incremental Shadow DOM diffs.
    pub(crate) fn apply_update(&mut self, update: TreeUpdate, zoom_factor: f32) {
        self.zoom_factor = zoom_factor;
        let patches = self.adapter.process_update(update);
        self.apply_patches(patches);
    }

    /// Synchronizes host focus state with the `accesskit_consumer::Tree`.
    pub(crate) fn set_host_focused(&mut self, focused: bool) {
        let patches = self.adapter.set_host_focused(focused);
        self.apply_patches(patches);
    }

    fn apply_patches(&mut self, patches: Vec<DomPatch>) {
        if patches.is_empty() {
            return;
        }
        let prev_shadow_active = self.shadow_active_element();
        let rect = self.canvas.get_bounding_client_rect();
        let canvas_origin = (rect.left(), rect.top());
        let mut saw_focus_patch = false;
        for patch in patches {
            if matches!(patch, DomPatch::SetFocus { .. }) {
                saw_focus_patch = true;
            }
            self.apply_patch(patch, canvas_origin);
        }
        if !saw_focus_patch {
            self.restore_reconciled_focus(prev_shadow_active);
        }
    }

    fn restore_reconciled_focus(&self, prev_shadow_active: Option<Element>) {
        let Some(prev) = prev_shadow_active else {
            return;
        };
        if self.shadow_active_element().is_some() {
            return;
        }
        if prev.is_connected() {
            if let Ok(html_el) = prev.dyn_into::<HtmlElement>() {
                self.suppress_focus_echo.set(true);
                let _ = html_el.focus();
                self.suppress_focus_echo.set(false);
            }
        } else {
            let _ = self.canvas.focus();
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
        self.is_composing.set(false);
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

    fn apply_patch(&mut self, patch: DomPatch, canvas_origin: (f64, f64)) {
        match patch {
            DomPatch::Create(projected) | DomPatch::Update(projected) => {
                self.upsert_node(&projected, canvas_origin);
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

    fn upsert_node(&mut self, projected: &ProjectedNode, canvas_origin: (f64, f64)) {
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

        let zoom = if self.zoom_factor.is_finite() && self.zoom_factor > 0.0 {
            f64::from(self.zoom_factor)
        } else {
            1.0
        };
        let is_composing_active =
            self.is_composing.get() && self.shadow_active_element().as_ref() == Some(&el);
        sync_element_attributes(&el, projected, canvas_origin, zoom, is_composing_active);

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
        if !self.shadow_focus_engaged.get() || !self.has_focus() {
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
    if el.has_attribute("disabled") || el.get_attribute("aria-disabled").as_deref() == Some("true")
    {
        return false;
    }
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
