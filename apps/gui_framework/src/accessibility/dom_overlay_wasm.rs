//! WebAssembly DOM synchronization backend for the sibling `#accesskit_dom_overlay` container.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use super::dom_overlay::{
    project_accesskit_update, queue_click_action, queue_focus_action, queue_numeric_value_action,
    queue_text_value_action, MirroredControlSpec, DOM_ID_ACCESSKIT_OVERLAY,
};
use crate::web_shell_contract;
use eframe::egui;
use eframe::egui::accesskit::NodeId;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use wasm_bindgen::closure::Closure;
use wasm_bindgen::JsCast;

thread_local! {
    static ACTIVE_OVERLAY_CTX: RefCell<Option<egui::Context>> = const { RefCell::new(None) };
}

pub(crate) fn register_active_context(ctx: &egui::Context) {
    ACTIVE_OVERLAY_CTX.with(|slot| {
        *slot.borrow_mut() = Some(ctx.clone());
    });
}

fn request_overlay_repaint() {
    ACTIVE_OVERLAY_CTX.with(|slot| {
        if let Some(ctx) = slot.borrow().as_ref() {
            ctx.request_repaint();
        }
    });
}

/// Ensures `#accesskit_dom_overlay` exists as a sibling beside `#the_canvas_id`.
pub(crate) fn ensure_overlay_container(doc: &web_sys::Document) -> Option<web_sys::Element> {
    if let Some(existing) = doc.get_element_by_id(DOM_ID_ACCESSKIT_OVERLAY) {
        return Some(existing);
    }
    let container = doc.create_element("div").ok()?;
    container.set_id(DOM_ID_ACCESSKIT_OVERLAY);
    let _ = container.set_attribute("class", "accesskit-overlay");
    let _ = container.set_attribute("role", "region");
    let _ = container.set_attribute("aria-label", "Math Explorer Interactive Controls");

    if let Some(canvas) = doc.get_element_by_id(web_shell_contract::DOM_ID_CANVAS) {
        if let Some(parent) = canvas.parent_node() {
            let _ = parent.insert_before(&container, canvas.next_sibling().as_ref());
            return Some(container);
        }
    }
    if let Some(body) = doc.body() {
        let _ = body.append_child(&container);
    }
    Some(container)
}

fn toggle_element_inert(el: &web_sys::Element, inert: bool) {
    if inert {
        let _ = el.set_attribute("inert", "");
        let _ = el.set_attribute("aria-hidden", "true");
    } else {
        let _ = el.remove_attribute("inert");
        let _ = el.remove_attribute("aria-hidden");
    }
}

/// Synchronizes `inert` and `aria-hidden` on `#accesskit_dom_overlay`, `#canvas_host`,
/// and `#a11y_tree_root` inside its shadow root alongside `#the_canvas_id`.
pub fn set_overlay_inert(doc: &web_sys::Document, inert: bool) {
    if let Some(container) = doc.get_element_by_id(DOM_ID_ACCESSKIT_OVERLAY) {
        toggle_element_inert(&container, inert);
    }
    if let Some(host) = doc.get_element_by_id(web_shell_contract::DOM_ID_CANVAS_HOST) {
        toggle_element_inert(&host, inert);
        if let Some(shadow) = host.shadow_root() {
            if let Some(tree_root) = shadow.get_element_by_id("a11y_tree_root") {
                toggle_element_inert(&tree_root, inert);
            }
            if inert {
                if let Some(active) = shadow
                    .active_element()
                    .and_then(|el| el.dyn_into::<web_sys::HtmlElement>().ok())
                {
                    let _ = active.blur();
                }
            }
        }
        if inert {
            if let Ok(html_host) = host.dyn_into::<web_sys::HtmlElement>() {
                if doc.active_element().as_ref() == Some(html_host.as_ref()) {
                    let _ = html_host.blur();
                }
            }
        }
    }
}

fn compute_specs_signature(specs: &[MirroredControlSpec], has_internal_focus: bool) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    has_internal_focus.hash(&mut hasher);
    specs.len().hash(&mut hasher);
    for spec in specs {
        spec.node_id.0.hash(&mut hasher);
        spec.tag.hash(&mut hasher);
        spec.input_type.hash(&mut hasher);
        spec.aria_role.hash(&mut hasher);
        spec.label.hash(&mut hasher);
        spec.value.hash(&mut hasher);
        spec.numeric_value.map(f64::to_bits).hash(&mut hasher);
        spec.min_value.map(f64::to_bits).hash(&mut hasher);
        spec.max_value.map(f64::to_bits).hash(&mut hasher);
        spec.checked.hash(&mut hasher);
        spec.expanded.hash(&mut hasher);
        spec.disabled.hash(&mut hasher);
        spec.focusable.hash(&mut hasher);
        if let Some(b) = spec.bounds_css {
            for coord in b {
                coord.round().to_bits().hash(&mut hasher);
            }
        }
    }
    hasher.finish()
}

fn bind_node_listeners(el: &web_sys::Element, node_id: NodeId, input_type: Option<&'static str>) {
    let on_focus = Closure::wrap(Box::new(move |_event: web_sys::Event| {
        queue_focus_action(node_id);
        request_overlay_repaint();
    }) as Box<dyn FnMut(web_sys::Event)>);
    let _ = el.add_event_listener_with_callback("focus", on_focus.as_ref().unchecked_ref());
    on_focus.forget();

    let on_click = Closure::wrap(Box::new(move |_event: web_sys::Event| {
        queue_click_action(node_id);
        request_overlay_repaint();
    }) as Box<dyn FnMut(web_sys::Event)>);
    let _ = el.add_event_listener_with_callback("click", on_click.as_ref().unchecked_ref());
    on_click.forget();

    if let Some(kind) = input_type {
        let is_range = kind == "range";
        let is_text = kind == "text";
        if is_range || is_text {
            let on_input = Closure::wrap(Box::new(move |event: web_sys::Event| {
                let Some(input) = event
                    .target()
                    .and_then(|t| t.dyn_into::<web_sys::HtmlInputElement>().ok())
                else {
                    return;
                };
                if is_range {
                    if let Ok(val) = input.value().parse::<f64>() {
                        queue_numeric_value_action(node_id, val);
                        request_overlay_repaint();
                    }
                } else {
                    queue_text_value_action(node_id, input.value());
                    request_overlay_repaint();
                }
            }) as Box<dyn FnMut(web_sys::Event)>);
            let _ = el.add_event_listener_with_callback("input", on_input.as_ref().unchecked_ref());
            let _ =
                el.add_event_listener_with_callback("change", on_input.as_ref().unchecked_ref());
            on_input.forget();
        }
    }
}

fn apply_spec_attributes(el: &web_sys::Element, spec: &MirroredControlSpec) {
    if let Some(role) = spec.aria_role {
        let _ = el.set_attribute("role", role);
    } else {
        let _ = el.remove_attribute("role");
    }
    if !spec.label.is_empty() {
        let _ = el.set_attribute("aria-label", &spec.label);
        if spec.tag == "button" {
            el.set_text_content(Some(&spec.label));
        }
    }
    if let Some(ref val) = spec.value {
        let _ = el.set_attribute("aria-valuetext", val);
    } else {
        let _ = el.remove_attribute("aria-valuetext");
    }
    apply_numeric_and_toggle_attrs(el, spec);
    if let Some(expanded) = spec.expanded {
        let _ = el.set_attribute("aria-expanded", if expanded { "true" } else { "false" });
    } else {
        let _ = el.remove_attribute("aria-expanded");
    }
    if spec.disabled {
        let _ = el.set_attribute("aria-disabled", "true");
        let _ = el.set_attribute("disabled", "");
    } else {
        let _ = el.remove_attribute("aria-disabled");
        let _ = el.remove_attribute("disabled");
    }
    let _ = el.set_attribute("tabindex", if spec.focusable { "0" } else { "-1" });
    if let Some([left, top, width, height]) = spec.bounds_css {
        let style =
            format!("left:{left:.1}px;top:{top:.1}px;width:{width:.1}px;height:{height:.1}px;");
        let _ = el.set_attribute("style", &style);
    }
}

fn apply_numeric_and_toggle_attrs(el: &web_sys::Element, spec: &MirroredControlSpec) {
    if let Some(min) = spec.min_value {
        let min_str = min.to_string();
        let _ = el.set_attribute("min", &min_str);
        let _ = el.set_attribute("aria-valuemin", &min_str);
    }
    if let Some(max) = spec.max_value {
        let max_str = max.to_string();
        let _ = el.set_attribute("max", &max_str);
        let _ = el.set_attribute("aria-valuemax", &max_str);
    }
    if let Some(num) = spec.numeric_value {
        let num_str = num.to_string();
        let _ = el.set_attribute("aria-valuenow", &num_str);
        if let Ok(input) = el.clone().dyn_into::<web_sys::HtmlInputElement>() {
            if input.value() != num_str {
                input.set_value(&num_str);
            }
        }
    } else if spec.input_type == Some("text") {
        if let (Some(ref text), Ok(input)) = (
            &spec.value,
            el.clone().dyn_into::<web_sys::HtmlInputElement>(),
        ) {
            if input.value() != *text {
                input.set_value(text);
            }
        }
    }
    if let Some(checked) = spec.checked {
        let _ = el.set_attribute("aria-checked", if checked { "true" } else { "false" });
        if let Ok(input) = el.clone().dyn_into::<web_sys::HtmlInputElement>() {
            input.set_checked(checked);
        }
    }
}

fn collect_existing_elements(container: &web_sys::Element) -> HashMap<String, web_sys::Element> {
    let mut existing = HashMap::new();
    let mut next = container.first_element_child();
    while let Some(child) = next {
        next = child.next_element_sibling();
        if let Some(key) = child.get_attribute("data-ak-node-id") {
            existing.insert(key, child);
        }
    }
    existing
}

fn create_mirrored_element(
    doc: &web_sys::Document,
    key: &str,
    spec: &MirroredControlSpec,
) -> Option<web_sys::Element> {
    let el = doc.create_element(spec.tag).ok()?;
    let _ = el.set_attribute("class", "accesskit-node");
    let _ = el.set_attribute("data-ak-node-id", key);
    if spec.tag == "button" {
        let _ = el.set_attribute("type", "button");
    } else if let Some(kind) = spec.input_type {
        let _ = el.set_attribute("type", kind);
        if kind == "range" {
            let _ = el.set_attribute("step", "any");
        }
    }
    bind_node_listeners(&el, spec.node_id, spec.input_type);
    Some(el)
}

/// Mirrors active `AccessKit` nodes into `#accesskit_dom_overlay` and returns the new signature.
pub(crate) fn sync_dom_overlay(
    update: &egui::accesskit::TreeUpdate,
    pixels_per_point: f32,
    prev_signature: u64,
) -> u64 {
    let Some(doc) = web_sys::window().and_then(|w| w.document()) else {
        return prev_signature;
    };
    let root_id = update.tree.as_ref().map_or_else(
        || egui::accesskit::NodeId(egui::accesskit_root_id().value()),
        |tree| tree.root,
    );
    let has_internal_focus = update.focus != root_id;
    if let Some(canvas) = doc.get_element_by_id(web_shell_contract::DOM_ID_CANVAS) {
        let _ = canvas.set_attribute(
            "data-internal-focus",
            if has_internal_focus { "true" } else { "false" },
        );
    }

    let specs = project_accesskit_update(update, pixels_per_point);
    let sig = compute_specs_signature(&specs, has_internal_focus);
    if sig == prev_signature && doc.get_element_by_id(DOM_ID_ACCESSKIT_OVERLAY).is_some() {
        return sig;
    }

    let Some(container) = ensure_overlay_container(&doc) else {
        return sig;
    };
    let mut existing = collect_existing_elements(&container);
    let mut active_keys = HashSet::with_capacity(specs.len());

    for spec in &specs {
        let key = spec.node_id.0.to_string();
        active_keys.insert(key.clone());
        let reusable = existing
            .get(&key)
            .filter(|el| {
                el.tag_name().eq_ignore_ascii_case(spec.tag)
                    && el.get_attribute("type").as_deref()
                        == spec
                            .input_type
                            .or((spec.tag == "button").then_some("button"))
            })
            .cloned();
        let el = match reusable {
            Some(found) => found,
            None => {
                if let Some(old) = existing.remove(&key) {
                    old.remove();
                }
                let Some(created) = create_mirrored_element(&doc, &key, spec) else {
                    continue;
                };
                let _ = container.append_child(&created);
                created
            }
        };
        apply_spec_attributes(&el, spec);
    }

    for (key, stale) in existing {
        if !active_keys.contains(&key) {
            stale.remove();
        }
    }
    sig
}
