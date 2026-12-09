//! Attribute, live-region text, numeric range, and geometry sync for projected Shadow DOM nodes.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use crate::accessibility::tree_adapter::ProjectedNode;
use eframe::egui::accesskit::Rect;
use wasm_bindgen::JsCast;
use web_sys::{Element, HtmlElement, HtmlInputElement, HtmlTextAreaElement};

pub(super) fn sync_element_attributes(
    el: &Element,
    node: &ProjectedNode,
    canvas_origin: (f64, f64),
    zoom: f64,
    is_composing_active: bool,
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
    if matches!(node.mapping.tag, "button" | "input" | "textarea") {
        set_or_remove_attr(el, "disabled", node.disabled.then_some(""));
    }
    set_or_remove_attr(el, "aria-hidden", node.hidden.then_some("true"));
    set_or_remove_attr(el, "aria-live", node.aria_live);
    set_or_remove_attr(el, "aria-atomic", node.aria_atomic.then_some("true"));
    set_or_remove_attr(
        el,
        "tabindex",
        (node.focusable && !node.disabled).then_some("0"),
    );

    sync_toggle_state(el, node);
    sync_numeric_and_text_value(el, node, is_composing_active);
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

fn sync_live_and_static_text(el: &Element, node: &ProjectedNode) {
    if matches!(node.mapping.aria_role, Some("alert" | "status")) {
        if node.child_ids.is_empty() {
            let text = node
                .value
                .as_deref()
                .filter(|v| !v.is_empty())
                .unwrap_or(node.label.as_str());
            if el.text_content().as_deref() != Some(text) {
                el.set_text_content(Some(text));
            }
        }
        return;
    }
    if let Some(val) = &node.value {
        if node.mapping.tag == "span" && el.text_content().as_deref() != Some(val.as_str()) {
            el.set_text_content(Some(val));
        }
    } else if node.mapping.tag == "button"
        && !node.label.is_empty()
        && el.text_content().as_deref() != Some(node.label.as_str())
    {
        el.set_text_content(Some(&node.label));
    }
}

fn sync_numeric_bounds(el: &Element, node: &ProjectedNode) {
    let min_str = node.min_numeric_value.map(|v| v.to_string());
    set_or_remove_attr(el, "aria-valuemin", min_str.as_deref());
    set_or_remove_attr(el, "min", min_str.as_deref());

    let max_str = node.max_numeric_value.map(|v| v.to_string());
    set_or_remove_attr(el, "aria-valuemax", max_str.as_deref());
    set_or_remove_attr(el, "max", max_str.as_deref());

    let is_range = node.mapping.tag == "input" && node.mapping.input_type == Some("range");
    if let Some(step) = node.numeric_value_step {
        let s = step.to_string();
        set_or_remove_attr(el, "step", Some(&s));
    } else if is_range {
        set_or_remove_attr(el, "step", Some("any"));
    } else {
        set_or_remove_attr(el, "step", None);
    }
}

fn sync_numeric_and_text_value(el: &Element, node: &ProjectedNode, is_composing_active: bool) {
    set_or_remove_attr(el, "aria-valuetext", node.value.as_deref());
    sync_live_and_static_text(el, node);
    sync_numeric_bounds(el, node);

    if let Some(num) = node.numeric_value {
        let s = num.to_string();
        let _ = el.set_attribute("aria-valuenow", &s);
        if !is_composing_active {
            if let Ok(input) = el.clone().dyn_into::<HtmlInputElement>() {
                if input.value() != s {
                    input.set_value(&s);
                }
            }
        }
    } else {
        let _ = el.remove_attribute("aria-valuenow");
        if let Some(val) = &node.value {
            sync_text_control_value(el, node, val, is_composing_active);
        }
    }
}

fn sync_text_control_value(
    el: &Element,
    node: &ProjectedNode,
    val: &str,
    is_composing_active: bool,
) {
    if is_composing_active {
        return;
    }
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
