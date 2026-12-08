//! Delegated Shadow DOM assistive event listeners and role-scoped keyboard routing.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use crate::accessibility::tree_adapter::{translate_shadow_event, ShadowDomEvent};
use eframe::egui;
use eframe::egui::accesskit::NodeId;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    Element, EventTarget, FocusEvent, HtmlInputElement, HtmlTextAreaElement, KeyboardEvent,
};

use super::events::{add_listener, ListenerHandle};
use super::input::{modifiers_from_kb, translate_key};
use super::RunnerCore;

pub(super) const DATA_AK_ID: &str = "data-accesskit-id";

fn parse_target_node_id(event: &web_sys::Event) -> Option<NodeId> {
    let target = event.target()?.dyn_into::<Element>().ok()?;
    let raw = target.get_attribute(DATA_AK_ID)?;
    raw.parse::<u64>().ok().map(NodeId)
}

fn is_numeric_step_control(el: &Element) -> bool {
    el.get_attribute("type").as_deref() == Some("range")
        || matches!(
            el.get_attribute("role").as_deref(),
            Some("slider" | "spinbutton")
        )
}

fn is_graphics_document(el: &Element) -> bool {
    el.get_attribute("role").as_deref() == Some("graphics-document")
}

fn is_textarea(el: &Element) -> bool {
    el.tag_name().eq_ignore_ascii_case("textarea")
}

fn is_text_entry_control(el: &Element) -> bool {
    if is_textarea(el) {
        return true;
    }
    el.tag_name().eq_ignore_ascii_case("input")
        && matches!(
            el.get_attribute("type").as_deref(),
            None | Some("text" | "search" | "password" | "email" | "url" | "tel")
        )
}

fn should_forward_key(el: &Element, key: &str, mods: &egui::Modifiers) -> Option<egui::Key> {
    match key {
        "Tab" if !mods.ctrl && !mods.alt && !mods.mac_cmd => Some(egui::Key::Tab),
        "Escape" => Some(egui::Key::Escape),
        "Enter" if !is_textarea(el) => Some(egui::Key::Enter),
        " " if !is_text_entry_control(el) => Some(egui::Key::Space),
        "ArrowUp" | "ArrowDown" | "ArrowLeft" | "ArrowRight" if is_graphics_document(el) => {
            translate_key(key)
        }
        _ => None,
    }
}

fn forward_shadow_key(
    core: &Rc<RefCell<Option<RunnerCore>>>,
    key: egui::Key,
    pressed: bool,
    repeat: bool,
    modifiers: egui::Modifiers,
) {
    if let Ok(mut guard) = core.try_borrow_mut() {
        if let Some(runner) = guard.as_mut() {
            runner.input.raw.modifiers = modifiers;
            runner.input.raw.events.push(egui::Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat,
                modifiers,
            });
            runner.request_repaint();
        }
    }
}

fn handle_shadow_keydown(core: &Rc<RefCell<Option<RunnerCore>>>, ev: &KeyboardEvent) {
    if ev.is_composing() {
        return;
    }
    let Some(target_el) = ev.target().and_then(|t| t.dyn_into::<Element>().ok()) else {
        return;
    };
    let Some(id) = parse_target_node_id(ev.as_ref()) else {
        return;
    };
    let key_str = ev.key();
    if is_numeric_step_control(&target_el) {
        let step_ev = match key_str.as_str() {
            "ArrowUp" | "ArrowRight" | "PageUp" => Some(ShadowDomEvent::Increment(id)),
            "ArrowDown" | "ArrowLeft" | "PageDown" => Some(ShadowDomEvent::Decrement(id)),
            _ => None,
        };
        if let Some(se) = step_ev {
            ev.prevent_default();
            let req = translate_shadow_event(se);
            super::push_event_and_repaint(core, egui::Event::AccessKitActionRequest(req));
            return;
        }
    }
    let modifiers = modifiers_from_kb(ev);
    if let Some(key) = should_forward_key(&target_el, &key_str, &modifiers) {
        ev.prevent_default();
        forward_shadow_key(core, key, true, ev.repeat(), modifiers);
    }
}

fn handle_shadow_keyup(core: &Rc<RefCell<Option<RunnerCore>>>, ev: &KeyboardEvent) {
    if ev.is_composing() {
        return;
    }
    let Some(target_el) = ev.target().and_then(|t| t.dyn_into::<Element>().ok()) else {
        return;
    };
    let modifiers = modifiers_from_kb(ev);
    if let Some(key) = should_forward_key(&target_el, &ev.key(), &modifiers) {
        forward_shadow_key(core, key, false, false, modifiers);
    }
}

fn bind_shadow_input_listener(
    target: &EventTarget,
    core: &Rc<RefCell<Option<RunnerCore>>>,
) -> Result<ListenerHandle, JsValue> {
    let core_input = Rc::clone(core);
    add_listener(target, "input", move |ev: web_sys::Event| {
        let Some(id) = parse_target_node_id(&ev) else {
            return;
        };
        let Some(event_target) = ev.target() else {
            return;
        };
        let shadow_ev = if let Ok(input) = event_target.clone().dyn_into::<HtmlInputElement>() {
            match input.type_().as_str() {
                "range" => input
                    .value()
                    .parse::<f64>()
                    .ok()
                    .map(|v| ShadowDomEvent::SetNumericValue(id, v)),
                "checkbox" | "radio" => None,
                _ => Some(ShadowDomEvent::SetTextValue(id, input.value())),
            }
        } else if let Ok(textarea) = event_target.dyn_into::<HtmlTextAreaElement>() {
            Some(ShadowDomEvent::SetTextValue(id, textarea.value()))
        } else {
            None
        };
        if let Some(se) = shadow_ev {
            let req = translate_shadow_event(se);
            super::push_event_and_repaint(&core_input, egui::Event::AccessKitActionRequest(req));
        }
    })
}

pub(super) fn bind_shadow_action_listeners(
    tree_root: &Element,
    core: &Rc<RefCell<Option<RunnerCore>>>,
    suppress_focus_echo: &Rc<Cell<bool>>,
) -> Result<Vec<ListenerHandle>, JsValue> {
    let target: EventTarget = tree_root.clone().into();
    let mut handles = Vec::with_capacity(5);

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

    let core_kd = Rc::clone(core);
    handles.push(add_listener(
        &target,
        "keydown",
        move |ev: KeyboardEvent| handle_shadow_keydown(&core_kd, &ev),
    )?);

    let core_ku = Rc::clone(core);
    handles.push(add_listener(&target, "keyup", move |ev: KeyboardEvent| {
        handle_shadow_keyup(&core_ku, &ev);
    })?);

    handles.push(bind_shadow_input_listener(&target, core)?);
    Ok(handles)
}

fn focus_stays_in_host(host: &Element, ev: &FocusEvent, ime_input: &HtmlInputElement) -> bool {
    let Some(rel_node) = ev
        .related_target()
        .and_then(|t| t.dyn_into::<web_sys::Node>().ok())
    else {
        return false;
    };
    if host.contains(Some(&rel_node)) || rel_node == *ime_input.as_ref() {
        return true;
    }
    host.shadow_root()
        .is_some_and(|sr| sr.contains(Some(&rel_node)))
}

pub(super) fn install_host_focus_listeners(
    window: &web_sys::Window,
    canvas: &web_sys::HtmlCanvasElement,
    core: &Rc<RefCell<Option<RunnerCore>>>,
    handles: &mut Vec<ListenerHandle>,
) -> Result<(), JsValue> {
    let host_el: Element = window
        .document()
        .and_then(|d| d.get_element_by_id("canvas_host"))
        .unwrap_or_else(|| canvas.clone().into());
    let host_target: EventTarget = host_el.clone().into();

    let core_focusin = Rc::clone(core);
    handles.push(add_listener(
        &host_target,
        "focusin",
        move |_: FocusEvent| {
            if let Ok(mut guard) = core_focusin.try_borrow_mut() {
                if let Some(runner) = guard.as_mut() {
                    runner.input.set_focus(true);
                    runner.a11y_dom.set_host_focused(true);
                    runner.request_repaint();
                }
            }
        },
    )?);

    let core_focusout = Rc::clone(core);
    handles.push(add_listener(
        &host_target,
        "focusout",
        move |ev: FocusEvent| {
            if let Ok(mut guard) = core_focusout.try_borrow_mut() {
                if let Some(runner) = guard.as_mut() {
                    if !focus_stays_in_host(&host_el, &ev, runner.text_agent.input_element()) {
                        runner.input.set_focus(false);
                        runner.a11y_dom.set_host_focused(false);
                        runner.request_repaint();
                    }
                }
            }
        },
    )?);
    Ok(())
}
