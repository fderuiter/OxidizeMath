//! Delegated Shadow DOM assistive event listeners and unified `#canvas_host` keyboard routing.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use crate::accessibility::tree_adapter::{translate_shadow_event, ShadowDomEvent};
use eframe::egui;
use eframe::egui::accesskit::NodeId;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    CompositionEvent, Element, EventTarget, FocusEvent, HtmlInputElement, HtmlTextAreaElement,
    InputEvent, KeyboardEvent,
};

use super::events::{add_listener, ListenerHandle};
use super::input::{is_printable_key, modifiers_from_kb, translate_key};
use super::RunnerCore;

pub(super) const DATA_AK_ID: &str = "data-accesskit-id";

fn parse_element_node_id(el: &Element) -> Option<NodeId> {
    let raw = el.get_attribute(DATA_AK_ID)?;
    raw.parse::<u64>().ok().map(NodeId)
}

fn parse_target_node_id(event: &web_sys::Event) -> Option<NodeId> {
    let target = event.target()?.dyn_into::<Element>().ok()?;
    parse_element_node_id(&target)
}

fn resolve_origin_element(event: &web_sys::Event) -> Option<Element> {
    let path = event.composed_path();
    if path.length() > 0 {
        if let Ok(el) = path.get(0).dyn_into::<Element>() {
            return Some(el);
        }
    }
    event.target()?.dyn_into::<Element>().ok()
}

fn is_numeric_step_control(el: &Element) -> bool {
    el.get_attribute("type").as_deref() == Some("range")
        || matches!(
            el.get_attribute("role").as_deref(),
            Some("slider" | "spinbutton")
        )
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

fn is_plain_tab(key: egui::Key, mods: &egui::Modifiers) -> bool {
    key == egui::Key::Tab && !mods.ctrl && !mods.alt && !mods.mac_cmd
}

fn is_text_entry_forwarded_key(el: &Element, key: egui::Key, mods: &egui::Modifiers) -> bool {
    match key {
        egui::Key::Escape | egui::Key::F6 => true,
        egui::Key::Tab => is_plain_tab(key, mods),
        egui::Key::Enter => !is_textarea(el),
        egui::Key::K
        | egui::Key::G
        | egui::Key::Slash
        | egui::Key::D
        | egui::Key::S
        | egui::Key::O
        | egui::Key::Z => mods.command && !mods.alt,
        _ => false,
    }
}

fn should_prevent_default(el: &Element, key: egui::Key, mods: &egui::Modifiers) -> bool {
    if is_plain_tab(key, mods) || key == egui::Key::F6 {
        return true;
    }
    if mods.command && !mods.alt {
        let reserved = matches!(
            key,
            egui::Key::K | egui::Key::S | egui::Key::O | egui::Key::Slash
        ) || (mods.shift && matches!(key, egui::Key::G | egui::Key::D));
        if reserved {
            return true;
        }
    }
    if key == egui::Key::Enter && !is_textarea(el) {
        return true;
    }
    !is_text_entry_control(el)
        && matches!(
            key,
            egui::Key::Space
                | egui::Key::Backspace
                | egui::Key::ArrowUp
                | egui::Key::ArrowDown
                | egui::Key::ArrowLeft
                | egui::Key::ArrowRight
                | egui::Key::Home
                | egui::Key::End
                | egui::Key::PageUp
                | egui::Key::PageDown
        )
}

fn numeric_step_event(el: &Element, key: &str, mods: &egui::Modifiers) -> Option<ShadowDomEvent> {
    if mods.ctrl || mods.alt || mods.mac_cmd || !is_numeric_step_control(el) {
        return None;
    }
    let id = parse_element_node_id(el)?;
    match key {
        "ArrowUp" | "ArrowRight" | "PageUp" => Some(ShadowDomEvent::Increment(id)),
        "ArrowDown" | "ArrowLeft" | "PageDown" => Some(ShadowDomEvent::Decrement(id)),
        _ => None,
    }
}

fn handle_host_key_event(
    core: &Rc<RefCell<Option<RunnerCore>>>,
    ev: &KeyboardEvent,
    pressed: bool,
) {
    if ev.is_composing() {
        return;
    }
    let Some(origin_el) = resolve_origin_element(ev.as_ref()) else {
        return;
    };
    let modifiers = modifiers_from_kb(ev);
    let key_str = ev.key();
    let Ok(mut guard) = core.try_borrow_mut() else {
        return;
    };
    let Some(runner) = guard.as_mut() else {
        return;
    };
    if origin_el == *runner.text_agent.input_element().as_ref() {
        return;
    }
    if let Some(step_ev) = numeric_step_event(&origin_el, &key_str, &modifiers) {
        if pressed {
            ev.prevent_default();
            let req = translate_shadow_event(step_ev);
            runner
                .input
                .raw
                .events
                .push(egui::Event::AccessKitActionRequest(req));
            runner.request_repaint();
        }
        return;
    }
    let translated = translate_key(&key_str);
    if is_text_entry_control(&origin_el)
        && !translated.is_some_and(|k| is_text_entry_forwarded_key(&origin_el, k, &modifiers))
    {
        return;
    }
    forward_host_key(
        runner, &origin_el, ev, &key_str, translated, pressed, modifiers,
    );
}

fn forward_host_key(
    runner: &mut RunnerCore,
    origin_el: &Element,
    ev: &KeyboardEvent,
    key_str: &str,
    translated: Option<egui::Key>,
    pressed: bool,
    modifiers: egui::Modifiers,
) {
    runner.input.raw.modifiers = modifiers;
    if let Some(key) = translated {
        if should_prevent_default(origin_el, key, &modifiers) {
            ev.prevent_default();
        }
        if pressed && is_plain_tab(key, &modifiers) {
            runner.a11y_dom.set_shadow_focus_engaged(true);
            runner.a11y_dom.set_host_focused(true);
        }
        runner.input.raw.events.push(egui::Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: ev.repeat(),
            modifiers,
        });
    }
    let canvas_el: &Element = runner.canvas.as_ref();
    if origin_el == canvas_el && pressed && is_printable_key(key_str, &modifiers) {
        runner
            .input
            .raw
            .events
            .push(egui::Event::Text(key_str.to_owned()));
    }
    runner.request_repaint();
}

fn is_shadow_text_event(event: &web_sys::Event) -> bool {
    event
        .target()
        .and_then(|t| t.dyn_into::<Element>().ok())
        .is_some_and(|el| parse_element_node_id(&el).is_some() && is_text_entry_control(&el))
}

fn bind_shadow_composition_listeners(
    target: &EventTarget,
    core: &Rc<RefCell<Option<RunnerCore>>>,
    is_composing: &Rc<Cell<bool>>,
    handles: &mut Vec<ListenerHandle>,
) -> Result<(), JsValue> {
    let core_cs = Rc::clone(core);
    let composing_cs = Rc::clone(is_composing);
    handles.push(add_listener(
        target,
        "compositionstart",
        move |ev: CompositionEvent| {
            if !is_shadow_text_event(ev.as_ref()) {
                return;
            }
            composing_cs.set(true);
            super::push_event_and_repaint(&core_cs, egui::Event::Ime(egui::ImeEvent::Enabled));
        },
    )?);

    let core_cu = Rc::clone(core);
    let composing_cu = Rc::clone(is_composing);
    handles.push(add_listener(
        target,
        "compositionupdate",
        move |ev: CompositionEvent| {
            if !is_shadow_text_event(ev.as_ref()) {
                return;
            }
            composing_cu.set(true);
            if let Some(text) = ev.data() {
                super::push_event_and_repaint(
                    &core_cu,
                    egui::Event::Ime(egui::ImeEvent::Preedit(text)),
                );
            }
        },
    )?);

    let core_ce = Rc::clone(core);
    let composing_ce = Rc::clone(is_composing);
    handles.push(add_listener(
        target,
        "compositionend",
        move |ev: CompositionEvent| {
            if !is_shadow_text_event(ev.as_ref()) {
                return;
            }
            composing_ce.set(false);
            if let Some(text) = ev.data() {
                super::push_event_and_repaint(
                    &core_ce,
                    egui::Event::Ime(egui::ImeEvent::Commit(text)),
                );
            }
        },
    )?);
    Ok(())
}

fn bind_shadow_input_listener(
    target: &EventTarget,
    core: &Rc<RefCell<Option<RunnerCore>>>,
    is_composing: &Rc<Cell<bool>>,
) -> Result<ListenerHandle, JsValue> {
    let core_input = Rc::clone(core);
    let composing = Rc::clone(is_composing);
    add_listener(target, "input", move |ev: web_sys::Event| {
        let ev_is_composing = ev
            .dyn_ref::<InputEvent>()
            .is_some_and(InputEvent::is_composing);
        if composing.get() || ev_is_composing {
            return;
        }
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
    is_composing: &Rc<Cell<bool>>,
) -> Result<Vec<ListenerHandle>, JsValue> {
    let target: EventTarget = tree_root.clone().into();
    let mut handles = Vec::with_capacity(6);

    let core_focus = Rc::clone(core);
    let suppress = Rc::clone(suppress_focus_echo);
    handles.push(add_listener(&target, "focusin", move |ev: FocusEvent| {
        if suppress.get() {
            return;
        }
        if let Some(id) = parse_target_node_id(ev.as_ref()) {
            if let Ok(guard) = core_focus.try_borrow() {
                if let Some(runner) = guard.as_ref() {
                    runner.a11y_dom.set_shadow_focus_engaged(true);
                }
            }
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

    handles.push(bind_shadow_input_listener(&target, core, is_composing)?);
    bind_shadow_composition_listeners(&target, core, is_composing, &mut handles)?;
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
        .and_then(|d| d.get_element_by_id(crate::web_shell_contract::DOM_ID_CANVAS_HOST))
        .unwrap_or_else(|| canvas.clone().into());
    let host_target: EventTarget = host_el.clone().into();

    let core_kd = Rc::clone(core);
    handles.push(add_listener(
        &host_target,
        "keydown",
        move |ev: KeyboardEvent| handle_host_key_event(&core_kd, &ev, true),
    )?);

    let core_ku = Rc::clone(core);
    handles.push(add_listener(
        &host_target,
        "keyup",
        move |ev: KeyboardEvent| handle_host_key_event(&core_ku, &ev, false),
    )?);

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
