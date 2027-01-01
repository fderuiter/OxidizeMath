//! Hidden `<input>` IME and mobile virtual keyboard agent for the custom WASM runner.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use eframe::egui;
use std::cell::Cell;
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{CompositionEvent, HtmlInputElement, InputEvent, Node};

use super::events::{add_listener, ListenerHandle};
use super::RunnerCore;
use std::cell::RefCell;
use std::rc::Rc;

/// Manages an off-screen `<input type="text">` element for IME composition and virtual keyboards.
pub(crate) struct TextAgent {
    input: HtmlInputElement,
    prev_ime: Cell<Option<egui::output::IMEOutput>>,
    prev_zoom: Cell<f64>,
    listeners: Vec<ListenerHandle>,
}

impl TextAgent {
    /// Creates and attaches the hidden IME `<input>` element under `root_node`.
    pub(crate) fn attach(
        core: &Rc<RefCell<Option<RunnerCore>>>,
        root_node: Node,
    ) -> Result<Self, JsValue> {
        let doc = web_sys::window()
            .and_then(|w| w.document())
            .ok_or_else(|| JsValue::from_str("Missing document for TextAgent"))?;
        let input = doc
            .create_element("input")?
            .dyn_into::<HtmlInputElement>()?;
        input.set_type("text");
        input.set_attribute("autocapitalize", "off")?;
        input.set_attribute("aria-hidden", "true")?;
        input.set_tab_index(-1);
        style_hidden_input(&input)?;
        let listeners = bind_ime_listeners(&input, core)?;
        mount_input(&doc, &root_node, &input)?;
        Ok(Self {
            input,
            prev_ime: Cell::new(None),
            prev_zoom: Cell::new(1.0),
            listeners,
        })
    }

    /// Returns a reference to the hidden IME `<input>` element.
    pub(crate) fn input_element(&self) -> &HtmlInputElement {
        &self.input
    }

    /// Returns `true` when the hidden IME `<input>` currently holds DOM focus.
    pub(crate) fn has_focus(&self) -> bool {
        web_sys::window()
            .and_then(|w| w.document())
            .and_then(|d| d.active_element())
            .is_some_and(|active| active == *self.input.as_ref())
    }

    /// Synchronizes IME focus and caret positioning with `platform_output.ime`.
    pub(crate) fn update_ime(
        &self,
        ime: Option<egui::output::IMEOutput>,
        canvas: &web_sys::HtmlCanvasElement,
        zoom_factor: f32,
    ) {
        if is_shadow_text_control_focused(canvas) {
            self.prev_ime.set(None);
            return;
        }
        let zoom = sanitize_zoom_factor(zoom_factor);
        if self.prev_ime.get() == ime
            && (ime.is_none() || self.prev_zoom.get().to_bits() == zoom.to_bits())
        {
            return;
        }
        self.prev_ime.set(ime);
        self.prev_zoom.set(zoom);
        if let Some(ime_out) = ime {
            let rect = canvas.get_bounding_client_rect();
            let x = rect.left() + f64::from(ime_out.cursor_rect.min.x) * zoom;
            let y = rect.top() + f64::from(ime_out.cursor_rect.max.y) * zoom;
            let style = self.input.style();
            let _ = style.set_property("left", &format!("{x}px"));
            let _ = style.set_property("top", &format!("{y}px"));
            let _ = self.input.focus();
        } else if self.has_focus() {
            let _ = self.input.blur();
            let _ = canvas.focus();
        }
    }

    /// Unsubscribes all listeners and removes the hidden `<input>` from the DOM (idempotent).
    pub(crate) fn destroy(&mut self) {
        self.listeners.clear();
        self.prev_ime.set(None);
        self.input.remove();
    }
}

impl Drop for TextAgent {
    fn drop(&mut self) {
        self.destroy();
    }
}

fn sanitize_zoom_factor(zoom_factor: f32) -> f64 {
    if zoom_factor.is_finite() && zoom_factor > 0.0 {
        f64::from(zoom_factor)
    } else {
        1.0
    }
}

fn is_shadow_text_control_focused(canvas: &web_sys::HtmlCanvasElement) -> bool {
    let shadow_root = canvas
        .parent_element()
        .and_then(|parent| parent.shadow_root())
        .or_else(|| {
            web_sys::window()
                .and_then(|w| w.document())
                .and_then(|d| d.get_element_by_id(crate::web_shell_contract::DOM_ID_CANVAS_HOST))
                .and_then(|host| host.shadow_root())
        });
    let Some(active) = shadow_root.and_then(|sr| sr.active_element()) else {
        return false;
    };
    let tag = active.tag_name();
    tag.eq_ignore_ascii_case("input") || tag.eq_ignore_ascii_case("textarea")
}

fn style_hidden_input(input: &HtmlInputElement) -> Result<(), JsValue> {
    let style = input.style();
    style.set_property("background-color", "transparent")?;
    style.set_property("border", "none")?;
    style.set_property("outline", "none")?;
    style.set_property("width", "1px")?;
    style.set_property("height", "1px")?;
    style.set_property("caret-color", "transparent")?;
    style.set_property("position", "fixed")?;
    style.set_property("top", "0")?;
    style.set_property("left", "0")?;
    style.set_property("opacity", "0")?;
    style.set_property("pointer-events", "none")?;
    Ok(())
}

fn mount_input(
    doc: &web_sys::Document,
    root: &Node,
    input: &HtmlInputElement,
) -> Result<(), JsValue> {
    if root.has_type::<web_sys::Document>() {
        if let Some(body) = doc.body() {
            body.append_child(input)?;
            return Ok(());
        }
    }
    root.append_child(input)?;
    Ok(())
}

fn bind_ime_key_listeners(
    target: &web_sys::EventTarget,
    core: &Rc<RefCell<Option<RunnerCore>>>,
    handles: &mut Vec<ListenerHandle>,
) -> Result<(), JsValue> {
    let core_kd = Rc::clone(core);
    handles.push(add_listener(
        target,
        "keydown",
        move |ev: web_sys::KeyboardEvent| {
            super::events::handle_key_event(&core_kd, &ev, true, true);
        },
    )?);

    let core_ku = Rc::clone(core);
    handles.push(add_listener(
        target,
        "keyup",
        move |ev: web_sys::KeyboardEvent| {
            super::events::handle_key_event(&core_ku, &ev, false, true);
        },
    )?);
    Ok(())
}

fn bind_ime_listeners(
    input: &HtmlInputElement,
    core: &Rc<RefCell<Option<RunnerCore>>>,
) -> Result<Vec<ListenerHandle>, JsValue> {
    let target: web_sys::EventTarget = input.clone().into();
    let mut handles = Vec::with_capacity(6);

    let input_for_ev = input.clone();
    let core_in = Rc::clone(core);
    handles.push(add_listener(&target, "input", move |ev: InputEvent| {
        if ev.is_composing() {
            return;
        }
        if ev.input_type() == "insertFromPaste" {
            input_for_ev.set_value("");
            return;
        }
        let text = input_for_ev.value();
        if !text.is_empty() {
            input_for_ev.set_value("");
            super::push_event_and_repaint(&core_in, egui::Event::Text(text));
        }
    })?);

    let input_cs = input.clone();
    handles.push(add_listener(
        &target,
        "compositionstart",
        move |_: CompositionEvent| {
            input_cs.set_value("");
        },
    )?);

    let core_cu = Rc::clone(core);
    handles.push(add_listener(
        &target,
        "compositionupdate",
        move |ev: CompositionEvent| {
            if let Some(text) = ev.data() {
                super::push_event_and_repaint(
                    &core_cu,
                    egui::Event::Ime(egui::ImeEvent::Preedit {
                        text,
                        active_range_chars: None,
                    }),
                );
            }
        },
    )?);

    let input_ce = input.clone();
    let core_ce = Rc::clone(core);
    handles.push(add_listener(
        &target,
        "compositionend",
        move |ev: CompositionEvent| {
            input_ce.set_value("");
            if let Some(text) = ev.data() {
                super::push_event_and_repaint(
                    &core_ce,
                    egui::Event::Ime(egui::ImeEvent::Commit(text)),
                );
            }
        },
    )?);

    bind_ime_key_listeners(&target, core, &mut handles)?;
    Ok(handles)
}
