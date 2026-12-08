//! DOM event listener management and ResizeObserver hooks for the custom WASM runner.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use eframe::egui;
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::closure::Closure;
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    ClipboardEvent, EventTarget, FocusEvent, HtmlCanvasElement, KeyboardEvent, MouseEvent,
    ResizeObserver, TouchEvent, WheelEvent, Window,
};

use super::input::{
    is_printable_key, modifiers_from_kb, modifiers_from_mouse, pointer_button_from_dom,
    pos_from_client, translate_key, translate_wheel,
};
use super::RunnerCore;

/// Owns a DOM event listener closure and unsubscribes it cleanly on [`Self::unsubscribe`].
pub(crate) struct ListenerHandle {
    target: EventTarget,
    event_name: &'static str,
    closure: JsValue,
    _keep_alive: Box<dyn std::any::Any>,
}

impl ListenerHandle {
    pub(crate) fn unsubscribe(self) {
        let _ = self
            .target
            .remove_event_listener_with_callback(self.event_name, self.closure.unchecked_ref());
    }
}

/// Registers a typed DOM event listener and returns a [`ListenerHandle`] for cleanup.
pub(crate) fn add_listener<E, F>(
    target: &EventTarget,
    event_name: &'static str,
    mut f: F,
) -> Result<ListenerHandle, JsValue>
where
    E: wasm_bindgen::convert::FromWasmAbi + 'static,
    F: FnMut(E) + 'static,
{
    let cb = Closure::wrap(Box::new(move |ev: E| f(ev)) as Box<dyn FnMut(E)>);
    let js_fn: JsValue = cb.as_ref().clone();
    target.add_event_listener_with_callback(event_name, cb.as_ref().unchecked_ref())?;
    Ok(ListenerHandle {
        target: target.clone(),
        event_name,
        closure: js_fn,
        _keep_alive: Box::new(cb),
    })
}

/// Holds the active `ResizeObserver` and its JS closure for clean disconnection.
pub(crate) struct ResizeHandle {
    observer: ResizeObserver,
    _closure: Closure<dyn FnMut(js_sys::Array)>,
}

impl ResizeHandle {
    pub(crate) fn disconnect(self) {
        self.observer.disconnect();
    }
}

/// Installs `ResizeObserver` on `canvas` to sync backing-store dimensions and trigger repaints.
pub(crate) fn install_resize_observer(
    canvas: &HtmlCanvasElement,
    core: &Rc<RefCell<Option<RunnerCore>>>,
) -> Result<ResizeHandle, JsValue> {
    let core_rc = Rc::clone(core);
    let cb = Closure::wrap(Box::new(move |_entries: js_sys::Array| {
        if let Ok(mut guard) = core_rc.try_borrow_mut() {
            if let Some(runner) = guard.as_mut() {
                let _ = runner.painter.sync_canvas_size();
                runner.request_repaint();
            }
        }
    }) as Box<dyn FnMut(js_sys::Array)>);
    let observer = ResizeObserver::new(cb.as_ref().unchecked_ref())?;
    observer.observe(canvas);
    Ok(ResizeHandle {
        observer,
        _closure: cb,
    })
}

/// Installs pointer, mouse, touch, wheel, keyboard, clipboard, and focus listeners.
pub(crate) fn install_dom_listeners(
    window: &Window,
    canvas: &HtmlCanvasElement,
    core: &Rc<RefCell<Option<RunnerCore>>>,
) -> Result<Vec<ListenerHandle>, JsValue> {
    let mut handles = Vec::with_capacity(20);
    install_pointer_and_wheel_listeners(canvas, core, &mut handles)?;
    install_touch_listeners(canvas, core, &mut handles)?;
    install_keyboard_and_clipboard_listeners(window, canvas, core, &mut handles)?;
    install_window_lifecycle_listeners(window, canvas, core, &mut handles)?;
    Ok(handles)
}

fn push_pointer_moved(
    core: &Rc<RefCell<Option<RunnerCore>>>,
    canvas: &HtmlCanvasElement,
    ev: &MouseEvent,
) {
    if let Ok(mut guard) = core.try_borrow_mut() {
        if let Some(runner) = guard.as_mut() {
            let pos = pos_from_client(
                canvas,
                f64::from(ev.client_x()),
                f64::from(ev.client_y()),
                runner.egui_ctx.zoom_factor(),
            );
            runner.input.raw.modifiers = modifiers_from_mouse(ev);
            runner.input.raw.events.push(egui::Event::PointerMoved(pos));
            runner.request_repaint();
        }
    }
}

fn install_pointer_and_wheel_listeners(
    canvas: &HtmlCanvasElement,
    core: &Rc<RefCell<Option<RunnerCore>>>,
    handles: &mut Vec<ListenerHandle>,
) -> Result<(), JsValue> {
    let target: EventTarget = canvas.clone().into();
    let canvas_down = canvas.clone();
    let core_down = Rc::clone(core);
    handles.push(add_listener(
        &target,
        "mousedown",
        move |ev: MouseEvent| {
            if let Some(btn) = pointer_button_from_dom(ev.button()) {
                let _ = canvas_down.focus();
                push_pointer_button(&core_down, &canvas_down, &ev, btn, true);
            }
        },
    )?);

    let canvas_up = canvas.clone();
    let core_up = Rc::clone(core);
    handles.push(add_listener(&target, "mouseup", move |ev: MouseEvent| {
        if let Some(btn) = pointer_button_from_dom(ev.button()) {
            push_pointer_button(&core_up, &canvas_up, &ev, btn, false);
        }
    })?);

    let canvas_move = canvas.clone();
    let core_move = Rc::clone(core);
    handles.push(add_listener(
        &target,
        "mousemove",
        move |ev: MouseEvent| push_pointer_moved(&core_move, &canvas_move, &ev),
    )?);

    let core_leave = Rc::clone(core);
    handles.push(add_listener(
        &target,
        "mouseleave",
        move |_: MouseEvent| {
            super::push_event_and_repaint(&core_leave, egui::Event::PointerGone);
        },
    )?);

    let core_wheel = Rc::clone(core);
    handles.push(add_listener(&target, "wheel", move |ev: WheelEvent| {
        ev.prevent_default();
        super::push_event_and_repaint(&core_wheel, translate_wheel(&ev));
    })?);

    handles.push(add_listener(
        &target,
        "contextmenu",
        move |ev: MouseEvent| ev.prevent_default(),
    )?);
    Ok(())
}

fn push_pointer_button(
    core: &Rc<RefCell<Option<RunnerCore>>>,
    canvas: &HtmlCanvasElement,
    ev: &MouseEvent,
    button: egui::PointerButton,
    pressed: bool,
) {
    if let Ok(mut guard) = core.try_borrow_mut() {
        if let Some(runner) = guard.as_mut() {
            let pos = pos_from_client(
                canvas,
                f64::from(ev.client_x()),
                f64::from(ev.client_y()),
                runner.egui_ctx.zoom_factor(),
            );
            let modifiers = modifiers_from_mouse(ev);
            runner.input.raw.modifiers = modifiers;
            runner.input.raw.events.push(egui::Event::PointerButton {
                pos,
                button,
                pressed,
                modifiers,
            });
            runner.request_repaint();
        }
    }
}

fn install_touch_listeners(
    canvas: &HtmlCanvasElement,
    core: &Rc<RefCell<Option<RunnerCore>>>,
    handles: &mut Vec<ListenerHandle>,
) -> Result<(), JsValue> {
    let target: EventTarget = canvas.clone().into();
    for (name, phase) in [
        ("touchstart", egui::TouchPhase::Start),
        ("touchmove", egui::TouchPhase::Move),
        ("touchend", egui::TouchPhase::End),
        ("touchcancel", egui::TouchPhase::Cancel),
    ] {
        let canvas_c = canvas.clone();
        let core_c = Rc::clone(core);
        handles.push(add_listener(&target, name, move |ev: TouchEvent| {
            handle_touch_event(&core_c, &canvas_c, &ev, phase);
        })?);
    }
    Ok(())
}

fn handle_touch_event(
    core: &Rc<RefCell<Option<RunnerCore>>>,
    canvas: &HtmlCanvasElement,
    ev: &TouchEvent,
    phase: egui::TouchPhase,
) {
    ev.prevent_default();
    let Ok(mut guard) = core.try_borrow_mut() else {
        return;
    };
    let Some(runner) = guard.as_mut() else {
        return;
    };
    let zoom = runner.egui_ctx.zoom_factor();
    let touches = ev.changed_touches();
    for i in 0..touches.length() {
        let Some(touch) = touches.item(i) else {
            continue;
        };
        let pos = pos_from_client(
            canvas,
            f64::from(touch.client_x()),
            f64::from(touch.client_y()),
            zoom,
        );
        runner.input.raw.events.push(egui::Event::Touch {
            device_id: egui::TouchDeviceId(0),
            id: egui::TouchId::from(touch.identifier()),
            phase,
            pos,
            force: Some(touch.force()),
        });
        sync_primary_touch_pointer(runner, touch.identifier(), phase, pos);
    }
    runner.request_repaint();
}

fn sync_primary_touch_pointer(
    runner: &mut RunnerCore,
    touch_id: i32,
    phase: egui::TouchPhase,
    pos: egui::Pos2,
) {
    let modifiers = runner.input.raw.modifiers;
    match phase {
        egui::TouchPhase::Start if runner.input.primary_touch_id.is_none() => {
            runner.input.primary_touch_id = Some(touch_id);
            runner.input.last_touch_pos = Some(pos);
            runner.input.raw.events.push(egui::Event::PointerMoved(pos));
            runner.input.raw.events.push(egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers,
            });
        }
        egui::TouchPhase::Move if runner.input.primary_touch_id == Some(touch_id) => {
            runner.input.last_touch_pos = Some(pos);
            runner.input.raw.events.push(egui::Event::PointerMoved(pos));
        }
        egui::TouchPhase::End | egui::TouchPhase::Cancel
            if runner.input.primary_touch_id == Some(touch_id) =>
        {
            runner.input.primary_touch_id = None;
            runner.input.last_touch_pos = None;
            runner.input.raw.events.push(egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers,
            });
            runner.input.raw.events.push(egui::Event::PointerGone);
        }
        _ => {}
    }
}

fn install_keyboard_and_clipboard_listeners(
    window: &Window,
    canvas: &HtmlCanvasElement,
    core: &Rc<RefCell<Option<RunnerCore>>>,
    handles: &mut Vec<ListenerHandle>,
) -> Result<(), JsValue> {
    let target: EventTarget = canvas.clone().into();
    let core_kd = Rc::clone(core);
    handles.push(add_listener(
        &target,
        "keydown",
        move |ev: KeyboardEvent| {
            handle_key_event(&core_kd, &ev, true, false);
        },
    )?);
    let core_ku = Rc::clone(core);
    handles.push(add_listener(&target, "keyup", move |ev: KeyboardEvent| {
        handle_key_event(&core_ku, &ev, false, false);
    })?);

    let win_target: EventTarget = window.clone().into();
    let core_paste = Rc::clone(core);
    handles.push(add_listener(
        &win_target,
        "paste",
        move |ev: ClipboardEvent| {
            if let Some(text) = ev
                .clipboard_data()
                .and_then(|d| d.get_data("text/plain").ok())
            {
                ev.prevent_default();
                super::push_event_and_repaint(&core_paste, egui::Event::Paste(text));
            }
        },
    )?);
    let core_copy = Rc::clone(core);
    handles.push(add_listener(
        &win_target,
        "copy",
        move |_: ClipboardEvent| {
            super::push_event_and_repaint(&core_copy, egui::Event::Copy);
        },
    )?);
    let core_cut = Rc::clone(core);
    handles.push(add_listener(
        &win_target,
        "cut",
        move |_: ClipboardEvent| {
            super::push_event_and_repaint(&core_cut, egui::Event::Cut);
        },
    )?);
    Ok(())
}

/// Translates a `KeyboardEvent` into `egui::Event::Key` (and `Event::Text` when printable
/// and not already handled by [`super::text_agent::TextAgent`]'s `input` listener).
pub(crate) fn handle_key_event(
    core: &Rc<RefCell<Option<RunnerCore>>>,
    ev: &KeyboardEvent,
    pressed: bool,
    from_text_agent: bool,
) {
    if ev.is_composing() {
        return;
    }
    let modifiers = modifiers_from_kb(ev);
    let key_str = ev.key();
    let Ok(mut guard) = core.try_borrow_mut() else {
        return;
    };
    let Some(runner) = guard.as_mut() else {
        return;
    };
    runner.input.raw.modifiers = modifiers;
    if let Some(key) = translate_key(&key_str) {
        let prevent_space = !from_text_agent && key == egui::Key::Space;
        if matches!(key, egui::Key::Tab | egui::Key::Backspace)
            || prevent_space
            || (modifiers.command && matches!(key, egui::Key::K | egui::Key::S | egui::Key::O))
        {
            ev.prevent_default();
        }
        runner.input.raw.events.push(egui::Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: ev.repeat(),
            modifiers,
        });
    }
    if !from_text_agent && pressed && is_printable_key(&key_str, &modifiers) {
        runner.input.raw.events.push(egui::Event::Text(key_str));
    }
    runner.request_repaint();
}

fn install_window_lifecycle_listeners(
    window: &Window,
    canvas: &HtmlCanvasElement,
    core: &Rc<RefCell<Option<RunnerCore>>>,
    handles: &mut Vec<ListenerHandle>,
) -> Result<(), JsValue> {
    let win_target: EventTarget = window.clone().into();
    let canvas_target: EventTarget = canvas.clone().into();

    let core_resize = Rc::clone(core);
    handles.push(add_listener(
        &win_target,
        "resize",
        move |_: web_sys::Event| {
            if let Ok(mut guard) = core_resize.try_borrow_mut() {
                if let Some(runner) = guard.as_mut() {
                    let _ = runner.painter.sync_canvas_size();
                    runner.request_repaint();
                }
            }
        },
    )?);

    let core_blur = Rc::clone(core);
    handles.push(add_listener(&win_target, "blur", move |_: FocusEvent| {
        if let Ok(mut guard) = core_blur.try_borrow_mut() {
            if let Some(runner) = guard.as_mut() {
                runner.input.set_focus(false);
                runner.a11y_dom.set_host_focused(false);
                runner.save_now();
                runner.request_repaint();
            }
        }
    })?);

    let core_focus = Rc::clone(core);
    handles.push(add_listener(
        &canvas_target,
        "focus",
        move |_: FocusEvent| {
            if let Ok(mut guard) = core_focus.try_borrow_mut() {
                if let Some(runner) = guard.as_mut() {
                    runner.input.set_focus(true);
                    runner.a11y_dom.set_host_focused(true);
                    runner.request_repaint();
                }
            }
        },
    )?);

    let core_hide = Rc::clone(core);
    handles.push(add_listener(
        &win_target,
        "pagehide",
        move |_: web_sys::Event| {
            if let Ok(mut guard) = core_hide.try_borrow_mut() {
                if let Some(runner) = guard.as_mut() {
                    runner.save_now();
                }
            }
        },
    )?);

    Ok(())
}
