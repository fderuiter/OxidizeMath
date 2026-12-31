//! Headless browser `#[wasm_bindgen_test]` regression suite for off-canvas pointer release,
//! focus-loss button release, `MouseEvent.buttons` reconciliation, and clipboard resilience.

#![cfg_attr(any(), verified(opt_out = "tests"))]
use super::tests::{construct_event, drain_events, set_prop, sleep_ms, start_test_runner};
use super::{copy_text_to_clipboard, WebRunner};
use eframe::egui;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use wasm_bindgen::closure::Closure;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_test::wasm_bindgen_test;
use web_sys::{Event, HtmlCanvasElement};

fn cleanup_test_runner(runner: WebRunner, canvas: HtmlCanvasElement) {
    runner.destroy();
    if let Some(parent) = canvas.parent_element() {
        if parent.id() == crate::web_shell_contract::DOM_ID_CANVAS_HOST {
            parent.remove();
            return;
        }
    }
    canvas.remove();
}

fn make_mouse_event(kind: &str, button: i16, buttons: u16, client_x: f64, client_y: f64) -> Event {
    let init = web_sys::EventInit::new();
    init.set_bubbles(true);
    init.set_cancelable(true);
    set_prop(init.unchecked_ref(), "button", &JsValue::from(button));
    set_prop(init.unchecked_ref(), "buttons", &JsValue::from(buttons));
    set_prop(init.unchecked_ref(), "clientX", &JsValue::from(client_x));
    set_prop(init.unchecked_ref(), "clientY", &JsValue::from(client_y));
    construct_event("MouseEvent", kind, init.unchecked_ref())
}

fn make_focus_event(kind: &str) -> Event {
    let init = web_sys::EventInit::new();
    construct_event("FocusEvent", kind, init.unchecked_ref())
}

struct ClipboardStubGuard {
    orig_descriptor: JsValue,
    _write_cb: Option<Closure<dyn FnMut(JsValue) -> js_sys::Promise>>,
}

impl ClipboardStubGuard {
    fn install(
        value: &JsValue,
        write_cb: Option<Closure<dyn FnMut(JsValue) -> js_sys::Promise>>,
    ) -> Self {
        let win = web_sys::window().expect("window");
        let nav = win.navigator();
        let orig_descriptor =
            js_sys::Object::get_own_property_descriptor(nav.as_ref(), &"clipboard".into());
        let desc: js_sys::Object = js_sys::JSON::parse(r#"{"configurable":true,"writable":true}"#)
            .expect("descriptor JSON")
            .unchecked_into();
        set_prop(&desc, "value", value);
        let defined = js_sys::Reflect::define_property(nav.as_ref(), &"clipboard".into(), &desc)
            .expect("define_property clipboard");
        assert!(defined, "define_property clipboard must succeed");
        Self {
            orig_descriptor,
            _write_cb: write_cb,
        }
    }
}

impl Drop for ClipboardStubGuard {
    fn drop(&mut self) {
        if let Some(win) = web_sys::window() {
            let nav = win.navigator();
            if self.orig_descriptor.is_undefined() {
                let _ = js_sys::Reflect::delete_property(nav.as_ref(), &"clipboard".into());
            } else {
                let _ = js_sys::Reflect::define_property(
                    nav.as_ref(),
                    &"clipboard".into(),
                    self.orig_descriptor.unchecked_ref(),
                );
            }
        }
    }
}

#[wasm_bindgen_test]
async fn wasm_pointer_off_canvas_window_mouseup_releases_button() {
    let (runner, canvas, _input) = start_test_runner().await;
    let win = web_sys::window().expect("window");
    drain_events(&runner);

    let _ = canvas
        .dispatch_event(&make_mouse_event("mousedown", 0, 1, 20.0, 30.0))
        .expect("canvas mousedown");
    let _ = win
        .dispatch_event(&make_mouse_event("mousemove", 0, 1, 250.0, 180.0))
        .expect("window mousemove");
    let _ = win
        .dispatch_event(&make_mouse_event("mouseup", 0, 0, 250.0, 180.0))
        .expect("window mouseup");

    let events = drain_events(&runner);
    assert!(events.iter().any(|e| matches!(
        e,
        egui::Event::PointerButton {
            button: egui::PointerButton::Primary,
            pressed: true,
            ..
        }
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        egui::Event::PointerButton {
            button: egui::PointerButton::Primary,
            pressed: false,
            ..
        }
    )));
    assert!(!runner
        .core
        .borrow()
        .as_ref()
        .expect("core")
        .input
        .any_mouse_button_down());

    cleanup_test_runner(runner, canvas);
}

#[wasm_bindgen_test]
async fn wasm_pointer_window_blur_releases_pressed_buttons() {
    let (runner, canvas, _input) = start_test_runner().await;
    let win = web_sys::window().expect("window");
    drain_events(&runner);

    let _ = canvas
        .dispatch_event(&make_mouse_event("mousedown", 0, 1, 40.0, 50.0))
        .expect("canvas mousedown");
    drain_events(&runner);

    let _ = win
        .dispatch_event(&make_focus_event("blur"))
        .expect("window blur");
    let events = drain_events(&runner);
    assert!(events.iter().any(|e| matches!(
        e,
        egui::Event::PointerButton {
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers,
            ..
        } if *modifiers == egui::Modifiers::NONE
    )));
    assert!(events.contains(&egui::Event::WindowFocused(false)));
    assert!(!runner
        .core
        .borrow()
        .as_ref()
        .expect("core")
        .input
        .any_mouse_button_down());

    cleanup_test_runner(runner, canvas);
}

#[wasm_bindgen_test]
async fn wasm_pointer_mousemove_reconciles_buttons_and_ignores_unpressed_mouseup() {
    let (runner, canvas, _input) = start_test_runner().await;
    let win = web_sys::window().expect("window");
    drain_events(&runner);

    // Unpressed window mouseup must be ignored.
    let _ = win
        .dispatch_event(&make_mouse_event("mouseup", 0, 0, 10.0, 10.0))
        .expect("unpressed window mouseup");
    assert!(
        !drain_events(&runner)
            .iter()
            .any(|e| matches!(e, egui::Event::PointerButton { .. })),
        "unpressed window mouseup must not emit PointerButton"
    );

    // Press Primary on canvas, then move with buttons == 0 to simulate off-window release.
    let _ = canvas
        .dispatch_event(&make_mouse_event("mousedown", 0, 1, 30.0, 30.0))
        .expect("canvas mousedown");
    drain_events(&runner);

    let _ = canvas
        .dispatch_event(&make_mouse_event("mousemove", 0, 0, 60.0, 70.0))
        .expect("canvas mousemove with buttons=0");
    let events = drain_events(&runner);
    assert!(events.iter().any(|e| matches!(
        e,
        egui::Event::PointerButton {
            button: egui::PointerButton::Primary,
            pressed: false,
            ..
        }
    )));
    assert!(!runner
        .core
        .borrow()
        .as_ref()
        .expect("core")
        .input
        .any_mouse_button_down());

    cleanup_test_runner(runner, canvas);
}

fn dispatch_copy_output(runner: &WebRunner, text: &str) {
    let mut output = egui::PlatformOutput::default();
    output
        .commands
        .push(egui::OutputCommand::CopyText(text.into()));
    runner
        .core
        .borrow_mut()
        .as_mut()
        .expect("core")
        .handle_platform_output(output);
}

fn assert_null_clipboard_degrades_safely(runner: &super::WebRunner) {
    let _guard = ClipboardStubGuard::install(&JsValue::NULL, None);
    copy_text_to_clipboard("null-clipboard");
    dispatch_copy_output(runner, "null-via-output");
}

async fn assert_rejected_write_text_has_no_unhandled_rejection(
    runner: &super::WebRunner,
    win: &web_sys::Window,
) {
    let rejections = Rc::new(Cell::new(0_u32));
    let calls = Rc::new(Cell::new(0_u32));
    let rej_counter = Rc::clone(&rejections);
    let rej_cb = Closure::wrap(Box::new(move |_: Event| {
        rej_counter.set(rej_counter.get() + 1);
    }) as Box<dyn FnMut(Event)>);
    let _ =
        win.add_event_listener_with_callback("unhandledrejection", rej_cb.as_ref().unchecked_ref());
    {
        let call_counter = Rc::clone(&calls);
        let write_cb = Closure::wrap(Box::new(move |_: JsValue| {
            call_counter.set(call_counter.get() + 1);
            js_sys::Promise::reject(&JsValue::from_str("NotAllowedError"))
        }) as Box<dyn FnMut(JsValue) -> js_sys::Promise>);
        let clip_obj = js_sys::Object::new();
        set_prop(&clip_obj, "writeText", write_cb.as_ref());
        let _guard = ClipboardStubGuard::install(clip_obj.as_ref(), Some(write_cb));
        copy_text_to_clipboard("rejected-direct");
        dispatch_copy_output(runner, "rejected-output");
        sleep_ms(30).await;
    }
    let _ = win
        .remove_event_listener_with_callback("unhandledrejection", rej_cb.as_ref().unchecked_ref());
    assert_eq!(calls.get(), 2, "rejected writeText stub must be invoked");
    assert_eq!(rejections.get(), 0, "rejected writeText must not escalate");
}

async fn assert_resolved_write_text_receives_text(runner: &super::WebRunner) {
    let written = Rc::new(RefCell::new(Vec::<String>::new()));
    {
        let written_log = Rc::clone(&written);
        let write_cb = Closure::wrap(Box::new(move |val: JsValue| {
            if let Some(s) = val.as_string() {
                written_log.borrow_mut().push(s);
            }
            js_sys::Promise::resolve(&JsValue::UNDEFINED)
        }) as Box<dyn FnMut(JsValue) -> js_sys::Promise>);
        let clip_obj = js_sys::Object::new();
        set_prop(&clip_obj, "writeText", write_cb.as_ref());
        let _guard = ClipboardStubGuard::install(clip_obj.as_ref(), Some(write_cb));
        let direct = plot_workbench::export::copy_text_to_clipboard("direct-text");
        assert!(direct.is_ok(), "direct clipboard write failed: {direct:?}");
        dispatch_copy_output(runner, "resolved-text");
        sleep_ms(20).await;
    }
    assert_eq!(
        written.borrow().as_slice(),
        &["direct-text", "resolved-text"]
    );
}

#[wasm_bindgen_test]
async fn wasm_clipboard_handles_null_rejected_and_resolved_write_text() {
    let (runner, canvas, _input) = start_test_runner().await;
    let win = web_sys::window().expect("window");

    assert_null_clipboard_degrades_safely(&runner);
    assert_rejected_write_text_has_no_unhandled_rejection(&runner, &win).await;
    assert_resolved_write_text_receives_text(&runner).await;

    cleanup_test_runner(runner, canvas);
}
