//! Headless browser `#[wasm_bindgen_test]` regression suite for RAII Drop rollback on
//! partial `WebRunner::start` / `TextAgent::attach` failure, idempotent double `destroy()`,
//! and zoom-scaled hidden IME `<input>` positioning.

#![cfg_attr(any(), verified(opt_out = "tests"))]
use super::tests::{construct_event, start_test_runner};
use super::text_agent::TextAgent;
use super::{WebRunner, REPAINT_HOOK};
use crate::app::MathExplorerApp;
use crate::web_shell_contract::DOM_ID_CANVAS_HOST;
use eframe::egui;
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::closure::Closure;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_test::wasm_bindgen_test;
use web_sys::{Document, Element, Event, HtmlCanvasElement};

struct PropertyOverrideGuard {
    target: JsValue,
    key: &'static str,
    orig: JsValue,
    had_own: bool,
    _cb: Box<dyn std::any::Any>,
}

impl PropertyOverrideGuard {
    fn install<F>(target: &JsValue, key: &'static str, cb: Closure<F>) -> Self
    where
        F: ?Sized + 'static,
    {
        let had_own = !js_sys::Object::get_own_property_descriptor(
            target.unchecked_ref::<js_sys::Object>(),
            &key.into(),
        )
        .is_undefined();
        let orig = js_sys::Reflect::get(target, &key.into()).unwrap_or(JsValue::UNDEFINED);
        let _ = js_sys::Reflect::set(target, &key.into(), cb.as_ref());
        Self {
            target: target.clone(),
            key,
            orig,
            had_own,
            _cb: Box::new(cb),
        }
    }
}

impl Drop for PropertyOverrideGuard {
    fn drop(&mut self) {
        if self.had_own {
            let _ = js_sys::Reflect::set(&self.target, &self.key.into(), &self.orig);
        } else {
            let _ = js_sys::Reflect::delete_property(
                self.target.unchecked_ref::<js_sys::Object>(),
                &self.key.into(),
            );
        }
    }
}

fn make_faulting_add_listener(target: JsValue, fail_event: &'static str) -> PropertyOverrideGuard {
    let orig_fn: js_sys::Function = js_sys::Reflect::get(&target, &"addEventListener".into())
        .expect("addEventListener")
        .unchecked_into();
    let target_for_cb = target.clone();
    let cb = Closure::wrap(Box::new(
        move |ev_type: JsValue, listener: JsValue, opts: JsValue| -> Result<JsValue, JsValue> {
            if ev_type.as_string().as_deref() == Some(fail_event) {
                return Err(JsValue::from_str(&format!(
                    "injected addEventListener failure for {fail_event}"
                )));
            }
            orig_fn.call3(&target_for_cb, &ev_type, &listener, &opts)
        },
    )
        as Box<dyn FnMut(JsValue, JsValue, JsValue) -> Result<JsValue, JsValue>>);
    PropertyOverrideGuard::install(&target, "addEventListener", cb)
}

fn create_test_canvas(doc: &Document) -> HtmlCanvasElement {
    if let Some(existing) = doc.get_element_by_id(DOM_ID_CANVAS_HOST) {
        existing.remove();
    }
    let canvas: HtmlCanvasElement = doc
        .create_element("canvas")
        .expect("canvas")
        .dyn_into()
        .expect("HtmlCanvasElement");
    canvas.set_width(320);
    canvas.set_height(240);
    doc.body()
        .expect("body")
        .append_child(&canvas)
        .expect("append canvas");
    canvas
}

fn count_hidden_ime_inputs(doc: &Document) -> u32 {
    doc.query_selector_all("input[aria-hidden='true']")
        .map(|list| list.length())
        .unwrap_or(0)
}

fn dispatch_probe_events(canvas: &HtmlCanvasElement) {
    let win = web_sys::window().expect("window");
    let init = web_sys::EventInit::new();
    init.set_bubbles(true);
    init.set_cancelable(true);
    for (ctor, kind, on_window) in [
        ("MouseEvent", "mousedown", false),
        ("MouseEvent", "mousemove", true),
        ("MouseEvent", "mouseup", true),
        ("MouseEvent", "mouseleave", false),
        ("KeyboardEvent", "keydown", false),
        ("KeyboardEvent", "keyup", false),
        ("Event", "resize", true),
    ] {
        let ev: Event = construct_event(ctor, kind, init.unchecked_ref());
        if on_window {
            let _ = win.dispatch_event(&ev);
        } else {
            let _ = canvas.dispatch_event(&ev);
        }
    }
}

fn cleanup_dom_canvas(doc: &Document, canvas: &HtmlCanvasElement) {
    if let Some(host) = doc.get_element_by_id(DOM_ID_CANVAS_HOST) {
        host.remove();
    }
    canvas.remove();
}

#[wasm_bindgen_test]
async fn wasm_start_failure_in_dom_listeners_rolls_back_without_closure_traps() {
    let doc = web_sys::window().and_then(|w| w.document()).expect("doc");
    let baseline_ime = count_hidden_ime_inputs(&doc);
    let canvas = create_test_canvas(&doc);
    let runner = WebRunner::new();

    {
        let _fault = make_faulting_add_listener(canvas.clone().into(), "wheel");
        let res = runner.start(canvas.clone(), MathExplorerApp::new).await;
        assert!(
            res.is_err(),
            "injected wheel listener error must fail start"
        );
    }

    assert!(runner.core.borrow().is_none(), "core must remain None");
    assert!(runner.resize.borrow().is_none(), "resize must remain None");
    assert!(
        runner.listeners.borrow().is_empty(),
        "listeners must remain empty"
    );
    assert!(
        REPAINT_HOOK.with(|slot| slot.borrow().is_none()),
        "REPAINT_HOOK must not be committed on failed start"
    );
    assert_eq!(
        count_hidden_ime_inputs(&doc),
        baseline_ime,
        "hidden IME input must be removed on rollback"
    );

    dispatch_probe_events(&canvas);
    assert!(!runner.has_panicked(), "no closure traps after rollback");
    cleanup_dom_canvas(&doc, &canvas);
}

#[wasm_bindgen_test]
async fn wasm_start_failure_in_a11y_attach_rolls_back_ime_and_painter() {
    let doc = web_sys::window().and_then(|w| w.document()).expect("doc");
    let baseline_ime = count_hidden_ime_inputs(&doc);
    if let Some(existing) = doc.get_element_by_id(DOM_ID_CANVAS_HOST) {
        existing.remove();
    }
    let host: Element = doc.create_element("div").expect("div");
    host.set_id(DOM_ID_CANVAS_HOST);
    let canvas: HtmlCanvasElement = doc
        .create_element("canvas")
        .expect("canvas")
        .dyn_into()
        .expect("HtmlCanvasElement");
    canvas.set_width(320);
    canvas.set_height(240);
    host.append_child(&canvas).expect("append canvas");
    doc.body()
        .expect("body")
        .append_child(&host)
        .expect("append host");

    let runner = WebRunner::new();
    {
        let fail_shadow =
            Closure::wrap(Box::new(move |_init: JsValue| -> Result<JsValue, JsValue> {
                Err(JsValue::from_str("injected attachShadow failure"))
            })
                as Box<dyn FnMut(JsValue) -> Result<JsValue, JsValue>>);
        let _guard = PropertyOverrideGuard::install(host.as_ref(), "attachShadow", fail_shadow);
        let res = runner.start(canvas.clone(), MathExplorerApp::new).await;
        assert!(res.is_err(), "injected attachShadow error must fail start");
    }

    assert!(runner.core.borrow().is_none());
    assert!(runner.resize.borrow().is_none());
    assert!(runner.listeners.borrow().is_empty());
    assert_eq!(
        count_hidden_ime_inputs(&doc),
        baseline_ime,
        "TextAgent must be rolled back when ShadowDomA11yAdapter::attach fails"
    );

    dispatch_probe_events(&canvas);
    assert!(!runner.has_panicked());
    cleanup_dom_canvas(&doc, &canvas);
}

#[wasm_bindgen_test]
fn wasm_text_agent_attach_failure_does_not_leak_hidden_input() {
    let doc = web_sys::window().and_then(|w| w.document()).expect("doc");
    let baseline_ime = count_hidden_ime_inputs(&doc);
    let orig_create: js_sys::Function = js_sys::Reflect::get(doc.as_ref(), &"createElement".into())
        .expect("createElement")
        .unchecked_into();
    let doc_clone = doc.clone();
    let input_guards: Rc<RefCell<Vec<PropertyOverrideGuard>>> = Rc::new(RefCell::new(Vec::new()));
    let guards_cb = Rc::clone(&input_guards);
    let create_cb = Closure::wrap(Box::new(move |tag: JsValue| -> Result<JsValue, JsValue> {
        let el = orig_create.call1(doc_clone.as_ref(), &tag)?;
        if tag.as_string().as_deref() == Some("input") {
            guards_cb
                .borrow_mut()
                .push(make_faulting_add_listener(el.clone(), "compositionend"));
        }
        Ok(el)
    })
        as Box<dyn FnMut(JsValue) -> Result<JsValue, JsValue>>);
    let _create_guard = PropertyOverrideGuard::install(doc.as_ref(), "createElement", create_cb);

    let core = Rc::new(RefCell::new(None));
    let res = TextAgent::attach(&core, doc.clone().into());
    assert!(
        res.is_err(),
        "injected compositionend listener error must fail attach"
    );
    assert_eq!(
        count_hidden_ime_inputs(&doc),
        baseline_ime,
        "failed TextAgent::attach must not mount hidden <input>"
    );
}

#[wasm_bindgen_test]
async fn wasm_double_destroy_is_idempotent_and_trap_free() {
    let (runner, canvas, _input) = start_test_runner().await;
    let doc = web_sys::window().and_then(|w| w.document()).expect("doc");

    runner.destroy();
    runner.destroy();

    assert!(runner.core.borrow().is_none());
    assert!(runner.resize.borrow().is_none());
    assert!(runner.listeners.borrow().is_empty());
    assert!(!runner.has_panicked());

    dispatch_probe_events(&canvas);
    assert!(!runner.has_panicked());
    cleanup_dom_canvas(&doc, &canvas);
}

fn parse_px(value: &str) -> f64 {
    value
        .strip_suffix("px")
        .expect("CSS length must end with px")
        .parse::<f64>()
        .expect("CSS length must be a valid f64")
}

fn assert_ime_style_px(input: &web_sys::HtmlInputElement, expected_x: f64, expected_y: f64) {
    let style = input.style();
    let actual_x = parse_px(&style.get_property_value("left").expect("left style"));
    let actual_y = parse_px(&style.get_property_value("top").expect("top style"));
    assert!(
        (actual_x - expected_x).abs() < 1e-2,
        "left mismatch: actual={actual_x}px expected={expected_x}px"
    );
    assert!(
        (actual_y - expected_y).abs() < 1e-2,
        "top mismatch: actual={actual_y}px expected={expected_y}px"
    );
}

#[wasm_bindgen_test]
async fn wasm_ime_update_scales_by_zoom_and_falls_back_on_invalid_zoom() {
    let (runner, canvas, input) = start_test_runner().await;
    let doc = web_sys::window().and_then(|w| w.document()).expect("doc");
    let rect = canvas.get_bounding_client_rect();
    let cursor_rect = egui::Rect::from_min_max(egui::pos2(20.0, 10.0), egui::pos2(22.0, 30.0));
    let ime = egui::output::IMEOutput {
        purpose: egui::IMEPurpose::Normal,
        rect: cursor_rect,
        cursor_rect,
        should_interrupt_composition: false,
    };

    {
        let mut guard = runner.core.borrow_mut();
        let core = guard.as_mut().expect("RunnerCore");

        core.text_agent.update_ime(Some(ime), &canvas, 1.5);
        assert_ime_style_px(&input, rect.left() + 20.0 * 1.5, rect.top() + 30.0 * 1.5);

        core.text_agent.update_ime(Some(ime), &canvas, 2.0);
        assert_ime_style_px(&input, rect.left() + 20.0 * 2.0, rect.top() + 30.0 * 2.0);

        for invalid in [0.0_f32, -1.5, f32::NAN, f32::INFINITY] {
            core.text_agent.update_ime(Some(ime), &canvas, invalid);
            assert_ime_style_px(&input, rect.left() + 20.0, rect.top() + 30.0);
        }

        core.egui_ctx.set_zoom_factor(1.75);
        let mut frame_out = core.egui_ctx.run_ui(egui::RawInput::default(), |_| {});
        frame_out.textures_delta.clear();
        assert!((core.egui_ctx.zoom_factor() - 1.75).abs() < 1e-4);
        let platform_out = egui::PlatformOutput {
            ime: Some(ime),
            ..Default::default()
        };
        core.handle_platform_output(platform_out);
        assert_ime_style_px(&input, rect.left() + 20.0 * 1.75, rect.top() + 30.0 * 1.75);
    }

    runner.destroy();
    cleanup_dom_canvas(&doc, &canvas);
}
