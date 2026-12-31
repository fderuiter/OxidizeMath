use super::WebRunner;
use crate::app::MathExplorerApp;
use eframe::egui;
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;
use wasm_bindgen::closure::Closure;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use wasm_bindgen_test::wasm_bindgen_test;
use web_sys::{Event, HtmlCanvasElement, HtmlInputElement};

pub(super) fn set_prop(obj: &js_sys::Object, key: &str, val: &JsValue) {
    let _ = js_sys::Reflect::set(obj.as_ref(), &key.into(), val);
}

pub(super) fn construct_event(ctor_name: &str, event_type: &str, init: &js_sys::Object) -> Event {
    let win = web_sys::window().expect("window");
    let ctor: js_sys::Function = js_sys::Reflect::get(win.as_ref(), &ctor_name.into())
        .expect("event constructor")
        .unchecked_into();
    let args = js_sys::Array::of2(&event_type.into(), init.as_ref());
    js_sys::Reflect::construct(&ctor, &args)
        .expect("Reflect::construct event")
        .unchecked_into()
}

fn make_keyboard_event(kind: &str, key: &str) -> Event {
    let init = web_sys::EventInit::new();
    init.set_bubbles(true);
    init.set_cancelable(true);
    set_prop(init.unchecked_ref(), "key", &key.into());
    construct_event("KeyboardEvent", kind, init.unchecked_ref())
}

fn make_input_event(is_composing: bool, input_type: &str) -> Event {
    let json =
        format!(r#"{{"bubbles":true,"isComposing":{is_composing},"inputType":"{input_type}"}}"#);
    let init: js_sys::Object = js_sys::JSON::parse(&json)
        .expect("InputEventInit JSON")
        .unchecked_into();
    construct_event("InputEvent", "input", &init)
}

fn make_composition_event(kind: &str, data: &str) -> Event {
    let init = web_sys::EventInit::new();
    init.set_bubbles(true);
    set_prop(init.unchecked_ref(), "data", &data.into());
    construct_event("CompositionEvent", kind, init.unchecked_ref())
}

fn make_paste_event(text: &str) -> Event {
    let win = web_sys::window().expect("window");
    let dt_ctor: js_sys::Function = js_sys::Reflect::get(win.as_ref(), &"DataTransfer".into())
        .expect("DataTransfer constructor")
        .unchecked_into();
    let dt: web_sys::DataTransfer = js_sys::Reflect::construct(&dt_ctor, &js_sys::Array::new())
        .expect("new DataTransfer")
        .unchecked_into();
    let _ = dt.set_data("text/plain", text);

    let init = web_sys::EventInit::new();
    init.set_bubbles(true);
    init.set_cancelable(true);
    set_prop(init.unchecked_ref(), "clipboardData", dt.as_ref());
    construct_event("ClipboardEvent", "paste", init.unchecked_ref())
}

pub(super) async fn sleep_ms(ms: i32) {
    let promise = js_sys::Promise::new(&mut |resolve, _| {
        if let Some(win) = web_sys::window() {
            let _ = win.set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, ms);
        }
    });
    let _ = JsFuture::from(promise).await;
}

pub(super) async fn start_test_runner() -> (WebRunner, HtmlCanvasElement, HtmlInputElement) {
    let window = web_sys::window().expect("window");
    let doc = window.document().expect("document");
    let body = doc.body().expect("body");
    let canvas = doc
        .create_element("canvas")
        .expect("canvas")
        .dyn_into::<HtmlCanvasElement>()
        .expect("HtmlCanvasElement");
    canvas.set_width(320);
    canvas.set_height(240);
    let _ = body.append_child(&canvas);

    let runner = WebRunner::new();
    runner
        .start(canvas.clone(), MathExplorerApp::new)
        .await
        .expect("WebRunner::start should succeed");
    let input = runner
        .core
        .borrow()
        .as_ref()
        .expect("RunnerCore must exist")
        .text_agent
        .input_element()
        .clone();
    (runner, canvas, input)
}

pub(super) fn drain_events(runner: &WebRunner) -> Vec<egui::Event> {
    let mut guard = runner.core.borrow_mut();
    let core = guard.as_mut().expect("RunnerCore must exist");
    std::mem::take(&mut core.input.raw.events)
}

fn clear_pending_raf(runner: &WebRunner) {
    let mut guard = runner.core.borrow_mut();
    let core = guard.as_mut().expect("RunnerCore must exist");
    if let (Some(win), Some(id)) = (web_sys::window(), core.raf_id.take()) {
        let _ = win.cancel_animation_frame(id);
    }
    core.raf_pending = false;
    core.cancel_timeout();
}

#[wasm_bindgen_test]
async fn wasm_text_agent_emits_single_text_event_for_printable_key() {
    let (runner, canvas, input) = start_test_runner().await;
    drain_events(&runner);

    let kd = make_keyboard_event("keydown", "a");
    let _ = input.dispatch_event(&kd).expect("dispatch keydown");
    assert!(!kd.default_prevented());

    input.set_value("a");
    let inp = make_input_event(false, "insertText");
    let _ = input.dispatch_event(&inp).expect("dispatch input");

    let events = drain_events(&runner);
    let texts: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            egui::Event::Text(s) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(texts, vec!["a"]);
    assert!(events.iter().any(|e| matches!(
        e,
        egui::Event::Key {
            key: egui::Key::A,
            pressed: true,
            ..
        }
    )));
    assert_eq!(input.value(), "");

    runner.destroy();
    canvas.remove();
}

#[wasm_bindgen_test]
async fn wasm_text_agent_space_delivers_once_and_canvas_prevents_scroll() {
    let (runner, canvas, input) = start_test_runner().await;
    drain_events(&runner);

    let kd_agent = make_keyboard_event("keydown", " ");
    let _ = input.dispatch_event(&kd_agent).expect("agent keydown");
    assert!(
        !kd_agent.default_prevented(),
        "TextAgent must not prevent_default on Space so input event fires"
    );
    input.set_value(" ");
    let _ = input
        .dispatch_event(&make_input_event(false, "insertText"))
        .expect("agent input");
    let agent_texts: Vec<String> = drain_events(&runner)
        .into_iter()
        .filter_map(|e| match e {
            egui::Event::Text(s) => Some(s),
            _ => None,
        })
        .collect();
    assert_eq!(agent_texts, vec![" "]);

    let kd_canvas = make_keyboard_event("keydown", " ");
    let _ = canvas.dispatch_event(&kd_canvas).expect("canvas keydown");
    let canvas_events = drain_events(&runner);
    assert!(
        kd_canvas.default_prevented(),
        "Canvas must prevent_default on Space (cancelable={}, events={canvas_events:?})",
        kd_canvas.cancelable()
    );
    let canvas_texts: Vec<String> = canvas_events
        .into_iter()
        .filter_map(|e| match e {
            egui::Event::Text(s) => Some(s),
            _ => None,
        })
        .collect();
    assert_eq!(canvas_texts, vec![" "]);

    runner.destroy();
    canvas.remove();
}

#[wasm_bindgen_test]
async fn wasm_text_agent_ime_composition_and_paste_do_not_duplicate() {
    let (runner, canvas, input) = start_test_runner().await;
    drain_events(&runner);

    let _ = input.dispatch_event(&make_composition_event("compositionstart", ""));
    input.set_value("ni");
    let _ = input.dispatch_event(&make_composition_event("compositionupdate", "ni"));
    let comp_inp = make_input_event(true, "insertCompositionText");
    let is_comp_flag = comp_inp
        .clone()
        .dyn_into::<web_sys::InputEvent>()
        .unwrap()
        .is_composing();
    let _ = input.dispatch_event(&comp_inp);
    let _ = input.dispatch_event(&make_composition_event("compositionend", "你"));

    assert_eq!(input.value(), "");
    let ime_events = drain_events(&runner);
    assert!(
        ime_events.contains(&egui::Event::Ime(egui::ImeEvent::Preedit {
            text: "ni".into(),
            active_range_chars: None,
        }))
    );
    assert!(ime_events.contains(&egui::Event::Ime(egui::ImeEvent::Commit("你".into()))));
    assert!(
        !ime_events.iter().any(|e| matches!(e, egui::Event::Text(_))),
        "unexpected Text event during IME composition (is_composing={is_comp_flag}, events={ime_events:?})"
    );

    let paste_ev = make_paste_event("hello");
    let _ = input.dispatch_event(&paste_ev);
    assert!(paste_ev.default_prevented());
    input.set_value("hello");
    let _ = input.dispatch_event(&make_input_event(false, "insertFromPaste"));

    let paste_events = drain_events(&runner);
    assert!(paste_events.contains(&egui::Event::Paste("hello".into())));
    assert!(!paste_events
        .iter()
        .any(|e| matches!(e, egui::Event::Text(_))));
    assert_eq!(input.value(), "");

    runner.destroy();
    canvas.remove();
}

#[wasm_bindgen_test]
async fn wasm_runner_finite_repaint_timer_schedules_wakes_and_cleans_up() {
    let (runner, canvas, _input) = start_test_runner().await;
    clear_pending_raf(&runner);

    {
        let mut guard = runner.core.borrow_mut();
        let core = guard.as_mut().expect("core");
        core.request_repaint_after(Duration::MAX);
        assert!(core.timeout_id.is_none());

        core.request_repaint_after(Duration::from_secs(u64::MAX / 2));
        assert!(core.timeout_id.is_some());
        core.cancel_timeout();

        core.request_repaint_after(Duration::from_millis(400));
        let first_id = core.timeout_id.expect("first timeout");
        core.request_repaint_after(Duration::from_millis(800));
        assert_eq!(core.timeout_id, Some(first_id));

        core.request_repaint_after(Duration::from_millis(25));
        let earlier_id = core.timeout_id.expect("earlier timeout");
        assert_ne!(earlier_id, first_id);
    }

    sleep_ms(80).await;
    {
        let guard = runner.core.borrow();
        let core = guard.as_ref().expect("core");
        assert!(
            core.timeout_id.is_none(),
            "timeout_id must clear once the timer fires"
        );
    }

    clear_pending_raf(&runner);
    {
        let mut guard = runner.core.borrow_mut();
        let core = guard.as_mut().expect("core");
        core.request_repaint_after(Duration::from_millis(500));
        assert!(core.timeout_id.is_some());
    }
    runner.destroy();
    assert!(runner.core.borrow().is_none());
    sleep_ms(40).await;
    canvas.remove();
}

struct WindowSchedulerSpy {
    orig_raf: JsValue,
    orig_timeout: JsValue,
    raf_callbacks: Rc<RefCell<Vec<JsValue>>>,
    timeout_callbacks: Rc<RefCell<Vec<JsValue>>>,
    _raf_spy: Closure<dyn FnMut(JsValue) -> JsValue>,
    _timeout_spy: Closure<dyn FnMut(JsValue, JsValue) -> JsValue>,
}

impl WindowSchedulerSpy {
    fn install() -> Self {
        let win = web_sys::window().expect("window");
        let orig_raf =
            js_sys::Reflect::get(win.as_ref(), &"requestAnimationFrame".into()).expect("raf");
        let orig_timeout =
            js_sys::Reflect::get(win.as_ref(), &"setTimeout".into()).expect("setTimeout");

        let raf_callbacks = Rc::new(RefCell::new(Vec::new()));
        let raf_log = Rc::clone(&raf_callbacks);
        let orig_raf_fn: js_sys::Function = orig_raf.clone().unchecked_into();
        let win_raf = win.clone();
        let raf_spy = Closure::wrap(Box::new(move |cb: JsValue| {
            raf_log.borrow_mut().push(cb.clone());
            orig_raf_fn
                .call1(win_raf.as_ref(), &cb)
                .unwrap_or(JsValue::from_f64(0.0))
        }) as Box<dyn FnMut(JsValue) -> JsValue>);

        let timeout_callbacks = Rc::new(RefCell::new(Vec::new()));
        let timeout_log = Rc::clone(&timeout_callbacks);
        let orig_timeout_fn: js_sys::Function = orig_timeout.clone().unchecked_into();
        let win_to = win.clone();
        let timeout_spy = Closure::wrap(Box::new(move |cb: JsValue, delay: JsValue| {
            timeout_log.borrow_mut().push(cb.clone());
            orig_timeout_fn
                .call2(win_to.as_ref(), &cb, &delay)
                .unwrap_or(JsValue::from_f64(0.0))
        }) as Box<dyn FnMut(JsValue, JsValue) -> JsValue>);

        set_prop(
            win.unchecked_ref(),
            "requestAnimationFrame",
            raf_spy.as_ref(),
        );
        set_prop(win.unchecked_ref(), "setTimeout", timeout_spy.as_ref());

        Self {
            orig_raf,
            orig_timeout,
            raf_callbacks,
            timeout_callbacks,
            _raf_spy: raf_spy,
            _timeout_spy: timeout_spy,
        }
    }
}

impl Drop for WindowSchedulerSpy {
    fn drop(&mut self) {
        if let Some(win) = web_sys::window() {
            set_prop(win.unchecked_ref(), "requestAnimationFrame", &self.orig_raf);
            set_prop(win.unchecked_ref(), "setTimeout", &self.orig_timeout);
        }
    }
}

fn core_closures(runner: &WebRunner) -> (JsValue, JsValue) {
    let guard = runner.core.borrow();
    let core = guard.as_ref().expect("core");
    (
        core.raf_closure.as_ref().clone(),
        core.timeout_closure.as_ref().clone(),
    )
}

#[wasm_bindgen_test]
async fn wasm_runner_reuses_closures_across_repaints_and_restarts_cleanly() {
    let (runner, canvas, _input) = start_test_runner().await;
    clear_pending_raf(&runner);
    let (first_raf_fn, first_timeout_fn) = core_closures(&runner);

    {
        let spy = WindowSchedulerSpy::install();
        for _ in 0..3 {
            runner
                .core
                .borrow_mut()
                .as_mut()
                .expect("core")
                .request_repaint();
            clear_pending_raf(&runner);
        }
        {
            let mut guard = runner.core.borrow_mut();
            let core = guard.as_mut().expect("core");
            core.request_repaint_after(Duration::from_millis(400));
            core.request_repaint_after(Duration::from_millis(200));
            core.request_repaint_after(Duration::from_millis(100));
            core.cancel_timeout();
        }
        let raf_cbs = spy.raf_callbacks.borrow();
        assert_eq!(raf_cbs.len(), 3, "expected 3 RAF schedules");
        assert!(raf_cbs
            .iter()
            .all(|cb| js_sys::Object::is(cb, &first_raf_fn)));
        let timeout_cbs = spy.timeout_callbacks.borrow();
        assert_eq!(timeout_cbs.len(), 3, "expected 3 timeout schedules");
        assert!(timeout_cbs
            .iter()
            .all(|cb| js_sys::Object::is(cb, &first_timeout_fn)));
    }

    {
        let mut guard = runner.core.borrow_mut();
        let core = guard.as_mut().expect("core");
        core.request_repaint_after(Duration::from_millis(20));
        core.request_repaint();
    }
    runner.destroy();
    assert!(runner.core.borrow().is_none());
    sleep_ms(50).await;

    runner
        .start(canvas.clone(), MathExplorerApp::new)
        .await
        .expect("WebRunner::start after destroy should succeed");
    let (restarted_raf_fn, _) = core_closures(&runner);
    assert!(
        !js_sys::Object::is(&first_raf_fn, &restarted_raf_fn),
        "restarted session must allocate a fresh RAF closure"
    );
    sleep_ms(50).await;
    assert!(!runner.has_panicked());

    runner.destroy();
    canvas.remove();
}
