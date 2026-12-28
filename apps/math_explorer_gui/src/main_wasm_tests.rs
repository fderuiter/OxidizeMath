use crate::wasm_startup::{
    bind_fallback_reload_listener, clear_global_wasm_bindings, finish_wasm_startup,
    handle_runtime_failure, handle_webgl_failure, is_error_boundary_active,
    is_safe_mode_quarantine_active, mark_boot_initialized, notify_first_interactive_frame_rendered,
    notify_js_boot_complete, select_error_category_dom,
};
use gui_framework::headless;
use std::cell::Cell;
use std::rc::Rc;
use wasm_bindgen::JsCast;
use wasm_bindgen_test::{wasm_bindgen_test, wasm_bindgen_test_configure};

wasm_bindgen_test_configure!(run_in_browser);

fn reset_startup_dom() -> (web_sys::Window, web_sys::Document) {
    let window = web_sys::window().expect("browser window must exist");
    let doc = window.document().expect("browser document must exist");
    if let Some(root) = doc.document_element() {
        let _ = root.remove_attribute("data-boot-initialized");
        let _ = root.remove_attribute("data-boot-failed");
        let _ = root.remove_attribute("data-safe-mode");
        let _ = root.remove_attribute("data-preserved-theme");
        let _ = root.remove_attribute("data-theme");
        let _ = root.remove_attribute("data-first-frame-rendered");
    }
    let body = doc.body().expect("document body must exist");
    for id in ["loading_indicator", "the_canvas_id", "error_container"] {
        if let Some(el) = doc.get_element_by_id(id) {
            el.remove();
        }
    }

    let loading = doc.create_element("div").unwrap();
    loading.set_id("loading_indicator");
    let _ = loading.set_attribute("aria-busy", "true");
    let _ = body.append_child(&loading);

    let canvas = doc.create_element("canvas").unwrap();
    canvas.set_id("the_canvas_id");
    let _ = canvas.set_attribute("tabindex", "0");
    let _ = body.append_child(&canvas);

    let err_box = doc.create_element("div").unwrap();
    err_box.set_id("error_container");
    let _ = err_box.set_attribute("role", "region");
    let _ = err_box.set_attribute("aria-labelledby", "error_title");
    let _ = err_box.set_attribute("aria-describedby", "error_message");
    let _ = err_box.set_attribute("style", "display: none;");
    err_box.set_inner_html(
        "<h1 id=\"error_title\"></h1><p id=\"error_message\"></p>\
         <div id=\"error_recovery_steps\"><h2 id=\"error_recovery_heading\"></h2>\
         <ol id=\"error_recovery_list\"><li>Placeholder</li></ol></div>\
         <button id=\"webgl_reload_button\" type=\"button\">Reload</button>\
         <pre id=\"error_details\" style=\"display: none;\"></pre>",
    );
    let _ = body.append_child(&err_box);

    (window, doc)
}

#[wasm_bindgen_test]
fn wasm_preboot_dom_flags_and_js_boot_notifications_work() {
    let (window, doc) = reset_startup_dom();
    assert!(!is_error_boundary_active(&doc));

    mark_boot_initialized(&doc);
    assert_eq!(
        doc.document_element()
            .and_then(|r| r.get_attribute("data-boot-initialized"))
            .as_deref(),
        Some("true")
    );

    let _ = js_sys::Reflect::set(
        window.as_ref(),
        &wasm_bindgen::JsValue::from_str("wasmBindings"),
        &wasm_bindgen::JsValue::from_str("stub"),
    );
    clear_global_wasm_bindings(Some(&window));
    assert!(js_sys::Reflect::get(
        window.as_ref(),
        &wasm_bindgen::JsValue::from_str("wasmBindings")
    )
    .expect("Reflect::get should succeed")
    .is_undefined());

    let called = Rc::new(Cell::new(false));
    let called_clone = Rc::clone(&called);
    let cb = wasm_bindgen::closure::Closure::wrap(Box::new(move || {
        called_clone.set(true);
    }) as Box<dyn FnMut()>);
    let boot_obj = js_sys::Object::new();
    let _ = js_sys::Reflect::set(
        &boot_obj,
        &wasm_bindgen::JsValue::from_str("markBootComplete"),
        cb.as_ref(),
    );
    let _ = js_sys::Reflect::set(
        window.as_ref(),
        &wasm_bindgen::JsValue::from_str("__mathExplorerBoot"),
        &boot_obj,
    );
    notify_js_boot_complete(Some(&window));
    assert!(called.get(), "markBootComplete hook should be invoked");
    let _ = js_sys::Reflect::delete_property(
        window.as_ref(),
        &wasm_bindgen::JsValue::from_str("__mathExplorerBoot"),
    );
    drop(cb);

    bind_fallback_reload_listener(&doc);
    bind_fallback_reload_listener(&doc);
    assert_eq!(
        doc.get_element_by_id("webgl_reload_button")
            .and_then(|b| b.get_attribute("data-reload-bound"))
            .as_deref(),
        Some("true")
    );
}

#[wasm_bindgen_test]
fn wasm_handle_webgl_failure_renders_accessible_alert_and_focuses_reload() {
    let (_window, doc) = reset_startup_dom();
    select_error_category_dom(
        &doc,
        "webgl",
        "WebGL Initialization Failed",
        "WebGL context unavailable",
    );
    assert!(is_error_boundary_active(&doc));

    let (_window, doc) = reset_startup_dom();
    crate::accessibility::clear_test_announcements();
    handle_webgl_failure(Some(&doc), "WebGL2 context unavailable");
    handle_webgl_failure(Some(&doc), "Duplicate WebGL2 context error");

    assert!(is_error_boundary_active(&doc));
    assert!(doc.get_element_by_id("loading_indicator").is_none());
    assert_eq!(
        doc.document_element()
            .and_then(|r| r.get_attribute("data-boot-failed"))
            .as_deref(),
        Some("true")
    );
    let err_box = doc.get_element_by_id("error_container").unwrap();
    assert_eq!(err_box.get_attribute("role").as_deref(), Some("region"));
    assert!(!err_box.has_attribute("aria-live"));
    assert_eq!(
        crate::accessibility::all_announcements()
            .iter()
            .filter(|(_, p)| p == "assertive")
            .count(),
        1,
        "handle_webgl_failure must emit exactly one assertive announcement"
    );
    assert_eq!(
        err_box.get_attribute("data-error-category").as_deref(),
        Some("webgl")
    );
    assert_eq!(
        err_box.get_attribute("data-error-active").as_deref(),
        Some("true")
    );
    assert_eq!(
        doc.get_element_by_id("error_title")
            .and_then(|el| el.text_content())
            .as_deref(),
        Some("WebGL Initialization Failed")
    );
    assert_eq!(
        doc.get_element_by_id("error_details")
            .and_then(|el| el.text_content())
            .as_deref(),
        Some("WebGL2 context unavailable")
    );
    assert_eq!(
        doc.active_element().map(|el| el.id()).as_deref(),
        Some("webgl_reload_button")
    );
}

#[wasm_bindgen_test]
fn wasm_finish_startup_focuses_canvas_on_ok_and_respects_active_error_boundary() {
    let (window, doc) = reset_startup_dom();
    let canvas = doc
        .get_element_by_id("the_canvas_id")
        .unwrap()
        .dyn_into::<web_sys::HtmlCanvasElement>()
        .unwrap();
    let runner = crate::web_runner::WebRunner::new();
    finish_wasm_startup(&doc, Some(&window), &canvas, runner, Ok(()));
    assert!(doc.get_element_by_id("loading_indicator").is_none());
    assert_eq!(
        doc.active_element().map(|el| el.id()).as_deref(),
        Some("the_canvas_id")
    );

    let (window, doc) = reset_startup_dom();
    let canvas = doc
        .get_element_by_id("the_canvas_id")
        .unwrap()
        .dyn_into::<web_sys::HtmlCanvasElement>()
        .unwrap();
    let runner = crate::web_runner::WebRunner::new();
    let err_box = doc.get_element_by_id("error_container").unwrap();
    let _ = err_box.set_attribute("style", "display: flex;");
    let _ = js_sys::Reflect::set(
        window.as_ref(),
        &wasm_bindgen::JsValue::from_str("wasmBindings"),
        &wasm_bindgen::JsValue::TRUE,
    );
    finish_wasm_startup(&doc, Some(&window), &canvas, runner, Ok(()));
    assert!(
        doc.get_element_by_id("loading_indicator").is_some(),
        "active error boundary must abort finish_wasm_startup before mutating loading state"
    );
    assert!(js_sys::Reflect::get(
        window.as_ref(),
        &wasm_bindgen::JsValue::from_str("wasmBindings")
    )
    .unwrap()
    .is_undefined());
    let _ = doc
        .get_element_by_id("the_canvas_id")
        .and_then(|c| c.dyn_into::<web_sys::HtmlElement>().ok())
        .map(|c| c.blur());
}

fn mount_test_recovery_overlay(doc: &web_sys::Document) -> web_sys::Element {
    if let Some(prev) = doc.get_element_by_id("webgl_recovery_overlay") {
        prev.remove();
    }
    let overlay = doc.create_element("div").unwrap();
    overlay.set_id("webgl_recovery_overlay");
    let _ = overlay.set_attribute("hidden", "");
    let _ = overlay.set_attribute("aria-busy", "false");
    overlay.set_inner_html(
        "<button id=\"webgl_recovery_reload_button\" type=\"button\">Reload Page</button>\
         <button id=\"webgl_recovery_download_button\" type=\"button\" hidden>Download (.mws)</button>",
    );
    let _ = doc.body().unwrap().append_child(&overlay);
    overlay
}

#[wasm_bindgen_test]
fn wasm_webgl_context_lost_prevents_default_and_reveals_recovery_overlay() {
    let (window, doc) = reset_startup_dom();
    let overlay = mount_test_recovery_overlay(&doc);
    let canvas = doc
        .get_element_by_id("the_canvas_id")
        .unwrap()
        .dyn_into::<web_sys::HtmlCanvasElement>()
        .unwrap();
    let runner = crate::web_runner::WebRunner::new();
    finish_wasm_startup(&doc, Some(&window), &canvas, runner, Ok(()));
    assert_eq!(
        doc.active_element().map(|el| el.id()).as_deref(),
        Some("the_canvas_id")
    );

    let init = web_sys::EventInit::new();
    init.set_cancelable(true);
    let lost_event = web_sys::Event::new_with_event_init_dict("webglcontextlost", &init).unwrap();
    let _ = canvas.dispatch_event(&lost_event).unwrap();

    assert!(
        lost_event.default_prevented(),
        "webglcontextlost handler must call prevent_default()"
    );
    assert!(
        !overlay.has_attribute("hidden"),
        "#webgl_recovery_overlay must unhide while awaiting WebGL context restoration"
    );
    assert_eq!(overlay.get_attribute("aria-busy").as_deref(), Some("true"));
    assert!(canvas.has_attribute("inert"));
    assert_eq!(canvas.get_attribute("aria-hidden").as_deref(), Some("true"));
    assert_eq!(
        doc.active_element().map(|el| el.id()).as_deref(),
        Some("webgl_recovery_reload_button")
    );

    canvas.remove();
    overlay.remove();
}

#[wasm_bindgen_test]
fn wasm_webgl_recovery_overlay_focuses_download_when_storage_blocked_and_restores_canvas() {
    let (window, doc) = reset_startup_dom();
    let overlay = mount_test_recovery_overlay(&doc);
    let canvas = doc.get_element_by_id("the_canvas_id").unwrap();

    crate::webgl_recovery::sync_fallback_download_buttons(&doc, "{\"theme\":\"Dark\"}", true);
    crate::webgl_recovery::set_overlay_visible(&doc, true);
    assert!(canvas.has_attribute("inert"));
    assert_eq!(canvas.get_attribute("aria-hidden").as_deref(), Some("true"));
    assert_eq!(
        doc.active_element().map(|el| el.id()).as_deref(),
        Some("webgl_recovery_download_button"),
        "storage-blocked recovery must expose and focus the .mws download button"
    );

    crate::webgl_recovery::notify_recovery_completed(Some(&window), &doc);
    assert!(overlay.has_attribute("hidden"));
    assert!(!canvas.has_attribute("inert"));
    assert!(!canvas.has_attribute("aria-hidden"));
    assert_eq!(
        doc.active_element().map(|el| el.id()).as_deref(),
        Some("the_canvas_id")
    );

    canvas.remove();
    overlay.remove();
}

#[cfg(feature = "biology")]
fn step_wasm_lenia_gif_frames(
    ctx: &eframe::egui::Context,
    raw: &eframe::egui::RawInput,
    framework: &mut crate::framework::SimulationFramework,
) {
    assert_eq!(framework.active_gif_progress(), Some((0, 3)));
    for expected in [Some((1, 3)), Some((2, 3)), None] {
        let _ = headless::run(ctx, raw.clone(), |ctx| framework.show(ctx, "biology"));
        assert_eq!(framework.active_gif_progress(), expected);
    }
    let bytes = framework.export.queue.last_exported_bytes.as_deref();
    assert!(bytes.is_some_and(|b| b.starts_with(b"GIF89a")));
}

#[cfg(feature = "biology")]
fn run_wasm_lenia_export_format(
    ctx: &eframe::egui::Context,
    framework: &mut crate::framework::SimulationFramework,
    fmt: crate::framework::ExportFormat,
) {
    let raw = eframe::egui::RawInput {
        screen_rect: Some(eframe::egui::Rect::from_min_size(
            eframe::egui::Pos2::ZERO,
            eframe::egui::vec2(1024.0, 768.0),
        )),
        ..Default::default()
    };
    let _ = headless::run(ctx, raw.clone(), |ctx| {
        framework.export.show_modal = true;
        framework.queue_export(fmt);
        framework.show(ctx, "biology");
    });
    if fmt == crate::framework::ExportFormat::Gif {
        step_wasm_lenia_gif_frames(ctx, &raw, framework);
    }
    assert_eq!(
        framework.export.status_severity,
        crate::framework::ExportStatusSeverity::Success
    );
}

#[cfg(feature = "biology")]
#[wasm_bindgen_test]
fn wasm_lenia_studio_stepping_exports_and_url_roundtrip() {
    use crate::framework::{ExportFormat, SimulationFramework};
    use crate::tabs::morphogenesis::lenia::presets::PRESET_LENIA_HYDROGEMINIUM;

    let ctx = eframe::egui::Context::default();
    let mut framework = SimulationFramework::new("biology");
    framework.export.options.width = 160;
    framework.export.options.height = 120;
    framework.export.gif_frames = 3;
    assert!(framework.select_tool_by_name("LeniaTool"));
    let fast_preset = PRESET_LENIA_HYDROGEMINIUM.replace("\"grid_size\": 128", "\"grid_size\": 32");
    framework
        .apply_starter_card(
            "Lenia Hydrogeminium Swimmer",
            Some("LeniaTool"),
            Some(&fast_preset),
        )
        .expect("Hydrogeminium preset must load in WASM");

    for fmt in [
        ExportFormat::Png,
        ExportFormat::Gif,
        ExportFormat::Csv,
        ExportFormat::Json,
    ] {
        run_wasm_lenia_export_format(&ctx, &mut framework, fmt);
    }

    framework
        .apply_starter_card(
            "Lenia Hydrogeminium Swimmer",
            Some("LeniaTool"),
            Some(PRESET_LENIA_HYDROGEMINIUM),
        )
        .expect("Full 128x128 Hydrogeminium preset");

    let share_url = framework.encode_share_url().expect("WASM share URL");
    let hash_pos = share_url.find('#').expect("fragment delimiter");
    let fragment = &share_url[hash_pos..];
    assert!(fragment.len() < 4096);

    let mut restored = crate::app::MathExplorerApp::default();
    assert!(restored
        .apply_share_location_strings(fragment, "", None)
        .expect("WASM URL decode"));
    let bio_idx = restored
        .tabs
        .iter()
        .position(|t| t.name() == "Morphogenesis")
        .unwrap();
    assert_eq!(restored.tabs[bio_idx].active_tool_id(), Some("LeniaTool"));
}

#[wasm_bindgen_test]
fn wasm_finish_startup_routes_runtime_trap_to_runtime_category() {
    let (window, doc) = reset_startup_dom();
    let _ = js_sys::Reflect::delete_property(
        window.as_ref(),
        &wasm_bindgen::JsValue::from_str("__mathExplorerBoot"),
    );
    let canvas = doc
        .get_element_by_id("the_canvas_id")
        .unwrap()
        .dyn_into::<web_sys::HtmlCanvasElement>()
        .unwrap();
    let runner = crate::web_runner::WebRunner::new();
    finish_wasm_startup(
        &doc,
        Some(&window),
        &canvas,
        runner,
        Err(wasm_bindgen::JsValue::from_str("RuntimeError: unreachable")),
    );

    let err_box = doc.get_element_by_id("error_container").unwrap();
    assert_eq!(
        err_box.get_attribute("data-error-category").as_deref(),
        Some("runtime")
    );
    assert_eq!(
        doc.get_element_by_id("error_title")
            .and_then(|el| el.text_content())
            .as_deref(),
        Some("Application Runtime Error")
    );
    assert_eq!(
        doc.get_element_by_id("error_recovery_heading")
            .and_then(|el| el.text_content())
            .as_deref(),
        Some("Recovery Steps")
    );
    let recovery_list = doc.get_element_by_id("error_recovery_list").unwrap();
    assert_eq!(recovery_list.child_element_count(), 3);
    assert!(doc
        .get_element_by_id("error_details")
        .and_then(|el| el.text_content())
        .is_some_and(|txt| txt.contains("unreachable")));
    let _ = reset_startup_dom();
}

#[wasm_bindgen_test]
fn wasm_safe_mode_flag_and_first_frame_sentinel_clear_work() {
    notify_first_interactive_frame_rendered();
    let (window, doc) = reset_startup_dom();
    let root = doc.document_element().unwrap();
    let _ = root.remove_attribute("data-safe-mode");
    assert!(!is_safe_mode_quarantine_active());
    let _ = root.set_attribute("data-safe-mode", "true");
    assert!(is_safe_mode_quarantine_active());
    let _ = root.remove_attribute("data-safe-mode");

    if let Ok(Some(storage)) = window.local_storage() {
        let _ = storage.set_item("math_explorer_boot_sentinel", "{\"stage\":\"wasm_init\"}");
    }
    notify_first_interactive_frame_rendered();
    assert_eq!(
        root.get_attribute("data-first-frame-rendered").as_deref(),
        Some("true")
    );
    if let Ok(Some(storage)) = window.local_storage() {
        assert_eq!(
            storage
                .get_item("math_explorer_boot_sentinel")
                .ok()
                .flatten(),
            None
        );
    }

    let (_, doc2) = reset_startup_dom();
    handle_runtime_failure(Some(&doc2), None, "Rust panic at app.rs:42: boom");
    assert_eq!(
        doc2.get_element_by_id("error_container")
            .and_then(|el| el.get_attribute("data-error-category"))
            .as_deref(),
        Some("runtime")
    );
    let _ = reset_startup_dom();
}
