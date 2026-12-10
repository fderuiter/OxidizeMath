//! WebAssembly pre-boot/post-boot DOM synchronization, boot sentinel clearing,
//! Safe Mode detection, and custom `web_runner::WebRunner` startup completion helpers.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
#[cfg(any(target_arch = "wasm32", test))]
use crate::web_shell_contract;

/// Returns `true` when `error_msg` matches any of the 14 declarative WebAssembly runtime trap tokens.
#[cfg(any(target_arch = "wasm32", test))]
#[must_use]
pub(crate) fn is_runtime_trap_message(error_msg: &str) -> bool {
    let lower = error_msg.to_ascii_lowercase();
    web_shell_contract::RUNTIME_TRAP_TOKENS
        .iter()
        .any(|token| lower.contains(token))
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) const fn is_safe_mode_quarantine_active() -> bool {
    false
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn notify_first_interactive_frame_rendered() {}

#[cfg(target_arch = "wasm32")]
pub(crate) fn mark_boot_initialized(doc: &web_sys::Document) {
    if let Some(root) = doc.document_element() {
        let _ = root.set_attribute("data-boot-initialized", "true");
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn is_error_boundary_active(doc: &web_sys::Document) -> bool {
    if doc
        .document_element()
        .and_then(|root| root.get_attribute("data-boot-failed"))
        .as_deref()
        == Some("true")
    {
        return true;
    }
    let Some(error_container) = doc.get_element_by_id(web_shell_contract::DOM_ID_ERROR_CONTAINER)
    else {
        return false;
    };
    if error_container
        .get_attribute("data-error-active")
        .as_deref()
        == Some("true")
    {
        return true;
    }
    error_container
        .get_attribute("style")
        .is_some_and(|style| style.contains("display: flex") || style.contains("display:flex"))
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn clear_global_wasm_bindings(window: Option<&web_sys::Window>) {
    if let Some(win) = window {
        let _ = js_sys::Reflect::delete_property(
            win.as_ref(),
            &wasm_bindgen::JsValue::from_str(web_shell_contract::GLOBAL_WASM_BINDINGS),
        );
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn notify_js_boot_complete(window: Option<&web_sys::Window>) {
    let Some(win) = window else {
        return;
    };
    let Ok(boot) = js_sys::Reflect::get(
        win.as_ref(),
        &wasm_bindgen::JsValue::from_str(web_shell_contract::GLOBAL_BOOT_API),
    ) else {
        return;
    };
    if boot.is_undefined() || boot.is_null() {
        return;
    }
    if let Ok(mark_fn) =
        js_sys::Reflect::get(&boot, &wasm_bindgen::JsValue::from_str("markBootComplete"))
    {
        use wasm_bindgen::JsCast;
        if let Ok(func) = mark_fn.dyn_into::<js_sys::Function>() {
            let _ = func.call0(&boot);
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn bind_reload_button_by_id(doc: &web_sys::Document, id: &str) {
    use wasm_bindgen::JsCast;
    let Some(reload_btn) = doc.get_element_by_id(id) else {
        return;
    };
    if reload_btn.get_attribute("data-reload-bound").as_deref() == Some("true") {
        return;
    }
    let _ = reload_btn.set_attribute("data-reload-bound", "true");
    let listener = wasm_bindgen::closure::Closure::wrap(Box::new(|event: web_sys::Event| {
        event.prevent_default();
        if let Some(win) = web_sys::window() {
            let _ = win.location().reload();
        }
    }) as Box<dyn FnMut(web_sys::Event)>);
    let _ = reload_btn.add_event_listener_with_callback("click", listener.as_ref().unchecked_ref());
    listener.forget();
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn bind_fallback_reload_listener(doc: &web_sys::Document) {
    bind_reload_button_by_id(doc, web_shell_contract::DOM_ID_RELOAD_BUTTON);
    bind_reload_button_by_id(doc, web_shell_contract::DOM_ID_WEBGL_RECOVERY_RELOAD_BUTTON);
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn is_safe_mode_quarantine_active() -> bool {
    web_sys::window()
        .and_then(|w| w.document())
        .and_then(|d| d.document_element())
        .and_then(|root| root.get_attribute("data-safe-mode"))
        .as_deref()
        == Some("true")
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn notify_first_interactive_frame_rendered() {
    use wasm_bindgen::JsCast;

    let Some(win) = web_sys::window() else {
        return;
    };
    if let Some(root) = win.document().and_then(|d| d.document_element()) {
        let _ = root.set_attribute("data-first-frame-rendered", "true");
    }
    if let Ok(Some(storage)) = win.local_storage() {
        let _ = storage.remove_item(web_shell_contract::STORAGE_KEY_BOOT_SENTINEL);
    }
    if let Ok(boot) = js_sys::Reflect::get(
        win.as_ref(),
        &wasm_bindgen::JsValue::from_str(web_shell_contract::GLOBAL_BOOT_API),
    ) {
        if !boot.is_undefined() && !boot.is_null() {
            if let Ok(mark_fn) = js_sys::Reflect::get(
                &boot,
                &wasm_bindgen::JsValue::from_str("markFirstFrameRendered"),
            ) {
                if let Ok(func) = mark_fn.dyn_into::<js_sys::Function>() {
                    let _ = func.call0(&boot);
                }
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn clear_boot_sentinel_on_non_runtime_error(window: Option<&web_sys::Window>) {
    let Some(win) = window else {
        return;
    };
    if let Ok(Some(storage)) = win.local_storage() {
        let _ = storage.remove_item(web_shell_contract::STORAGE_KEY_BOOT_SENTINEL);
    }
}

#[cfg(target_arch = "wasm32")]
fn recovery_steps_for_category(category: &str) -> (&'static str, &'static [&'static str]) {
    if category == web_shell_contract::ERROR_RUNTIME_CATEGORY {
        (
            web_shell_contract::ERROR_RUNTIME_HEADING,
            web_shell_contract::ERROR_RUNTIME_STEPS,
        )
    } else {
        (
            web_shell_contract::ERROR_WEBGL_HEADING,
            web_shell_contract::ERROR_WEBGL_STEPS,
        )
    }
}

#[cfg(target_arch = "wasm32")]
fn populate_error_recovery_dom(doc: &web_sys::Document, category: &str) {
    if category == web_shell_contract::ERROR_WEBGL_CATEGORY {
        return;
    }
    let (heading, steps) = recovery_steps_for_category(category);
    if let Some(heading_el) =
        doc.get_element_by_id(web_shell_contract::DOM_ID_ERROR_RECOVERY_HEADING)
    {
        heading_el.set_text_content(Some(heading));
    }
    if let Some(list_el) = doc.get_element_by_id(web_shell_contract::DOM_ID_ERROR_RECOVERY_LIST) {
        while let Some(child) = list_el.first_child() {
            let _ = list_el.remove_child(&child);
        }
        for step in steps {
            if let Ok(li) = doc.create_element("li") {
                li.set_text_content(Some(step));
                let _ = list_el.append_child(&li);
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn select_error_category_dom(
    doc: &web_sys::Document,
    category: &str,
    title: &str,
    message: &str,
) {
    if let Some(overlay) = doc.get_element_by_id(web_shell_contract::DOM_ID_WEBGL_RECOVERY_OVERLAY)
    {
        let _ = overlay.set_attribute("aria-busy", "false");
        let _ = overlay.set_attribute("hidden", "");
        let _ = overlay.set_attribute("style", "display: none;");
    }
    if let Some(error_container) = doc.get_element_by_id(web_shell_contract::DOM_ID_ERROR_CONTAINER)
    {
        let _ = error_container.set_attribute("role", "region");
        let _ = error_container.remove_attribute("aria-live");
        let _ = error_container.set_attribute("data-error-category", category);
        let _ = error_container.set_attribute("data-error-active", "true");
    }
    if let Some(title_el) = doc.get_element_by_id(web_shell_contract::DOM_ID_ERROR_TITLE) {
        title_el.set_text_content(Some(title));
    }
    if let Some(msg_el) = doc.get_element_by_id(web_shell_contract::DOM_ID_ERROR_MESSAGE) {
        msg_el.set_text_content(Some(message));
    }
    populate_error_recovery_dom(doc, category);
}

#[cfg(target_arch = "wasm32")]
fn show_fallback_error_screen(
    document: Option<&web_sys::Document>,
    category: &str,
    title: &str,
    message: &str,
    status_alert: &str,
    error_info: &str,
) {
    if document.is_some_and(is_error_boundary_active) {
        return;
    }
    crate::accessibility::announce_status_with_priority(status_alert, "assertive");
    let Some(doc) = document else {
        return;
    };
    mark_boot_initialized(doc);
    if let Some(root) = doc.document_element() {
        let _ = root.set_attribute("data-boot-failed", "true");
    }
    if let Some(loading) = doc.get_element_by_id(web_shell_contract::DOM_ID_LOADING_INDICATOR) {
        let _ = loading.set_attribute("aria-busy", "false");
        loading.remove();
    }
    if let Some(canvas) = doc.get_element_by_id(web_shell_contract::DOM_ID_CANVAS) {
        let _ = canvas.set_attribute("inert", "");
        let _ = canvas.set_attribute("aria-hidden", "true");
        let _ = canvas.set_attribute("style", "display: none;");
    }
    crate::accessibility::dom_overlay_wasm::set_overlay_inert(doc, true);
    select_error_category_dom(doc, category, title, message);
    if let Some(error_container) = doc.get_element_by_id(web_shell_contract::DOM_ID_ERROR_CONTAINER)
    {
        let _ = error_container.set_attribute("style", "display: flex;");
    }
    if let Some(details_el) = doc.get_element_by_id(web_shell_contract::DOM_ID_ERROR_DETAILS) {
        details_el.set_text_content(Some(error_info));
        let _ = details_el.set_attribute("style", "display: block;");
    }
    bind_fallback_reload_listener(doc);
    use wasm_bindgen::JsCast;
    if let Some(reload_btn) = doc
        .get_element_by_id(web_shell_contract::DOM_ID_RELOAD_BUTTON)
        .and_then(|el| el.dyn_into::<web_sys::HtmlElement>().ok())
    {
        let _ = reload_btn.focus();
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn handle_webgl_failure(document: Option<&web_sys::Document>, error_info: &str) {
    clear_boot_sentinel_on_non_runtime_error(web_sys::window().as_ref());
    show_fallback_error_screen(
        document,
        web_shell_contract::ERROR_WEBGL_CATEGORY,
        web_shell_contract::ERROR_WEBGL_TITLE,
        web_shell_contract::ERROR_WEBGL_MESSAGE,
        web_shell_contract::ERROR_WEBGL_ALERT,
        error_info,
    );
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn handle_runtime_failure(
    document: Option<&web_sys::Document>,
    window: Option<&web_sys::Window>,
    error_info: &str,
) {
    use wasm_bindgen::JsCast;
    if let Some(win) = window {
        if let Ok(boot) = js_sys::Reflect::get(
            win.as_ref(),
            &wasm_bindgen::JsValue::from_str(web_shell_contract::GLOBAL_BOOT_API),
        ) {
            if !boot.is_undefined() && !boot.is_null() {
                if let Ok(show_fn_val) =
                    js_sys::Reflect::get(&boot, &wasm_bindgen::JsValue::from_str("showError"))
                {
                    if let Ok(show_fn) = show_fn_val.dyn_into::<js_sys::Function>() {
                        if show_fn
                            .call2(
                                &boot,
                                &wasm_bindgen::JsValue::from_str(
                                    web_shell_contract::ERROR_RUNTIME_CATEGORY,
                                ),
                                &wasm_bindgen::JsValue::from_str(error_info),
                            )
                            .is_ok()
                        {
                            return;
                        }
                    }
                }
            }
        }
    }
    show_fallback_error_screen(
        document,
        web_shell_contract::ERROR_RUNTIME_CATEGORY,
        web_shell_contract::ERROR_RUNTIME_TITLE,
        web_shell_contract::ERROR_RUNTIME_MESSAGE,
        web_shell_contract::ERROR_RUNTIME_ALERT,
        error_info,
    );
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn finish_wasm_startup(
    doc: &web_sys::Document,
    window: Option<&web_sys::Window>,
    canvas: &web_sys::HtmlCanvasElement,
    runner: crate::web_runner::WebRunner,
    start_res: Result<(), wasm_bindgen::JsValue>,
) {
    use wasm_bindgen::JsCast;

    if is_error_boundary_active(doc) {
        runner.destroy();
        clear_global_wasm_bindings(window);
        return;
    }

    match start_res {
        Ok(()) => {
            mark_boot_initialized(doc);
            notify_js_boot_complete(window);

            if let Some(loading) =
                doc.get_element_by_id(web_shell_contract::DOM_ID_LOADING_INDICATOR)
            {
                let _ = loading.set_attribute("aria-busy", "false");
                loading.remove();
            }

            crate::webgl_recovery::install_webgl_recovery(canvas, doc, window, runner);
            crate::accessibility::dom_overlay_wasm::set_overlay_inert(doc, false);

            if let Some(canvas_el) = doc
                .get_element_by_id(web_shell_contract::DOM_ID_CANVAS)
                .and_then(|el| el.dyn_into::<web_sys::HtmlElement>().ok())
            {
                let _ = canvas_el.remove_attribute("inert");
                let _ = canvas_el.remove_attribute("aria-hidden");
                let _ = canvas_el.style().remove_property("outline");
                let _ = canvas_el.focus();
            }
        }
        Err(err) => {
            let panic_summary = runner.has_panicked().then(|| {
                runner
                    .panic_summary()
                    .map(|s| s.message())
                    .unwrap_or_default()
            });
            runner.destroy();
            let err_msg = format!("{err:?}");
            let is_runtime_trap = panic_summary.is_some() || is_runtime_trap_message(&err_msg);
            eprintln!("Failed to start custom WebRunner: {err_msg}");
            if is_runtime_trap {
                let detail = panic_summary
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| err_msg.clone());
                handle_runtime_failure(Some(doc), window, &detail);
            } else {
                handle_webgl_failure(Some(doc), &err_msg);
            }
        }
    }
}

/// Launches the WebAssembly Math Explorer application using the custom `WebRunner`.
#[cfg(target_arch = "wasm32")]
pub fn run_wasm_app() {
    let initial_window = web_sys::window();
    if let Some(doc) = initial_window.as_ref().and_then(web_sys::Window::document) {
        mark_boot_initialized(&doc);
        bind_fallback_reload_listener(&doc);
        if is_error_boundary_active(&doc) {
            clear_global_wasm_bindings(initial_window.as_ref());
            return;
        }
    }

    console_error_panic_hook::set_once();
    crate::diagnostics::init_panic_hook();
    crate::tabs::link_workbenches();
    let _ = federated_registry::global_registry();
    crate::accessibility::init_accessibility_bridge();

    wasm_bindgen_futures::spawn_local(async {
        use wasm_bindgen::JsCast;

        let window = web_sys::window();
        let document = window.as_ref().and_then(web_sys::Window::document);

        let Some(ref doc) = document else {
            eprintln!("Failed to obtain DOM Document during initialization.");
            return;
        };

        if is_error_boundary_active(doc) {
            clear_global_wasm_bindings(window.as_ref());
            return;
        }

        let canvas_el = doc.get_element_by_id(web_shell_contract::DOM_ID_CANVAS);
        let Some(canvas) =
            canvas_el.and_then(|el| el.dyn_into::<web_sys::HtmlCanvasElement>().ok())
        else {
            eprintln!("Canvas element with id 'the_canvas_id' not found or invalid.");
            handle_webgl_failure(
                Some(doc),
                "Canvas element 'the_canvas_id' not found in DOM.",
            );
            return;
        };

        let runner = crate::web_runner::WebRunner::new();
        let start_res = runner
            .start(canvas.clone(), |cc| {
                cc.egui_ctx.options_mut(|o| o.screen_reader = false);
                crate::app::MathExplorerApp::new(cc)
            })
            .await;

        finish_wasm_startup(doc, window.as_ref(), &canvas, runner, start_res);
    });
}

#[cfg(all(test, target_arch = "wasm32"))]
mod tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test]
    fn wasm_startup_dom_and_sentinel_helpers_roundtrip() {
        let win = web_sys::window().expect("window");
        let doc = win.document().expect("document");
        mark_boot_initialized(&doc);
        if let Some(root) = doc.document_element() {
            assert_eq!(
                root.get_attribute("data-boot-initialized").as_deref(),
                Some("true")
            );
            let _ = root.remove_attribute("data-boot-failed");
            let _ = root.set_attribute("data-safe-mode", "true");
            assert!(is_safe_mode_quarantine_active());
            let _ = root.remove_attribute("data-safe-mode");
        }
        clear_boot_sentinel_on_non_runtime_error(Some(&win));
        notify_js_boot_complete(Some(&win));
    }
}
