#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Thin `math_explorer_gui` desktop and WebAssembly binary entrypoint.

use math_explorer_gui::app::MathExplorerApp;
use math_explorer_gui::{accessibility, diagnostics, tabs, verified_engine};

#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    diagnostics::init_panic_hook();
    tabs::link_workbenches();
    let _ = federated_registry::global_registry();
    accessibility::init_accessibility_bridge();
    let native_options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1200.0, 800.0])
            .with_min_inner_size([800.0, 600.0])
            .with_title("Math Explorer"),
        ..Default::default()
    };
    eframe::run_native(
        "Math Explorer",
        native_options,
        Box::new(|cc| Ok(Box::new(MathExplorerApp::new(cc)))),
    )
}

#[cfg(target_arch = "wasm32")]
fn main() {
    use math_explorer_gui::wasm_startup::{
        clear_boot_sentinel, render_startup_error_panel, show_wasm_startup_error,
        show_webgl_recovery_panel,
    };
    use math_explorer_gui::web_shell_contract;
    use wasm_bindgen::JsCast;

    console_error_panic_hook::set_once();
    tabs::link_workbenches();
    let _ = federated_registry::global_registry();
    accessibility::init_accessibility_bridge();
    math_explorer_gui::webgl_recovery::install_global_webgl_error_hooks();

    let web_options = eframe::WebOptions::default();

    wasm_bindgen_futures::spawn_local(async {
        let Some(window) = web_sys::window() else {
            return;
        };
        let Some(doc) = window.document() else {
            return;
        };
        let canvas_el = doc.get_element_by_id(web_shell_contract::DOM_ID_CANVAS);
        let Some(canvas) = canvas_el.and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok())
        else {
            render_startup_error_panel(
                &doc,
                web_shell_contract::ERROR_WEBGL_CATEGORY,
                "Canvas Missing",
                "Required WebGL canvas element was not found in index.html.",
                "Canvas element missing",
            );
            return;
        };

        let start_result = math_explorer_gui::web_runner::start_web_app(
            canvas,
            web_options,
            Box::new(|cc| Ok(Box::new(MathExplorerApp::new(cc)))),
        )
        .await;

        match start_result {
            Ok(()) => {
                clear_boot_sentinel(&window);
            }
            Err(err) => {
                let err_msg = format!("{err:?}");
                if err_msg.to_ascii_lowercase().contains("webgl") {
                    show_webgl_recovery_panel(&doc, &err_msg);
                } else {
                    show_wasm_startup_error(&doc, &err_msg);
                }
            }
        }
    });
}
