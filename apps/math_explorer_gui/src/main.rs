#![doc = include_str!("../README.md")]
#[allow(missing_docs)]
pub mod accessibility;
mod app;
#[allow(missing_docs)]
pub mod async_sim;
pub mod audio;
#[allow(missing_docs)]
pub mod camera;
#[cfg(test)]
mod camera_3d_optout_tests;
#[cfg(all(
    test,
    any(
        feature = "ai",
        feature = "biology",
        feature = "epidemiology",
        feature = "physics",
        feature = "pure_math"
    )
))]
mod canvas_accessibility_tests;
mod command_palette;
#[allow(missing_docs)]
pub mod framework;
#[cfg(test)]
mod framework_tests;
#[cfg(test)]
mod interactive_tools_tests;
#[cfg(all(
    test,
    feature = "applied",
    feature = "engineering",
    feature = "physics",
    feature = "epidemiology"
))]
mod inverse_challenges_tests;
#[cfg(all(test, feature = "physics", feature = "applied"))]
mod inverse_solvers_tests;
#[cfg(all(test, target_arch = "wasm32"))]
mod main_wasm_tests;
#[cfg(test)]
mod markup_tests;
#[cfg(test)]
mod modal_accessibility_tests;
#[cfg(all(test, feature = "pure_math", feature = "applied"))]
mod paradox_atlas_and_challenge_tests;
pub mod plot3d_viewport;
#[cfg(test)]
mod plot_chrome_tests;
pub mod presets;
mod reflective_ui;
#[allow(missing_docs)]
pub mod sensitivity;
pub mod starter_gallery;
mod tab_metadata;
mod tabs;
mod telemetry;
pub mod url_state;
#[cfg(all(
    feature = "ai",
    feature = "applied",
    feature = "biology",
    feature = "physics"
))]
pub mod volumetric_scene;
#[cfg(test)]
mod walkthrough_tool_tests;
mod wasm_startup;
pub mod web_io;
pub(crate) mod web_shell_contract;
#[cfg(target_arch = "wasm32")]
mod webgl_recovery;

pub use egui_plot::{ModalFrameContext, ModalLifecycle};

use app::MathExplorerApp;
pub(crate) use wasm_startup::*;

#[cfg(test)]
pub(crate) mod test_alloc;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) mod test_rasterizer;

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: test_alloc::CountingVerifiedAllocator =
    test_alloc::CountingVerifiedAllocator;

#[cfg(all(not(test), not(target_arch = "wasm32")))]
#[global_allocator]
static GLOBAL_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[cfg(test)]
pub(crate) static VERIFIED_ALLOC_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    diagnostics::init_panic_hook();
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
        Box::new(|cc| {
            cc.egui_ctx.options_mut(|o| o.screen_reader = false);
            Ok(Box::new(MathExplorerApp::new(cc)))
        }),
    )
}

#[cfg(target_arch = "wasm32")]
fn main() {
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
    diagnostics::init_panic_hook();
    let _ = federated_registry::global_registry();
    accessibility::init_accessibility_bridge();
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
        let canvas = match canvas_el.and_then(|el| el.dyn_into::<web_sys::HtmlCanvasElement>().ok())
        {
            Some(canvas) => canvas,
            None => {
                eprintln!("Canvas element with id 'the_canvas_id' not found or invalid.");
                handle_webgl_failure(
                    Some(doc),
                    "Canvas element 'the_canvas_id' not found in DOM.",
                );
                return;
            }
        };

        let runner = eframe::WebRunner::new();
        let web_options = eframe::WebOptions::default();

        let start_res = runner
            .start(
                canvas.clone(),
                web_options,
                Box::new(|cc| {
                    cc.egui_ctx.options_mut(|o| o.screen_reader = false);
                    accessibility::dom_overlay::install_accesskit_dom_overlay(&cc.egui_ctx);
                    Ok(Box::new(MathExplorerApp::new(cc)))
                }),
            )
            .await;

        finish_wasm_startup(doc, window.as_ref(), &canvas, runner, start_res);
    });
}
