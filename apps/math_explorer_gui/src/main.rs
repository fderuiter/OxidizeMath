#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
#![doc = include_str!("../README.md")]

//! Thin `math_explorer_gui` desktop and WebAssembly binary entrypoint.

#[cfg(not(target_arch = "wasm32"))]
use math_explorer_gui::app::MathExplorerApp;
#[cfg(not(target_arch = "wasm32"))]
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
        Box::new(|cc| {
            cc.egui_ctx.options_mut(|o| o.screen_reader = false);
            Ok(Box::new(MathExplorerApp::new(cc)))
        }),
    )
}

#[cfg(target_arch = "wasm32")]
fn main() {
    math_explorer_gui::wasm_startup::run_wasm_app();
}
