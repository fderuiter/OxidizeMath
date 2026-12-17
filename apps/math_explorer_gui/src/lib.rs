#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
#![doc = include_str!("../README.md")]

//! Thin application shell for Math Explorer collecting domain tabs registered via [`inventory`]
//! across the six `gui_workbench_*` crates atop [`gui_framework`].

/// Precomputed `traceability_manifest.json` emitted by `math_explorer_gui/build.rs`.
#[cfg(not(target_arch = "wasm32"))]
pub const TRACEABILITY_MANIFEST_JSON: &str =
    include_str!(concat!(env!("OUT_DIR"), "/traceability_manifest.json"));

#[cfg(not(target_arch = "wasm32"))]
const OXIDIZE_GUI_ENABLED_FEATURES_CSV: &str = match option_env!("OXIDIZE_GUI_ENABLED_FEATURES") {
    Some(csv) => csv,
    None => "",
};

#[cfg(not(target_arch = "wasm32"))]
inventory::submit! {
    gui_framework::tabs::traceability::web_snapshot::TraceabilityManifestProvider {
        json: TRACEABILITY_MANIFEST_JSON,
        enabled_features_csv: OXIDIZE_GUI_ENABLED_FEATURES_CSV,
    }
}

pub(crate) mod paper_coverage_table {
    include!(concat!(env!("OUT_DIR"), "/paper_coverage_table.rs"));
}

inventory::submit! {
    gui_framework::framework::theory_links::PaperCoverageProvider {
        entries: paper_coverage_table::PAPER_COVERAGE_TABLE,
    }
}

pub use gui_framework::{
    accessibility, async_sim, audio, camera, csv_reader, framework, handoffs, macros, math_commons,
    oxidize_core, plot3d_viewport, presets, reflective_ui, sensitivity, starter_gallery,
    tab_metadata, telemetry, url_state, web_io, web_shell_contract, GuiError, ModalFrameContext,
    ModalLifecycle,
};
#[cfg(all(
    feature = "ai",
    feature = "biology",
    feature = "cs",
    feature = "physics",
    feature = "quantum"
))]
pub use gui_workbench_ai::volumetric_scene;
pub use oxidizemath::{
    self, diagnostics, engine_diffeq, engine_linalg, engine_opt, engine_pde, engine_spectral,
    engine_symbolic, scientific_metadata, verified_engine,
};

/// Undocumented a module.
pub mod app;
/// Undocumented a module.
pub mod command_palette;
/// Tab registration and workbench linking entrypoint.
///
/// # Examples
///
/// ```rust
/// math_explorer_gui::tabs::link_workbenches();
/// ```
pub mod tabs;
pub mod wasm_startup;
#[cfg(target_arch = "wasm32")]
pub(crate) use wasm_startup::{
    bind_fallback_reload_listener, handle_webgl_failure, is_error_boundary_active,
};
pub(crate) use wasm_startup::{
    is_safe_mode_quarantine_active, notify_first_interactive_frame_rendered,
};
#[cfg(target_arch = "wasm32")]
pub mod web_runner;
#[cfg(target_arch = "wasm32")]
pub mod webgl_recovery;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[global_allocator]
static TEST_ALLOC: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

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
#[cfg(all(
    test,
    feature = "pure_math",
    feature = "applied",
    feature = "economics",
    feature = "finance",
    feature = "medicine"
))]
mod paradox_atlas_and_challenge_tests;
#[cfg(test)]
mod plot_chrome_tests;
#[cfg(test)]
mod reflective_ui_slider_tests;
#[cfg(test)]
mod shell_tests;
#[cfg(all(
    test,
    feature = "actuarial",
    feature = "ai",
    feature = "analytics",
    feature = "applied",
    feature = "biology",
    feature = "climate",
    feature = "cs",
    feature = "economics",
    feature = "engineering",
    feature = "epidemiology",
    feature = "finance",
    feature = "medical_physics",
    feature = "medicine",
    feature = "or",
    feature = "physics",
    feature = "pure_math",
    feature = "quantum"
))]
mod tests;
#[cfg(test)]
mod walkthrough_tool_tests;

#[cfg(test)]
#[allow(unused_imports)]
pub(crate) use gui_framework::test_alloc;
#[cfg(test)]
pub(crate) use gui_framework::test_isolation;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) use gui_framework::test_rasterizer;
