#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
#![doc = include_str!("../README.md")]

#[cfg(all(
    feature = "ai",
    feature = "biology",
    feature = "cs",
    feature = "physics",
    feature = "quantum"
))]
pub mod volumetric_scene;
pub use gui_framework::{
    accessibility, app, async_sim, audio, camera, command_palette, csv_reader, framework, handoffs,
    macros, math_commons, oxidize_core, plot3d_viewport, presets, reflective_ui, sensitivity,
    starter_gallery, tab_metadata, telemetry, url_state, web_io, web_shell_contract, GuiError,
    ModalFrameContext, ModalLifecycle,
};
pub use gui_framework::{atlas_legend, theory_descriptions};
pub use oxidizemath::{
    self, diagnostics, engine_diffeq, engine_linalg, engine_opt, engine_pde, engine_spectral,
    engine_symbolic, scientific_metadata, verified_engine,
};

pub mod audio_mappings;
pub mod tabs;

/// Anchor function invoked by `math_explorer_gui` so linkers retain all `inventory::submit!`
/// registrations emitted by `gui_workbench_ai`.
///
/// # Examples
///
/// ```rust
/// gui_workbench_ai::register_workbench();
/// ```
#[inline]
pub fn register_workbench() {}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[global_allocator]
static TEST_ALLOCATOR: oxidizemath::verified_engine::allocator::VerifiedAllocator =
    oxidizemath::verified_engine::allocator::VerifiedAllocator;

#[cfg(test)]
pub use gui_framework::test_isolation;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub use gui_framework::test_rasterizer;
