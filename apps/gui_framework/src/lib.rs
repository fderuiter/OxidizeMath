#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
#![doc = include_str!("../README.md")]

pub use oxidizemath;
pub use oxidizemath::{
    diagnostics, engine_diffeq, engine_linalg, engine_opt, engine_pde, engine_spectral,
    engine_symbolic, math_memory, math_rng, math_scalars, scientific_metadata, verified_engine,
};

/// Re-exported `math_commons` submodules routed through [`oxidizemath`].
pub mod math_commons {
    pub use oxidizemath::{
        ast, constants, geometry, math_kernel, poi, primitives, registry, series, stochastic,
        wigner,
    };
}

/// Re-exported `oxidize_core` submodules routed through [`oxidizemath`].
///
/// # Examples
///
/// ```rust
/// let err = gui_framework::GuiError::validation("out of bounds");
/// assert_eq!(err.as_str(), "out of bounds");
/// ```
pub mod oxidize_core {
    pub use oxidizemath::{boundary, export, mesh, rng};
}

/// Typed error enum for GUI framework and workbench fallible operations.
pub mod error;
pub use error::GuiError;

#[allow(missing_docs)]
pub mod accessibility;
#[allow(missing_docs)]
pub mod app;
#[allow(missing_docs)]
pub mod async_sim;
pub mod audio;
#[allow(missing_docs)]
pub mod camera;
#[allow(missing_docs)]
pub mod command_palette;
pub mod csv_reader;
#[allow(missing_docs)]
pub mod framework;
pub mod handoffs;
#[macro_use]
pub mod macros;
pub mod plot3d_viewport;
pub mod presets;
/// Reflective parameter UI widgets and accessible slider controls.
pub mod reflective_ui;
#[allow(missing_docs)]
pub mod sensitivity;
pub mod starter_gallery;
pub mod tab_metadata;
pub mod tabs;
pub mod telemetry;
pub mod url_state;
#[cfg(all(
    feature = "ai",
    feature = "biology",
    feature = "cs",
    feature = "physics"
))]
pub mod volumetric_scene;
pub mod web_io;
pub mod web_shell_contract;

pub use egui_plot::{ModalFrameContext, ModalLifecycle};

#[cfg(any(test, feature = "test-support"))]
/// Build-time generated shell and traceability artifacts from `gui_framework/build.rs`.
pub mod build_artifacts;
#[cfg(any(test, feature = "test-support"))]
/// Test allocation tracking helpers for GUI verification.
pub mod test_alloc;
#[cfg(all(test, not(target_arch = "wasm32")))]
#[global_allocator]
static TEST_ALLOCATOR: test_alloc::CountingVerifiedAllocator =
    test_alloc::CountingVerifiedAllocator;
#[cfg(any(test, feature = "test-support"))]
/// Test isolation helpers for headless GUI unit tests.
pub mod test_isolation;
#[cfg(all(any(test, feature = "test-support"), not(target_arch = "wasm32")))]
pub mod test_rasterizer;
