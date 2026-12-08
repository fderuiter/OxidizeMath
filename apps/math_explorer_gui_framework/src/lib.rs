#![doc = include_str!("../README.md")]

pub use egui_plot::{ModalFrameContext, ModalLifecycle};
pub use oxidizemath::diagnostics;
pub use oxidizemath::engine_linalg::nalgebra;
pub use oxidizemath::engine_symbolic;
pub use oxidizemath::scientific_metadata;
pub use oxidizemath::verified_engine;

/// WCAG 2.2 AA accessibility announcements, live regions, and screen-reader bridge.
pub mod accessibility;
/// Application theme palettes, viewport layout, and shared cross-tool simulation bus.
pub mod app;
/// Asynchronous simulation workers, unified models, snapshot history, and parameter atlases.
pub mod async_sim;
/// Real-time sonification engine, WebAudio/native audio sinks, and sonification mappings.
pub mod audio;
/// Interactive 3D orbital camera, projection matrices, and scene rendering helpers.
pub mod camera;
/// Fuzzy scoring and domain title formatting utilities for the command palette.
pub mod command_palette;
/// Bounded CSV and TSV tabular data parser for client-side scientific imports.
pub mod csv_parser;
/// Core `InteractiveTool` trait, capability subtraits, `SimulationFramework`, and export widgets.
pub mod framework;
/// Declarative macros for theory descriptions, atlas legends, and default tool capabilities.
pub mod macros;
/// Reusable 3D viewport plot chrome, axis projection, and camera interaction widgets.
pub mod plot3d_viewport;
/// Saved simulation preset serialization, import/export, and preset gallery helpers.
pub mod presets;
/// Reflective parameter sliders, sweep controls, and WCAG-accessible settings popovers.
pub mod reflective_ui;
/// Local parameter sensitivity analysis and progressive evaluation widgets.
pub mod sensitivity;
/// Curated starter preset gallery metadata and filtering helpers.
pub mod starter_gallery;
/// Static tab and tool metadata descriptors for navigation and command palette discovery.
pub mod tab_metadata;
/// Federated `ExplorerTab` trait and `TabDescriptor` inventory registry.
pub mod tabs;
/// Structured diagnostic telemetry emission and thread-isolated event polling.
pub mod telemetry;
/// URL hash codec, browser history bridge, and privacy-preserving workspace state sync.
pub mod url_state;
/// Cross-platform desktop/WASM file dialogs, `FileDialogChannel`, and download helpers.
///
/// # Example
///
/// ```rust
/// use math_explorer_gui_framework::FileDialogChannel;
///
/// let channel: FileDialogChannel<String> = FileDialogChannel::default();
/// assert!(!channel.is_pending());
/// ```
pub mod web_io;
/// Shared DOM element IDs and web shell contract constants for WASM startup.
pub mod web_shell_contract;

pub use app::{
    contrast_ratio, paint_focus_outline, AcademicDomain, ComparisonSyncConfig, SemanticPalette,
    SharedSimulationBus, ThemeMode, ViewportLayout, DARK_PALETTE, HIGH_CONTRAST_PALETTE,
    LIGHT_PALETTE,
};
pub use web_io::FileDialogChannel;

#[cfg(test)]
pub(crate) mod test_alloc;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[global_allocator]
static TEST_ALLOCATOR: test_alloc::CountingVerifiedAllocator =
    test_alloc::CountingVerifiedAllocator;

#[cfg(test)]
pub(crate) static VERIFIED_ALLOC_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());
