//! Core [`InteractiveTool`] rendering trait (<= 8 methods) and 7 opt-in capability subtraits.
//!
//! Decomposing the former 64-method monolithic trait into a minimal rendering core plus
//! focused capability subtraits (`ToolInputTarget`, `ToolPersistence`, `ToolAtlasProvider`,
//! `ToolChallengeHost`, `ToolExporter`, `ToolStepping`, `ToolSonifier`) enables tools to
//! implement only the capabilities they support and lets framework tests run against
//! lightweight mock fixtures without pulling in domain crates.

use crate::async_sim::atlas::{AtlasTeleportEvent, RegimeCartographer};
use crate::audio::{AcousticSettings, SonificationFrame};
use crate::framework::{
    audio_sync, export_figure, export_persistence, pane_scope, BranchControlAction, CalloutSpec,
    ChallengeEvaluation, CodeArtifact, DivergenceSnapshot, ExportCapabilities, ExportTable,
    InteractionContext, ShaderDialect, ShaderExportFormat, ToolStateBounds,
};
use crate::scientific_metadata::theory::TheoryDescribable;
use eframe::egui;

/// Pointer, brush, gesture, keyboard, and canvas-focus capability for an [`InteractiveTool`].
pub trait ToolInputTarget {
    /// Handles pointer hover events over the tool canvas.
    fn on_hover(&mut self, _ctx: &InteractionContext) {}
    /// Handles pointer drag events over the tool canvas.
    fn on_drag(&mut self, _ctx: &InteractionContext) {}
    /// Handles pointer click events over the tool canvas.
    fn on_click(&mut self, _ctx: &InteractionContext) {}
    /// Handles spatial/raster brush strokes over the tool canvas.
    fn on_brush(&mut self, _ctx: &InteractionContext) {}
    /// Handles multi-touch or trackpad gesture events.
    fn on_gesture(&mut self, _ctx: &InteractionContext) {}
    /// Handles keyboard input events when the tool canvas has focus.
    fn on_keyboard(&mut self, _ctx: &InteractionContext) {}
    /// Returns the interactive canvas `Id` when this tool owns non-text canvas focus.
    fn focused_canvas_id(&self) -> Option<egui::Id> {
        None
    }
}

/// State revision, serialization, recovery, clamping, and URL/preset persistence capability.
pub trait ToolPersistence {
    /// Domain category of the tool (e.g. `"analysis"`, `"biology"`, `"game_theory"`).
    fn domain(&self) -> &'static str {
        ""
    }
    /// Revision counter for persisted tool state (`0` falls back to framework UI revision tracking).
    fn state_revision(&self) -> u64 {
        0
    }
    /// Parameter-only revision counter for live URL synchronization (defaults to [`Self::state_revision`]).
    fn url_state_revision(&self) -> u64 {
        self.state_revision()
    }
    /// Direct numeric parameter finiteness hook without JSON serialization.
    fn has_finite_parameters(&self) -> bool {
        true
    }
    /// Optional hook to serialize tool-specific parameters into a String (e.g. JSON).
    fn save_state(&self) -> Option<String> {
        None
    }
    /// Lightweight parameter-only snapshot hook used by `cache_valid_snapshot`.
    fn save_recovery_state(&self) -> Option<String> {
        self.save_state()
    }
    /// Parameter-only state serialization hook for URL sharing (omits trace histories).
    fn save_url_state(&self) -> Option<String> {
        self.save_recovery_state()
    }
    /// Parameter-only URL preset export hook, delegating to [`Self::save_url_state`] by default.
    fn export_url_state(&self) -> Option<String> {
        self.save_url_state()
    }
    /// Structural and byte-size budget enforced before JSON state deserialization.
    fn state_bounds(&self) -> ToolStateBounds {
        ToolStateBounds::DEFAULT
    }
    /// Fallibly deserializes and restores tool-specific parameters from a JSON state string.
    fn try_load_state(&mut self, _state: &str) -> Result<(), String> {
        Err("Preset state deserialization not supported for this tool".to_string())
    }
    /// Fallibly restores parameter-only recovery state without clobbering pinned comparison overlays.
    fn try_load_recovery_state(&mut self, state: &str) -> Result<(), String> {
        self.state_bounds().validate_json(state)?;
        self.try_load_state(state)
    }
    /// Restores parameter-only recovery state without clobbering pinned comparison overlays.
    fn load_recovery_state(&mut self, state: &str) {
        let _ = self.try_load_recovery_state(state);
    }
    /// Optional hook to deserialize and restore tool-specific parameters from a String.
    fn load_state(&mut self, state: &str) {
        if self.state_bounds().validate_json(state).is_err() {
            return;
        }
        let _ = self.try_load_state(state);
    }
    /// Optional hook to clamp unstable parameters to safe bounds, returning `true` if handled.
    fn clamp_parameters(&mut self) -> bool {
        false
    }
    /// Serializes active parameter preset state to a formatted JSON string with metadata envelope.
    fn export_preset_json(&self) -> Result<String, String> {
        export_persistence::export_tool_preset_json(self)
    }
    /// Parses and validates a JSON preset string against this tool's domain, applying configuration if valid.
    fn import_preset_json(&mut self, json_str: &str) -> Result<(), String> {
        export_persistence::import_tool_preset_json(self, json_str)
    }
}

/// 2D parameter atlas regime-cartography and teleportation capability.
pub trait ToolAtlasProvider: ToolPersistence {
    /// Candidate `(x_key, y_key)` parameter pairs for the framework-hosted 2D parameter atlas.
    fn atlas_axis_pairs(&self) -> &'static [(&'static str, &'static str)] {
        &[]
    }
    /// Current `(x_val, y_val)` coordinates of the tool on the selected `axis_keys` plane.
    fn active_atlas_coords(&self, _axis_keys: (&'static str, &'static str)) -> (f64, f64) {
        (0.0, 0.0)
    }
    /// Hashable signature of non-axis context parameters that invalidate cached atlas slices.
    fn atlas_context_signature(&self, _axis_keys: (&'static str, &'static str)) -> u64 {
        self.state_revision()
    }
    /// Builds a zero-allocation [`RegimeCartographer`] for `axis_keys`.
    fn build_atlas_cartographer(
        &self,
        _axis_keys: (&'static str, &'static str),
    ) -> Option<std::sync::Arc<dyn RegimeCartographer>> {
        None
    }
    /// Applies an interactive click or keyboard teleport event from the framework-hosted 2D atlas.
    fn apply_atlas_teleport(&mut self, _ev: AtlasTeleportEvent) {}
}

/// Guided story callout, observable readout, and inverse challenge evaluation capability.
pub trait ToolChallengeHost {
    /// Named scalar observables exposed to the Challenge HUD and `math_commons::ast` evaluator.
    fn observables(&self) -> Vec<(&'static str, f64)> {
        Vec::new()
    }
    /// Synchronizes declarative guided story or challenge callout pins onto the tool's plot.
    fn sync_callouts(&mut self, _callouts: &[CalloutSpec]) {}
    /// Activates or clears an inverse challenge contract (`None` exits challenge mode).
    fn apply_challenge(&mut self, _challenge_id: Option<&str>) -> Result<(), String> {
        Ok(())
    }
    /// Returns the canonical ID of the active challenge on this tool, if any.
    fn active_challenge_id(&self) -> Option<&'static str> {
        None
    }
    /// Evaluates live `0..=100` score and pass/residual status for the active inverse challenge.
    fn evaluate_challenge(&self) -> Option<ChallengeEvaluation> {
        None
    }
}

/// Dataset, table, figure, code, shader, raster, and 3D mesh export capability.
pub trait ToolExporter {
    /// Declares which dataset, figure, and code export formats this tool supports.
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot()
    }
    /// Optional cold-path hook returning calibrated LaTeX, Rust, and Python code artifacts.
    fn export_code_artifact(&self) -> Option<CodeArtifact> {
        None
    }
    /// Optional hook to generate standalone `.wgsl` or `.glsl` fragment shader source code.
    fn export_shader_source(&self, _format: ShaderExportFormat) -> Result<String, String> {
        Err("Standalone shader export is not supported for this tool".to_string())
    }
    /// Optional hook to generate a standalone WebGPU `@compute` `.wgsl` shader kernel.
    fn export_compute_shader_wgsl(&self) -> Result<String, String> {
        Err("WebGPU compute shader export is not supported for this tool".to_string())
    }
    /// Optional hook to export multi-column tables and stride-bounded 2D matrices for CSV and JSON exports.
    fn export_tables(&self) -> Vec<ExportTable> {
        Vec::new()
    }
    /// Optional hook to export tool datasets.
    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        egui_plot::get_last_plot_datasets()
    }
    /// Optional hook to export 3D world-coordinate `(X, Y, Z)` datasets.
    fn export_datasets_3d(&self) -> Vec<(String, Vec<[f64; 3]>)> {
        egui_plot::get_last_plot_datasets_3d()
    }
    /// Optional hook to extract offscreen drawable plot primitives (`Bar`, `Arrow`, `BoxElem`, `Polyline`, `Points`).
    fn export_plot_primitives(&self) -> Vec<egui_plot::ExportPrimitive> {
        egui_plot::get_last_plot_primitives()
    }
    /// Optional hook for texture-backed tools to expose their rendered 2D raster field for PNG, SVG, and GIF exports.
    fn export_raster_image(&self) -> Option<egui::ColorImage> {
        None
    }
    /// Optional hook to provide custom figure export options.
    fn export_figure_options(&self) -> Option<egui_plot::export::ExportOptions> {
        None
    }
    /// Optional cold-path hook to build a watertight 3D triangle [`oxidize_core::mesh::Mesh`] for `.stl`, `.ply`, and `.obj` exports.
    fn export_mesh_3d(&self) -> Option<Result<oxidize_core::mesh::Mesh, String>> {
        None
    }
    /// Optional cold-path hook to build a per-vertex colored 3D [`oxidize_core::mesh::ColoredMesh`] for `.ply` exports.
    fn export_colored_mesh_3d(&self) -> Option<Result<oxidize_core::mesh::ColoredMesh, String>> {
        None
    }
    /// Optional cold-path hook to serialize an INRIA-standard 3D Gaussian Splatting binary `.ply` scene.
    fn export_splat_ply_3d(&self) -> Option<Result<Vec<u8>, String>> {
        None
    }
    /// Optional hook to emit a standalone GLSL fragment shader for the requested [`ShaderDialect`].
    fn export_glsl_shader(&self, _dialect: ShaderDialect) -> Result<String, String> {
        Err("GLSL shader export is not supported for this tool".to_string())
    }
}

/// Simulation time-stepping, viewport suspension, counterfactual branching, and animation sampling capability.
pub trait ToolStepping: ToolExporter {
    /// Optional hook to step simulation logic during frame sampling for GIF animation export.
    fn step_simulation(&mut self) {}
    /// Suspends or resumes background simulation workers when this tool enters or leaves an active viewport.
    fn set_suspended(&mut self, _suspended: bool) {}
    /// Optional hook returning the active counterfactual divergence snapshot for `SimulationFramework`.
    fn counterfactual_snapshot(&self) -> Option<DivergenceSnapshot> {
        None
    }
    /// Optional hook applying a `CounterfactualBranchEngine` action (`Fork`, `Swap`, `Clear`, `SetPerturbation`).
    fn apply_counterfactual_action(&mut self, _action: BranchControlAction) -> bool {
        false
    }
    /// Optional hook to sample multi-frame animation datasets for GIF export.
    fn sample_animation_frames(
        &mut self,
        num_frames: usize,
    ) -> Vec<egui_plot::export::DatasetFrame> {
        export_figure::sample_tool_animation_frames(self, num_frames)
    }
}

/// Real-time acoustic sonification and deterministic `.wav` trajectory sampling capability.
pub trait ToolSonifier: ToolStepping {
    /// Optional hook emitting a zero-allocation [`SonificationFrame`] for live Web Audio and `.wav` export.
    fn sonification_frame(&self) -> Option<SonificationFrame> {
        None
    }
    /// Returns persisted non-mute [`AcousticSettings`] for presets and share URLs.
    fn acoustic_settings(&self) -> AcousticSettings {
        AcousticSettings::default()
    }
    /// Applies persisted non-mute [`AcousticSettings`] without unmuting playback.
    fn set_acoustic_settings(&mut self, _settings: AcousticSettings) {}
    /// Samples deterministic multi-step [`SonificationFrame`] trajectories for 16-bit `.wav` export.
    fn sample_sonification_frames(&mut self, num_frames: usize) -> Vec<SonificationFrame> {
        audio_sync::sample_tool_sonification_frames(self, num_frames)
    }
}

/// Minimal core rendering trait for interactive simulation tools (8 methods), composed with
/// the 7 opt-in capability subtraits.
pub trait InteractiveTool:
    ToolInputTarget
    + ToolPersistence
    + ToolAtlasProvider
    + ToolChallengeHost
    + ToolExporter
    + ToolStepping
    + ToolSonifier
{
    /// Static human-readable display name for this tool.
    fn name(&self) -> &'static str;

    /// Provides theoretical context and parameter constraints for the Theory Portal.
    fn theory(&self) -> &dyn TheoryDescribable;

    /// Shows the tool at the root `egui::Context` level by delegating to [`Self::show_inside`].
    fn show(&mut self, ctx: &egui::Context) {
        pane_scope::render_default_tool_root(self, ctx);
    }

    /// Shows the tool inside a scoped parent `egui::Ui` (supporting multi-pane layouts on a single root `Context`).
    fn show_inside(&mut self, ui: &mut egui::Ui) {
        pane_scope::render_default_tool_inside(self, ui);
    }

    /// Optional UI rendering for the tool's specific side-panel controls.
    fn show_ui(&mut self, _ui: &mut egui::Ui) {}

    /// Optional context-based drawing on the interactive canvas.
    fn draw(&mut self, _ui: &mut egui::Ui, _response: &egui::Response, _painter: &egui::Painter) {}

    /// Returns a type-erased reference for concrete tool state inspection.
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }

    /// Returns a mutable type-erased reference for concrete tool state updates (e.g. cross-tab handoffs).
    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        None
    }
}
