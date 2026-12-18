//! Segregated capability traits for [`super::InteractiveTool`].
//!
//! Splits the historical 66-method `InteractiveTool` monolith into a minimal
//! rendering trait (`<= 8` methods) plus seven focused optional capability traits
//! exposed through [`ToolCapabilities`] and [`ToolCapabilitiesMut`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{
    BranchControlAction, CalloutSpec, ChallengeEvaluation, CodeArtifact, DiagnosticReport,
    DivergenceSnapshot, ExportCapabilities, ExportTable, InteractionContext, RecoveryAction,
    ShaderDialect, ShaderExportFormat, ToolStateBounds,
};
use crate::async_sim::atlas::{AtlasTeleportEvent, RegimeCartographer};
use crate::audio::{AcousticSettings, SonificationFrame};
use eframe::egui;
use std::any::Any;
use std::sync::Arc;

/// Interactive pointer, brush, gesture, and keyboard event handlers for a tool canvas.
pub trait ToolInputTarget {
    /// Handles hover interaction on the tool canvas.
    fn on_hover(&mut self, _ctx: &InteractionContext) {}
    /// Handles drag interaction on the tool canvas.
    fn on_drag(&mut self, _ctx: &InteractionContext) {}
    /// Handles click interaction on the tool canvas.
    fn on_click(&mut self, _ctx: &InteractionContext) {}
    /// Handles spatial brush interaction on the tool canvas.
    fn on_brush(&mut self, _ctx: &InteractionContext) {}
    /// Handles pinch/pan gesture interaction on the tool canvas.
    fn on_gesture(&mut self, _ctx: &InteractionContext) {}
    /// Handles keyboard shortcut interaction on the tool canvas.
    fn on_keyboard(&mut self, _ctx: &InteractionContext) {}
    /// Returns the interactive canvas `Id` when this tool owns non-text canvas focus.
    fn focused_canvas_id(&self) -> Option<egui::Id> {
        None
    }
}

/// State serialization, URL sync, parameter validation, and numerical recovery hooks.
pub trait ToolPersistence {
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
    /// Reports active runtime solver divergence or worker fault state without JSON serialization.
    fn runtime_divergence_status(&self) -> Option<DiagnosticReport> {
        None
    }
    /// Applies a framework-dispatched recovery action directly on the tool, returning `true` when handled.
    fn apply_runtime_recovery(&mut self, _action: RecoveryAction) -> bool {
        false
    }
    /// Optional hook to serialize tool-specific parameters into a JSON string.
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
    fn try_load_state(&mut self, _state: &str) -> Result<(), crate::GuiError> {
        Err(crate::GuiError::from(
            "Preset state deserialization not supported".to_string(),
        ))
    }
    /// Fallibly restores parameter-only recovery state without clobbering pinned comparison overlays.
    fn try_load_recovery_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        self.state_bounds().validate_json(state)?;
        self.try_load_state(state)
    }
    /// Restores parameter-only recovery state without clobbering pinned comparison overlays.
    fn load_recovery_state(&mut self, state: &str) {
        let _ = self.try_load_recovery_state(state);
    }
    /// Optional hook to deserialize and restore tool-specific parameters from a JSON string.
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
}

/// 2D parameter-space regime atlas cartography and teleport hooks.
pub trait ToolAtlasProvider {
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
        0
    }
    /// Builds a zero-allocation [`RegimeCartographer`] for `axis_keys`.
    fn build_atlas_cartographer(
        &self,
        _axis_keys: (&'static str, &'static str),
    ) -> Option<Arc<dyn RegimeCartographer>> {
        None
    }
    /// Applies an interactive click or keyboard teleport event from the framework-hosted 2D atlas.
    fn apply_atlas_teleport(&mut self, _ev: AtlasTeleportEvent) {}
}

/// Inverse-problem challenge, observables, and guided callout hooks.
pub trait ToolChallengeHost {
    /// Named scalar observables exposed to the Challenge HUD and `crate::math_commons::ast` evaluator.
    fn observables(&self) -> Vec<(&'static str, f64)> {
        Vec::new()
    }
    /// Synchronizes declarative guided story or challenge callout pins onto the tool's plot.
    fn sync_callouts(&mut self, _callouts: &[CalloutSpec]) {}
    /// Activates or clears an inverse challenge contract (`None` exits challenge mode).
    fn apply_challenge(&mut self, _challenge_id: Option<&str>) -> Result<(), crate::GuiError> {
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

/// Dataset, table, figure, 3D mesh, code, and shader export hooks.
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
    fn export_shader_source(&self, _format: ShaderExportFormat) -> Result<String, crate::GuiError> {
        Err(crate::GuiError::from(
            "Standalone shader export is not supported".to_string(),
        ))
    }
    /// Optional hook to generate a standalone WebGPU `@compute` `.wgsl` shader kernel.
    fn export_compute_shader_wgsl(&self) -> Result<String, crate::GuiError> {
        Err(crate::GuiError::from(
            "WebGPU compute shader export is not supported".to_string(),
        ))
    }
    /// Optional hook to export multi-column tables and stride-bounded 2D matrices for CSV and JSON exports.
    fn export_tables(&self) -> Vec<ExportTable> {
        Vec::new()
    }
    /// Optional hook to export 2D tool datasets.
    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        Vec::new()
    }
    /// Context-aware hook to export 2D tool datasets, falling back to `egui::Context`-scoped captures.
    fn export_datasets_with_ctx(&self, ctx: &egui::Context) -> Vec<(String, Vec<[f64; 2]>)> {
        let datasets = self.export_datasets();
        if datasets.is_empty() {
            egui_plot::get_last_plot_datasets(ctx)
        } else {
            datasets
        }
    }
    /// Optional hook to export 3D world-coordinate `(X, Y, Z)` datasets.
    fn export_datasets_3d(&self) -> Vec<(String, Vec<[f64; 3]>)> {
        Vec::new()
    }
    /// Context-aware hook to export 3D world-coordinate datasets, falling back to `egui::Context`-scoped captures.
    fn export_datasets_3d_with_ctx(&self, ctx: &egui::Context) -> Vec<(String, Vec<[f64; 3]>)> {
        let datasets = self.export_datasets_3d();
        if datasets.is_empty() {
            plot_workbench::get_last_plot_datasets_3d(ctx)
        } else {
            datasets
        }
    }
    /// Optional hook to extract offscreen drawable plot primitives.
    fn export_plot_primitives(&self) -> Vec<egui_plot::ExportPrimitive> {
        Vec::new()
    }
    /// Context-aware hook to extract offscreen drawable plot primitives, falling back to `egui::Context`-scoped captures.
    fn export_plot_primitives_with_ctx(
        &self,
        ctx: &egui::Context,
    ) -> Vec<egui_plot::ExportPrimitive> {
        let primitives = self.export_plot_primitives();
        if primitives.is_empty() {
            plot_workbench::get_last_plot_primitives(ctx)
        } else {
            primitives
        }
    }
    /// Optional hook for texture-backed tools to expose their rendered 2D raster field.
    fn export_raster_image(&self) -> Option<egui::ColorImage> {
        None
    }
    /// Optional hook to provide custom figure export options.
    fn export_figure_options(&self) -> Option<plot_workbench::export::ExportOptions> {
        None
    }
    /// Optional cold-path hook to build a watertight 3D triangle mesh for `.stl`, `.ply`, and `.obj` exports.
    fn export_mesh_3d(&self) -> Option<Result<crate::oxidize_core::mesh::Mesh, crate::GuiError>> {
        None
    }
    /// Optional cold-path hook to build a per-vertex colored 3D mesh for `.ply` exports.
    fn export_colored_mesh_3d(
        &self,
    ) -> Option<Result<crate::oxidize_core::mesh::ColoredMesh, crate::GuiError>> {
        None
    }
    /// Optional cold-path hook to serialize an INRIA-standard 3D Gaussian Splatting binary `.ply` scene.
    fn export_splat_ply_3d(&self) -> Option<Result<Vec<u8>, crate::GuiError>> {
        None
    }
    /// Optional hook to emit a standalone GLSL fragment shader for the requested [`ShaderDialect`].
    fn export_glsl_shader(&self, _dialect: ShaderDialect) -> Result<String, crate::GuiError> {
        Err(crate::GuiError::from(
            "GLSL shader export is not supported".to_string(),
        ))
    }
}

/// Time-stepping, worker suspension, and counterfactual branching hooks.
pub trait ToolStepping {
    /// Advances simulation logic by one deterministic frame during GIF/audio sampling.
    fn step_simulation(&mut self) {}
    /// Suspends or resumes background simulation workers when this tool enters or leaves an active viewport.
    fn set_suspended(&mut self, _suspended: bool) {}
    /// Optional hook returning the active counterfactual divergence snapshot for `SimulationFramework`.
    fn counterfactual_snapshot(&self) -> Option<DivergenceSnapshot> {
        None
    }
    /// Optional hook applying a `CounterfactualBranchEngine` action.
    fn apply_counterfactual_action(&mut self, _action: BranchControlAction) -> bool {
        false
    }
    /// Optional override to sample custom multi-frame animation datasets for GIF export.
    fn sample_animation_frames(
        &mut self,
        _num_frames: usize,
    ) -> Vec<plot_workbench::export::DatasetFrame> {
        Vec::new()
    }
}

/// Live Web Audio sonification and `.wav` frame-sampling hooks.
pub trait ToolSonifier {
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
    /// Optional override to sample deterministic multi-step [`SonificationFrame`] trajectories.
    fn sample_sonification_frames(&mut self, _num_frames: usize) -> Vec<SonificationFrame> {
        Vec::new()
    }
}

/// Shared capability view returned by [`super::InteractiveTool::capabilities`].
#[derive(Default)]
pub struct ToolCapabilities<'a> {
    /// Optional canvas input handler capability.
    pub input: Option<&'a dyn ToolInputTarget>,
    /// Optional state persistence and recovery capability.
    pub persistence: Option<&'a dyn ToolPersistence>,
    /// Optional 2D regime atlas provider capability.
    pub atlas: Option<&'a dyn ToolAtlasProvider>,
    /// Optional inverse challenge and observables capability.
    pub challenge: Option<&'a dyn ToolChallengeHost>,
    /// Optional dataset, figure, mesh, and code export capability.
    pub exporter: Option<&'a dyn ToolExporter>,
    /// Optional deterministic stepping and counterfactual branching capability.
    pub stepping: Option<&'a dyn ToolStepping>,
    /// Optional audio sonification capability.
    pub sonifier: Option<&'a dyn ToolSonifier>,
    /// Optional type-erased reference for concrete tool inspection.
    pub any: Option<&'a dyn Any>,
}

/// Mutable capability provider returned by [`super::InteractiveTool::capabilities_mut`].
pub trait ToolCapabilitiesMut {
    /// Optional mutable canvas input handler capability.
    fn input_mut(&mut self) -> Option<&mut dyn ToolInputTarget> {
        None
    }
    /// Optional mutable state persistence and recovery capability.
    fn persistence_mut(&mut self) -> Option<&mut dyn ToolPersistence> {
        None
    }
    /// Optional mutable 2D regime atlas provider capability.
    fn atlas_mut(&mut self) -> Option<&mut dyn ToolAtlasProvider> {
        None
    }
    /// Optional mutable inverse challenge and observables capability.
    fn challenge_mut(&mut self) -> Option<&mut dyn ToolChallengeHost> {
        None
    }
    /// Optional mutable dataset, figure, mesh, and code export capability.
    fn exporter_mut(&mut self) -> Option<&mut dyn ToolExporter> {
        None
    }
    /// Optional mutable deterministic stepping and counterfactual branching capability.
    fn stepping_mut(&mut self) -> Option<&mut dyn ToolStepping> {
        None
    }
    /// Optional mutable audio sonification capability.
    fn sonifier_mut(&mut self) -> Option<&mut dyn ToolSonifier> {
        None
    }
    /// Optional mutable type-erased reference for concrete tool updates.
    fn any_mut(&mut self) -> Option<&mut dyn Any> {
        None
    }
}
