//! Blanket extension trait [`InteractiveToolExt`] forwarding ergonomic capability calls
//! on any [`super::InteractiveTool`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::capabilities::{
    ToolAtlasProvider, ToolCapabilitiesMut, ToolChallengeHost, ToolExporter, ToolPersistence,
    ToolSonifier, ToolStepping,
};
use super::{
    audio_sync, export_figure, export_persistence, pane_scope, BranchControlAction, CalloutSpec,
    ChallengeEvaluation, CodeArtifact, DiagnosticReport, DivergenceSnapshot, ExportCapabilities,
    ExportTable, InteractionContext, InteractiveTool, RecoveryAction, ShaderDialect,
    ShaderExportFormat, ToolStateBounds,
};
use crate::async_sim::atlas::{AtlasTeleportEvent, RegimeCartographer};
use crate::audio::{AcousticSettings, SonificationFrame};
use eframe::egui;
use std::any::Any;
use std::sync::Arc;

/// Blanket extension trait forwarding ergonomic capability calls on any [`InteractiveTool`].
pub trait InteractiveToolExt: InteractiveTool {
    /// Forwards `show` through the active capability provider.
    fn show(&mut self, ctx: &egui::Context) {
        pane_scope::render_default_tool_root(self, ctx);
    }

    /// Forwards `on_hover` through the active capability provider.
    fn on_hover(&mut self, ctx: &InteractionContext) {
        let _ = self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::input_mut)
            .map(|t| t.on_hover(ctx));
    }
    /// Forwards `on_drag` through the active capability provider.
    fn on_drag(&mut self, ctx: &InteractionContext) {
        let _ = self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::input_mut)
            .map(|t| t.on_drag(ctx));
    }
    /// Forwards `on_click` through the active capability provider.
    fn on_click(&mut self, ctx: &InteractionContext) {
        let _ = self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::input_mut)
            .map(|t| t.on_click(ctx));
    }
    /// Forwards `on_brush` through the active capability provider.
    fn on_brush(&mut self, ctx: &InteractionContext) {
        let _ = self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::input_mut)
            .map(|t| t.on_brush(ctx));
    }
    /// Forwards `on_gesture` through the active capability provider.
    fn on_gesture(&mut self, ctx: &InteractionContext) {
        if let Some(t) = self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::input_mut)
        {
            t.on_gesture(ctx);
        }
    }
    /// Forwards `on_keyboard` through the active capability provider.
    fn on_keyboard(&mut self, ctx: &InteractionContext) {
        if let Some(t) = self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::input_mut)
        {
            t.on_keyboard(ctx);
        }
    }
    /// Forwards `focused_canvas_id` through the active capability provider.
    fn focused_canvas_id(&self) -> Option<egui::Id> {
        self.capabilities()
            .input
            .and_then(|t| t.focused_canvas_id())
    }

    /// Forwards `state_revision` through the active capability provider.
    fn state_revision(&self) -> u64 {
        self.capabilities()
            .persistence
            .map_or(0, ToolPersistence::state_revision)
    }
    /// Forwards `url_state_revision` through the active capability provider.
    fn url_state_revision(&self) -> u64 {
        self.capabilities()
            .persistence
            .map_or(0, ToolPersistence::url_state_revision)
    }
    /// Forwards `has_finite_parameters` through the active capability provider.
    fn has_finite_parameters(&self) -> bool {
        self.capabilities()
            .persistence
            .is_none_or(ToolPersistence::has_finite_parameters)
    }
    /// Forwards `runtime_divergence_status` through the active capability provider.
    fn runtime_divergence_status(&self) -> Option<DiagnosticReport> {
        self.capabilities()
            .persistence
            .and_then(ToolPersistence::runtime_divergence_status)
    }
    /// Forwards `apply_runtime_recovery` through the active capability provider.
    fn apply_runtime_recovery(&mut self, action: RecoveryAction) -> bool {
        self.capabilities_mut()
            .and_then(ToolCapabilitiesMut::persistence_mut)
            .is_some_and(|p| p.apply_runtime_recovery(action))
    }
    /// Forwards `save_state` through the active capability provider.
    fn save_state(&self) -> Option<String> {
        self.capabilities()
            .persistence
            .and_then(ToolPersistence::save_state)
    }
    /// Forwards `save_recovery_state` through the active capability provider.
    fn save_recovery_state(&self) -> Option<String> {
        self.capabilities()
            .persistence
            .and_then(ToolPersistence::save_recovery_state)
    }
    /// Forwards `save_url_state` through the active capability provider.
    fn save_url_state(&self) -> Option<String> {
        self.capabilities()
            .persistence
            .and_then(ToolPersistence::save_url_state)
    }
    /// Forwards `export_url_state` through the active capability provider.
    fn export_url_state(&self) -> Option<String> {
        self.capabilities()
            .persistence
            .and_then(ToolPersistence::export_url_state)
    }
    /// Forwards `state_bounds` through the active capability provider.
    fn state_bounds(&self) -> ToolStateBounds {
        self.capabilities()
            .persistence
            .map_or(ToolStateBounds::DEFAULT, ToolPersistence::state_bounds)
    }
    /// Forwards `try_load_state` through the active capability provider.
    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        let name = self.name();
        match self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::persistence_mut)
        {
            Some(p) => p.try_load_state(state),
            None => Err(crate::GuiError::from(format!(
                "Preset state deserialization not supported for {name}"
            ))),
        }
    }
    /// Forwards `try_load_recovery_state` through the active capability provider.
    fn try_load_recovery_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        let name = self.name();
        match self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::persistence_mut)
        {
            Some(p) => p.try_load_recovery_state(state),
            None => Err(crate::GuiError::from(format!(
                "Preset state deserialization not supported for {name}"
            ))),
        }
    }
    /// Forwards `load_recovery_state` through the active capability provider.
    fn load_recovery_state(&mut self, state: &str) {
        if let Some(p) = self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::persistence_mut)
        {
            p.load_recovery_state(state);
        }
    }
    /// Forwards `load_state` through the active capability provider.
    fn load_state(&mut self, state: &str) {
        if let Some(p) = self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::persistence_mut)
        {
            p.load_state(state);
        }
    }
    /// Forwards `clamp_parameters` through the active capability provider.
    fn clamp_parameters(&mut self) -> bool {
        self.capabilities_mut()
            .and_then(ToolCapabilitiesMut::persistence_mut)
            .is_some_and(ToolPersistence::clamp_parameters)
    }

    /// Forwards `atlas_axis_pairs` through the active capability provider.
    fn atlas_axis_pairs(&self) -> &'static [(&'static str, &'static str)] {
        self.capabilities()
            .atlas
            .map_or(&[], ToolAtlasProvider::atlas_axis_pairs)
    }
    /// Forwards `active_atlas_coords` through the active capability provider.
    fn active_atlas_coords(&self, axis_keys: (&'static str, &'static str)) -> (f64, f64) {
        self.capabilities()
            .atlas
            .map_or((0.0, 0.0), |a| a.active_atlas_coords(axis_keys))
    }
    /// Forwards `atlas_context_signature` through the active capability provider.
    fn atlas_context_signature(&self, axis_keys: (&'static str, &'static str)) -> u64 {
        let sig = self
            .capabilities()
            .atlas
            .map_or(0, |a| a.atlas_context_signature(axis_keys));
        if sig == 0 {
            self.state_revision()
        } else {
            sig
        }
    }
    /// Forwards `build_atlas_cartographer` through the active capability provider.
    fn build_atlas_cartographer(
        &self,
        axis_keys: (&'static str, &'static str),
    ) -> Option<Arc<dyn RegimeCartographer>> {
        self.capabilities()
            .atlas
            .and_then(|a| a.build_atlas_cartographer(axis_keys))
    }
    /// Forwards `apply_atlas_teleport` through the active capability provider.
    fn apply_atlas_teleport(&mut self, ev: AtlasTeleportEvent) {
        if let Some(a) = self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::atlas_mut)
        {
            a.apply_atlas_teleport(ev);
        }
    }

    /// Forwards `observables` through the active capability provider.
    fn observables(&self) -> Vec<(&'static str, f64)> {
        self.capabilities()
            .challenge
            .map_or_else(Vec::new, ToolChallengeHost::observables)
    }
    /// Forwards `sync_callouts` through the active capability provider.
    fn sync_callouts(&mut self, callouts: &[CalloutSpec]) {
        if let Some(c) = self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::challenge_mut)
        {
            c.sync_callouts(callouts);
        }
    }
    /// Forwards `apply_challenge` through the active capability provider.
    fn apply_challenge(&mut self, challenge_id: Option<&str>) -> Result<(), crate::GuiError> {
        match self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::challenge_mut)
        {
            Some(c) => c.apply_challenge(challenge_id),
            None => Ok(()),
        }
    }
    /// Forwards `active_challenge_id` through the active capability provider.
    fn active_challenge_id(&self) -> Option<&'static str> {
        self.capabilities()
            .challenge
            .and_then(ToolChallengeHost::active_challenge_id)
    }
    /// Forwards `evaluate_challenge` through the active capability provider.
    fn evaluate_challenge(&self) -> Option<ChallengeEvaluation> {
        self.capabilities()
            .challenge
            .and_then(ToolChallengeHost::evaluate_challenge)
    }

    /// Forwards `export_preset_json` through the active capability provider.
    fn export_preset_json(&self) -> Result<String, crate::GuiError> {
        export_persistence::export_tool_preset_json(self)
    }
    /// Forwards `import_preset_json` through the active capability provider.
    fn import_preset_json(&mut self, json_str: &str) -> Result<(), crate::GuiError> {
        export_persistence::import_tool_preset_json(self, json_str)
    }
    /// Forwards `export_capabilities` through the active capability provider.
    fn export_capabilities(&self) -> ExportCapabilities {
        self.capabilities()
            .exporter
            .map_or_else(ExportCapabilities::plot, ToolExporter::export_capabilities)
    }
    /// Forwards `export_code_artifact` through the active capability provider.
    fn export_code_artifact(&self) -> Option<CodeArtifact> {
        self.capabilities()
            .exporter
            .and_then(ToolExporter::export_code_artifact)
    }
    /// Forwards `export_shader_source` through the active capability provider.
    fn export_shader_source(&self, format: ShaderExportFormat) -> Result<String, crate::GuiError> {
        let name = self.name();
        match self.capabilities().exporter {
            Some(e) => e.export_shader_source(format),
            None => Err(crate::GuiError::from(format!(
                "Standalone shader export is not supported for {name}"
            ))),
        }
    }
    /// Forwards `export_compute_shader_wgsl` through the active capability provider.
    fn export_compute_shader_wgsl(&self) -> Result<String, crate::GuiError> {
        let name = self.name();
        match self.capabilities().exporter {
            Some(e) => e.export_compute_shader_wgsl(),
            None => Err(crate::GuiError::from(format!(
                "WebGPU compute shader export is not supported for {name}"
            ))),
        }
    }
    /// Forwards `export_tables` through the active capability provider.
    fn export_tables(&self) -> Vec<ExportTable> {
        self.capabilities()
            .exporter
            .map_or_else(Vec::new, ToolExporter::export_tables)
    }
    /// Forwards `export_datasets` through the active capability provider.
    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        self.capabilities()
            .exporter
            .map_or_else(Vec::new, ToolExporter::export_datasets)
    }
    /// Forwards `export_datasets_with_ctx` through the active capability provider.
    fn export_datasets_with_ctx(&self, ctx: &egui::Context) -> Vec<(String, Vec<[f64; 2]>)> {
        let Some(e) = self.capabilities().exporter else {
            return egui_plot::get_last_plot_datasets(ctx);
        };
        e.export_datasets_with_ctx(ctx)
    }
    /// Forwards `export_datasets_3d` through the active capability provider.
    fn export_datasets_3d(&self) -> Vec<(String, Vec<[f64; 3]>)> {
        self.capabilities()
            .exporter
            .map_or_else(Vec::new, ToolExporter::export_datasets_3d)
    }
    /// Forwards `export_datasets_3d_with_ctx` through the active capability provider.
    fn export_datasets_3d_with_ctx(&self, ctx: &egui::Context) -> Vec<(String, Vec<[f64; 3]>)> {
        let Some(e) = self.capabilities().exporter else {
            return plot_workbench::get_last_plot_datasets_3d(ctx);
        };
        e.export_datasets_3d_with_ctx(ctx)
    }
    /// Forwards `export_plot_primitives` through the active capability provider.
    fn export_plot_primitives(&self) -> Vec<egui_plot::ExportPrimitive> {
        self.capabilities()
            .exporter
            .map_or_else(Vec::new, ToolExporter::export_plot_primitives)
    }
    /// Forwards `export_plot_primitives_with_ctx` through the active capability provider.
    fn export_plot_primitives_with_ctx(
        &self,
        ctx: &egui::Context,
    ) -> Vec<egui_plot::ExportPrimitive> {
        self.capabilities().exporter.map_or_else(
            || plot_workbench::get_last_plot_primitives(ctx),
            |e| e.export_plot_primitives_with_ctx(ctx),
        )
    }
    /// Forwards `export_raster_image` through the active capability provider.
    fn export_raster_image(&self) -> Option<egui::ColorImage> {
        self.capabilities()
            .exporter
            .and_then(ToolExporter::export_raster_image)
    }
    /// Forwards `export_figure_options` through the active capability provider.
    fn export_figure_options(&self) -> Option<plot_workbench::export::ExportOptions> {
        self.capabilities()
            .exporter
            .and_then(ToolExporter::export_figure_options)
    }
    /// Forwards `export_mesh_3d` through the active capability provider.
    fn export_mesh_3d(&self) -> Option<Result<crate::oxidize_core::mesh::Mesh, crate::GuiError>> {
        self.capabilities()
            .exporter
            .and_then(ToolExporter::export_mesh_3d)
    }
    /// Forwards `export_colored_mesh_3d` through the active capability provider.
    fn export_colored_mesh_3d(
        &self,
    ) -> Option<Result<crate::oxidize_core::mesh::ColoredMesh, crate::GuiError>> {
        self.capabilities()
            .exporter
            .and_then(ToolExporter::export_colored_mesh_3d)
    }
    /// Forwards `export_splat_ply_3d` through the active capability provider.
    fn export_splat_ply_3d(&self) -> Option<Result<Vec<u8>, crate::GuiError>> {
        self.capabilities()
            .exporter
            .and_then(ToolExporter::export_splat_ply_3d)
    }
    /// Forwards `export_glsl_shader` through the active capability provider.
    fn export_glsl_shader(&self, dialect: ShaderDialect) -> Result<String, crate::GuiError> {
        let name = self.name();
        match self.capabilities().exporter {
            Some(e) => e.export_glsl_shader(dialect),
            None => Err(crate::GuiError::from(format!(
                "GLSL shader export is not supported for {name}"
            ))),
        }
    }

    /// Forwards `step_simulation` through the active capability provider.
    fn step_simulation(&mut self) {
        if let Some(s) = self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::stepping_mut)
        {
            s.step_simulation();
        }
    }
    /// Forwards `set_suspended` through the active capability provider.
    fn set_suspended(&mut self, suspended: bool) {
        if let Some(s) = self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::stepping_mut)
        {
            s.set_suspended(suspended);
        }
    }
    /// Forwards `counterfactual_snapshot` through the active capability provider.
    fn counterfactual_snapshot(&self) -> Option<DivergenceSnapshot> {
        self.capabilities()
            .stepping
            .and_then(ToolStepping::counterfactual_snapshot)
    }
    /// Forwards `apply_counterfactual_action` through the active capability provider.
    fn apply_counterfactual_action(&mut self, action: BranchControlAction) -> bool {
        self.capabilities_mut()
            .and_then(ToolCapabilitiesMut::stepping_mut)
            .is_some_and(|s| s.apply_counterfactual_action(action))
    }
    /// Forwards `sample_animation_frames` through the active capability provider.
    fn sample_animation_frames(
        &mut self,
        num_frames: usize,
    ) -> Vec<plot_workbench::export::DatasetFrame> {
        if let Some(s) = self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::stepping_mut)
        {
            let custom = s.sample_animation_frames(num_frames);
            if !custom.is_empty() {
                return custom;
            }
        }
        export_figure::sample_tool_animation_frames(self, num_frames)
    }

    /// Forwards `sonification_frame` through the active capability provider.
    fn sonification_frame(&self) -> Option<SonificationFrame> {
        self.capabilities()
            .sonifier
            .and_then(ToolSonifier::sonification_frame)
    }
    /// Forwards `acoustic_settings` through the active capability provider.
    fn acoustic_settings(&self) -> AcousticSettings {
        self.capabilities()
            .sonifier
            .map_or_else(AcousticSettings::default, ToolSonifier::acoustic_settings)
    }
    /// Forwards `set_acoustic_settings` through the active capability provider.
    fn set_acoustic_settings(&mut self, settings: AcousticSettings) {
        if let Some(s) = self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::sonifier_mut)
        {
            s.set_acoustic_settings(settings);
        }
    }
    /// Forwards `sample_sonification_frames` through the active capability provider.
    fn sample_sonification_frames(&mut self, num_frames: usize) -> Vec<SonificationFrame> {
        if let Some(s) = self
            .capabilities_mut()
            .and_then(ToolCapabilitiesMut::sonifier_mut)
        {
            let custom = s.sample_sonification_frames(num_frames);
            if !custom.is_empty() {
                return custom;
            }
        }
        audio_sync::sample_tool_sonification_frames(self, num_frames)
    }
    /// Forwards `as_any` through the active capability provider.
    fn as_any(&self) -> Option<&dyn Any> {
        self.capabilities().any
    }
    /// Forwards `as_any_mut` through the active capability provider.
    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        self.capabilities_mut()
            .and_then(ToolCapabilitiesMut::any_mut)
    }
}
impl<T: InteractiveTool + ?Sized> InteractiveToolExt for T {}
