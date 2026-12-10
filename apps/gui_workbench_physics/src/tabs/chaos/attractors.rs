#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::async_sim::atlas::ParameterAtlasController;
use crate::async_sim::{BackgroundWorker, SimCommand};
use crate::framework::{
    Camera3D, CoupledExpressionBank, ExportCapabilities, InteractiveTool, Scene3DBuilder,
};
use eframe::egui;
use oxidizemath::engine_linalg::nalgebra::{Point3, Vector3};
use oxidizemath::physics::chaos::lorenz::{LorenzBuilder, LorenzState, LorenzSystem};
use std::collections::VecDeque;
use std::sync::Arc;

#[path = "attractors/atlas.rs"]
/// `atlas` (a module).
pub mod atlas;
use atlas::ATTRACTOR_ATLAS_AXIS_PAIRS;
#[doc(hidden)]
pub use atlas::{lorenz_hopf_threshold, AttractorCartographer};

#[path = "attractors/counterfactual.rs"]
mod counterfactual;
pub use counterfactual::*;

#[path = "attractors/flow.rs"]
/// `flow` (a module).
pub mod flow;
pub use flow::{default_flow_bank, AttractorMode, CompiledFlowJob, DEFAULT_FLOW_EXPRS};

#[path = "attractors/twin.rs"]
pub mod twin;
pub use twin::{TwinConfig, TwinRunnerState};

#[path = "attractors/dataflow.rs"]
mod dataflow;
#[path = "attractors/invariants.rs"]
mod invariants;

#[path = "attractors/runner.rs"]
mod runner;
#[path = "attractors/serde_vec3.rs"]
mod serde_vec3;
pub use runner::*;

#[path = "attractors/theory.rs"]
mod theory;
#[path = "attractors/timeline.rs"]
mod timeline;

#[path = "attractors/divergence_plot.rs"]
mod divergence_plot;

#[path = "attractors/ui.rs"]
mod ui;

#[path = "attractors/sonification.rs"]
mod sonification;

#[path = "attractors/export.rs"]
pub mod export;

pub(crate) const DEFAULT_FIXED_CALLOUT_OFFSETS: [[f32; 2]; 2] = [[35.0, -25.0], [-35.0, 25.0]];

/// `AttractorPlotter` (a struct).
pub struct AttractorPlotter {
    #[doc(hidden)]
    pub mode: AttractorMode,
    #[doc(hidden)]
    pub flow_bank: CoupledExpressionBank,
    #[doc(hidden)]
    pub system: LorenzSystem,
    pub(crate) twin_cfg: TwinConfig,
    pub(crate) twin_state: TwinRunnerState,
    #[doc(hidden)]
    pub execution_state: SolverExecutionState,
    #[doc(hidden)]
    pub step_count: usize,
    pub(crate) simulation_speed: usize,
    pub(crate) dt: f64,
    pub(crate) tube_radius: f64,
    #[doc(hidden)]
    pub history: VecDeque<Vector3<f64>>,
    pub(crate) max_points: usize,
    #[doc(hidden)]
    pub camera: Camera3D,
    #[doc(hidden)]
    pub scene_builder: Scene3DBuilder,
    pub(crate) trajectory_scratch: Vec<Point3<f64>>,
    pub(crate) twin_scratch: Vec<Point3<f64>>,
    #[doc(hidden)]
    pub params: Arc<std::sync::RwLock<AttractorSharedParams>>,
    #[doc(hidden)]
    pub worker: BackgroundWorker<AttractorRunner>,
    /// `show_annotations` (a struct field).
    pub show_annotations: bool,
    pub(crate) fixed_callout_offsets: [egui::Vec2; 2],
    pub(crate) dragged_callout: Option<usize>,
    pub(crate) audio_settings: crate::audio::AcousticSettings,
    pub(crate) twin: Option<AttractorTwinState>,
    /// `branch_engine` (a struct field).
    pub branch_engine: crate::framework::CounterfactualBranchEngine,
    pub(crate) latest_sonification: crate::audio::SonificationFrame,
    pub(crate) invariants_cache: invariants::CachedAttractorInvariants,
    #[doc(hidden)]
    pub atlas: ParameterAtlasController,
    pub(crate) bus_cache: dataflow::AttractorBusCache,
}

impl AttractorPlotter {
    #[must_use]
    /// `diverged` (a method).
    pub fn diverged(&self) -> bool {
        matches!(self.execution_state, SolverExecutionState::Diverged { .. })
    }

    #[must_use]
    /// `is_paused` (a method).
    pub fn is_paused(&self) -> bool {
        matches!(
            self.execution_state,
            SolverExecutionState::Paused | SolverExecutionState::Diverged { .. }
        )
    }

    #[must_use]
    /// `is_finite_state` (a method).
    pub fn is_finite_state(&self) -> bool {
        let v = self.system.state.vec;
        let sv = self.twin_state.shadow_vec;
        let shadow_ok =
            !self.twin_cfg.enabled || (sv.x.is_finite() && sv.y.is_finite() && sv.z.is_finite());
        let lorenz_ok = self.mode != AttractorMode::Lorenz
            || (self.system.sigma.is_finite()
                && self.system.rho.is_finite()
                && self.system.beta.is_finite());
        v.x.is_finite()
            && v.y.is_finite()
            && v.z.is_finite()
            && shadow_ok
            && self.twin_cfg.is_finite()
            && lorenz_ok
            && self.dt.is_finite()
            && self.tube_radius.is_finite()
            && self.flow_bank.param_slice().iter().all(|x| x.is_finite())
    }

    /// `try_resume` (a method).
    pub fn try_resume(&mut self) -> Result<(), crate::GuiError> {
        let v = self.system.state.vec;
        if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
            return Err(crate::GuiError::validation(
                "Cannot resume simulation: state coordinates are non-finite.",
            ));
        }
        if !self.is_finite_state() {
            return Err(crate::GuiError::validation(
                "Cannot resume simulation: system parameters are non-finite.",
            ));
        }
        self.execution_state = SolverExecutionState::Running;
        let _ = self.worker.send_command(SimCommand::Start);
        Ok(())
    }

    fn sync_shared_params(&self) {
        let job = Arc::new(CompiledFlowJob::from_bank(&self.flow_bank));
        let mut p = self.params.write().unwrap_or_else(|e| e.into_inner());
        p.sigma = self.system.sigma;
        p.rho = self.system.rho;
        p.beta = self.system.beta;
        p.dt = self.dt;
        p.simulation_speed = self.simulation_speed;
        p.max_points = self.max_points;
        p.mode = self.mode;
        p.custom_flow = Some(job);
        p.twin = self.twin_cfg;
    }

    /// `on_slider_changed` (a method).
    pub fn on_slider_changed(&mut self) {
        self.sync_shared_params();
        if self.diverged() && self.is_finite_state() {
            self.execution_state = SolverExecutionState::Ready;
        }
    }

    /// `reset` (a method).
    pub fn reset(&mut self) {
        self.twin_cfg = self.twin_cfg.sanitized();
        let init = self.twin_cfg.initial_state;
        let sigma = if self.system.sigma.is_finite() {
            self.system.sigma
        } else {
            10.0
        };
        let rho = if self.system.rho.is_finite() {
            self.system.rho
        } else {
            28.0
        };
        let beta = if self.system.beta.is_finite() {
            self.system.beta
        } else {
            8.0 / 3.0
        };
        if !self.dt.is_finite() || self.dt <= 0.0 {
            self.dt = 0.01;
        }

        self.system = LorenzBuilder::new()
            .sigma(sigma)
            .rho(rho)
            .beta(beta)
            .build(LorenzState::new(init.x, init.y, init.z));
        self.history.clear();
        self.twin_state.reset(self.twin_cfg, self.max_points);
        self.step_count = 0;
        self.twin = None;
        self.branch_engine.clear();
        self.bus_cache = dataflow::AttractorBusCache::default();
        self.execution_state = SolverExecutionState::Ready;
        self.invariants_cache.invalidate();
        self.sync_shared_params();
        let params = Arc::clone(&self.params);
        self.worker
            .reset_or_respawn(|| AttractorRunner::from_params(params));
        self.latest_sonification = self.current_sonification_frame();
    }

    /// Projects 3D point to 2D screen space based on rotation, pan, zoom, and projection mode.
    pub(crate) fn project(&self, p: Vector3<f64>) -> [f64; 2] {
        let center_offset = match self.mode {
            AttractorMode::Lorenz => Vector3::new(0.0, 0.0, 25.0),
            AttractorMode::Custom => Vector3::zeros(),
        };
        let p_centered = p - center_offset;
        self.camera
            .project(&[p_centered.x, p_centered.y, p_centered.z])
    }

    fn sync_worker_snapshot(&mut self) {
        let current_vec = self.system.state.vec;
        if (!current_vec.x.is_finite() || !current_vec.y.is_finite() || !current_vec.z.is_finite())
            && !self.diverged()
        {
            self.execution_state = SolverExecutionState::Diverged {
                invalid_vec: current_vec,
                diverged_at_step: self.step_count,
            };
        }
        let ui_diverged = self.diverged();
        let was_paused = self.is_paused();
        if let Some(snapshot) = self.worker.update() {
            self.latest_sonification = snapshot.sonification;
            if !ui_diverged {
                if let Some(data) = snapshot
                    .structured_data
                    .as_ref()
                    .and_then(|d| d.downcast_ref::<AttractorSnapshot>())
                {
                    self.history = data.history.clone();
                    self.system.state.vec = data.current_vec;
                    self.twin_state.twin_history = data.twin_history.clone();
                    self.twin_state.shadow_vec = data.shadow_vec;
                    self.twin_state.divergence_history = data.divergence_history.clone();
                    self.twin_state.enabled = data.twin_enabled;
                    self.step_count = data.step_count;
                    self.twin = data.twin.clone();
                    if matches!(data.execution_state, SolverExecutionState::Diverged { .. })
                        || !was_paused
                    {
                        self.execution_state = data.execution_state;
                    }
                }
                self.sync_local_branch_engine();
            }
        }
    }

    fn sync_worker_playback(&mut self, ctx: &egui::Context) {
        let worker_faulted = self.worker.state().is_faulted();
        if self.diverged() || worker_faulted {
            self.latest_sonification = crate::audio::SonificationFrame::silent();
            crate::audio::notify_solver_diverged();
        }
        if !self.is_paused() && !worker_faulted {
            if !self.worker.is_running() {
                let _ = self.worker.send_command(SimCommand::Start);
            }
            ctx.request_repaint();
        } else if self.worker.is_running() {
            let _ = self.worker.send_command(SimCommand::Pause);
        }
        if self.worker.state().is_stepping() {
            ctx.request_repaint();
        }
    }
}

impl InteractiveTool for AttractorPlotter {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn name(&self) -> &'static str {
        "Attractor Plotter"
    }
    fn domain(&self) -> &'static str {
        "chaos"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.bind_sim_bus(&ctx);
        self.sync_worker_snapshot();

        self.sync_worker_playback(&ctx);
        self.publish_bus_landmarks(&ctx);
        self.draw_side_panel(ui, &ctx);
        self.draw_central_panel(ui, &ctx);
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            exporter: Some(self),
            stepping: Some(self),
            sonifier: Some(self),
            any: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for AttractorPlotter {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
    fn stepping_mut(&mut self) -> Option<&mut dyn crate::framework::ToolStepping> {
        Some(self)
    }
    fn sonifier_mut(&mut self) -> Option<&mut dyn crate::framework::ToolSonifier> {
        Some(self)
    }
    fn any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for AttractorPlotter {
    fn state_revision(&self) -> u64 {
        self.compute_state_revision()
    }

    fn has_finite_parameters(&self) -> bool {
        let lorenz_ok = self.mode != AttractorMode::Lorenz
            || (self.system.sigma.is_finite()
                && self.system.rho.is_finite()
                && self.system.beta.is_finite());
        self.twin_cfg.is_finite()
            && lorenz_ok
            && self.dt.is_finite()
            && self.tube_radius.is_finite()
            && self.flow_bank.param_slice().iter().all(|x| x.is_finite())
    }

    fn runtime_divergence_status(&self) -> Option<crate::framework::DiagnosticReport> {
        self.attractor_divergence_status()
    }

    fn apply_runtime_recovery(&mut self, action: crate::framework::RecoveryAction) -> bool {
        self.apply_attractor_recovery(action)
    }

    fn save_state(&self) -> Option<String> {
        self.serialize_state()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        (self.deserialize_state(state)).map_err(crate::GuiError::from)
    }
}

impl crate::framework::ToolExporter for AttractorPlotter {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot().with_audio().with_3d_solid()
    }

    fn export_mesh_3d(&self) -> Option<Result<crate::oxidize_core::mesh::Mesh, crate::GuiError>> {
        Some((self.build_trajectory_mesh_3d()).map_err(crate::GuiError::from))
    }

    fn export_colored_mesh_3d(
        &self,
    ) -> Option<Result<crate::oxidize_core::mesh::ColoredMesh, crate::GuiError>> {
        Some((self.build_trajectory_colored_mesh_3d()).map_err(crate::GuiError::from))
    }

    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        self.collect_export_datasets_2d()
    }

    fn export_datasets_3d(&self) -> Vec<(String, Vec<[f64; 3]>)> {
        self.collect_export_datasets_3d()
    }
}

impl crate::framework::ToolStepping for AttractorPlotter {
    fn set_suspended(&mut self, suspended: bool) {
        self.worker.set_suspended(suspended);
        self.atlas.set_suspended(suspended);
    }

    fn step_simulation(&mut self) {
        self.advance_step_simulation();
    }

    fn counterfactual_snapshot(&self) -> Option<crate::framework::DivergenceSnapshot> {
        self.twin
            .as_ref()
            .map(|t| t.snapshot(self.step_count, self.dt))
    }

    fn apply_counterfactual_action(
        &mut self,
        action: crate::framework::BranchControlAction,
    ) -> bool {
        let changed = match action {
            crate::framework::BranchControlAction::ForkHere => self.fork_here(),
            crate::framework::BranchControlAction::SwapBranches => self.swap_branches(),
            crate::framework::BranchControlAction::ClearFork => self.clear_fork(),
            crate::framework::BranchControlAction::SetPerturbation(delta) => {
                self.branch_engine.set_effective_delta(delta);
                true
            }
        };
        self.latest_sonification = self.current_sonification_frame();
        changed
    }
}

impl crate::framework::ToolSonifier for AttractorPlotter {
    fn sonification_frame(&self) -> Option<crate::audio::SonificationFrame> {
        Some(self.current_sonification_frame())
    }
    fn acoustic_settings(&self) -> crate::audio::AcousticSettings {
        self.audio_settings
    }
    fn set_acoustic_settings(&mut self, settings: crate::audio::AcousticSettings) {
        self.audio_settings = settings.sanitized();
    }
    fn sample_sonification_frames(
        &mut self,
        frame_count: usize,
    ) -> Vec<crate::audio::SonificationFrame> {
        self.render_wav_frames(frame_count)
    }
}

#[path = "attractors/preset.rs"]
mod preset;
pub use preset::PRESET_3D_ATTRACTOR_TWIN;

#[cfg(test)]
#[path = "attractors/attractor_tests.rs"]
mod attractor_tests;

#[cfg(test)]
#[path = "attractors/lyapunov_bridge_tests.rs"]
mod lyapunov_bridge_tests;

#[cfg(test)]
#[path = "attractors/counterfactual_tests.rs"]
mod counterfactual_tests;

#[cfg(test)]
#[path = "attractors/custom_flow_tests.rs"]
mod custom_flow_tests;

#[cfg(test)]
#[path = "attractors/export_tests.rs"]
mod export_tests;

#[cfg(test)]
#[path = "attractors/twin_tests.rs"]
mod twin_tests;

#[path = "attractors_impls.rs"]
mod attractors_impls;
