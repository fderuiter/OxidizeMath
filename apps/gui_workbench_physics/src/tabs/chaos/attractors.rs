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
pub mod atlas;
use atlas::ATTRACTOR_ATLAS_AXIS_PAIRS;
#[cfg(test)]
pub use atlas::{lorenz_hopf_threshold, AttractorCartographer};

#[path = "attractors/counterfactual.rs"]
mod counterfactual;
pub use counterfactual::*;

#[path = "attractors/flow.rs"]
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

pub struct AttractorPlotter {
    pub(crate) mode: AttractorMode,
    pub(crate) flow_bank: CoupledExpressionBank,
    pub(crate) system: LorenzSystem,
    pub(crate) twin_cfg: TwinConfig,
    pub(crate) twin_state: TwinRunnerState,
    pub(crate) execution_state: SolverExecutionState,
    pub(crate) step_count: usize,
    pub(crate) simulation_speed: usize,
    pub(crate) dt: f64,
    pub(crate) tube_radius: f64,
    pub(crate) history: VecDeque<Vector3<f64>>,
    pub(crate) max_points: usize,
    pub(crate) camera: Camera3D,
    pub(crate) scene_builder: Scene3DBuilder,
    pub(crate) trajectory_scratch: Vec<Point3<f64>>,
    pub(crate) twin_scratch: Vec<Point3<f64>>,
    pub(crate) params: Arc<std::sync::RwLock<AttractorSharedParams>>,
    pub(crate) worker: BackgroundWorker<AttractorRunner>,
    pub show_annotations: bool,
    pub(crate) fixed_callout_offsets: [egui::Vec2; 2],
    pub(crate) dragged_callout: Option<usize>,
    pub(crate) audio_settings: crate::audio::AcousticSettings,
    pub(crate) twin: Option<AttractorTwinState>,
    pub branch_engine: crate::framework::CounterfactualBranchEngine,
    pub(crate) latest_sonification: crate::audio::SonificationFrame,
    pub(crate) invariants_cache: invariants::CachedAttractorInvariants,
    pub(crate) atlas: ParameterAtlasController,
    pub(crate) bus_cache: dataflow::AttractorBusCache,
}

impl Default for AttractorPlotter {
    fn default() -> Self {
        let twin = TwinConfig::default();
        let init = twin.initial_state;
        let system = LorenzBuilder::new().build(LorenzState::new(init.x, init.y, init.z));
        let flow_bank = default_flow_bank();
        let custom_flow = Some(Arc::new(CompiledFlowJob::from_bank(&flow_bank)));
        let params = Arc::new(std::sync::RwLock::new(AttractorSharedParams {
            sigma: system.sigma,
            rho: system.rho,
            beta: system.beta,
            dt: 0.01,
            simulation_speed: 5,
            max_points: 2000,
            mode: AttractorMode::Lorenz,
            custom_flow,
            twin,
            sim_bus: None,
        }));
        let runner = AttractorRunner::from_params(Arc::clone(&params));
        let worker = BackgroundWorker::new(runner);
        let camera = Camera3D::new(0.0, 0.0, 1.0).with_perspective_distance(75.0);
        Self {
            mode: AttractorMode::Lorenz,
            flow_bank,
            system,
            twin_cfg: twin,
            twin_state: TwinRunnerState::from_config(twin, 2000),
            execution_state: SolverExecutionState::Ready,
            step_count: 0,
            simulation_speed: 5,
            dt: 0.01,
            tube_radius: export::DEFAULT_TUBE_RADIUS,
            history: VecDeque::with_capacity(ATTRACTOR_RING_CAPACITY),
            max_points: 2000,
            camera,
            scene_builder: Scene3DBuilder::new(camera),
            trajectory_scratch: Vec::with_capacity(2000),
            twin_scratch: Vec::new(),
            params,
            worker,
            show_annotations: true,
            fixed_callout_offsets: DEFAULT_FIXED_CALLOUT_OFFSETS.map(egui::Vec2::from),
            dragged_callout: None,
            audio_settings: crate::audio::AcousticSettings::default(),
            twin: None,
            branch_engine: crate::framework::CounterfactualBranchEngine::default(),
            latest_sonification: crate::audio::mappings::attractor_frame(
                [init.x, init.y, init.z],
                [0.0, 26.0, -1.67],
                false,
            ),
            invariants_cache: invariants::CachedAttractorInvariants::default(),
            atlas: ParameterAtlasController::new(ATTRACTOR_ATLAS_AXIS_PAIRS.to_vec()),
            bus_cache: dataflow::AttractorBusCache::default(),
        }
    }
}

impl AttractorPlotter {
    #[must_use]
    pub fn diverged(&self) -> bool {
        matches!(self.execution_state, SolverExecutionState::Diverged { .. })
    }

    #[must_use]
    pub fn is_paused(&self) -> bool {
        matches!(
            self.execution_state,
            SolverExecutionState::Paused | SolverExecutionState::Diverged { .. }
        )
    }

    #[must_use]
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

    pub fn try_resume(&mut self) -> Result<(), &'static str> {
        let v = self.system.state.vec;
        if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
            return Err("Cannot resume simulation: state coordinates are non-finite.");
        }
        if !self.is_finite_state() {
            return Err("Cannot resume simulation: system parameters are non-finite.");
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

    pub fn on_slider_changed(&mut self) {
        self.sync_shared_params();
        if self.diverged() && self.is_finite_state() {
            self.execution_state = SolverExecutionState::Ready;
        }
    }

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

    fn try_load_state(&mut self, state: &str) -> Result<(), String> {
        self.deserialize_state(state)
    }
}

impl crate::framework::ToolExporter for AttractorPlotter {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot().with_audio().with_3d_solid()
    }

    fn export_mesh_3d(&self) -> Option<Result<crate::oxidize_core::mesh::Mesh, String>> {
        Some(self.build_trajectory_mesh_3d())
    }

    fn export_colored_mesh_3d(
        &self,
    ) -> Option<Result<crate::oxidize_core::mesh::ColoredMesh, String>> {
        Some(self.build_trajectory_colored_mesh_3d())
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
