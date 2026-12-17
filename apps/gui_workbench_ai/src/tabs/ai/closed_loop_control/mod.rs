//! Unified Closed-Loop EKF + GRPO / Q-Learning Control Workbench (`ClosedLoopControlTool`).

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

pub mod canvas;
pub mod controllers;
/// Re-exports verified EKF and nonlinear plant tangent models from `engine_diffeq`, `physics`, `epidemiology`, and `medicine`.
#[cfg(test)]
pub mod ekf {
    pub use oxidizemath::engine_diffeq::ekf::{rk4_step_with_jacobian, FastEkf};
    pub use oxidizemath::epidemiology::compartmental::SeirKalmanModel;
    pub use oxidizemath::medicine::pharmacokinetics::{pk_rhs_and_jac, PkKalmanModel};
    pub use oxidizemath::physics::chaos::{lorenz_rhs_and_jac, LorenzKalmanModel};
}
#[cfg(test)]
mod mpc_tests;
pub mod pipeline;
pub mod plants;
pub mod runner;
pub mod state;
#[cfg(test)]
mod tests;
pub mod ui;

use crate::async_sim::{SimCommand, SimulationController};
use crate::framework::{ExportCapabilities, InteractiveTool, ToolStateBounds};
use eframe::egui;
use pipeline::{ClosedLoopPipeline, ClosedLoopRunner, ClosedLoopTrainingSnapshot};
use plants::PlantStepOutput;
use state::ClosedLoopState;
use std::collections::HashMap;

/// Unified closed-loop Extended Kalman Filter + `GRPO` / `QLearningAgent` control workbench.
pub struct ClosedLoopControlTool {
    /// Serializable plant, observer, actuation-budget, and RL hyperparameter configuration.
    pub state: ClosedLoopState,
    /// Preallocated zero-allocation plant twins, `FastEkf` mirrors, and RL controllers.
    pub pipeline: ClosedLoopPipeline,
    /// Cooperative background `SimulationController` for batched episodic training.
    pub worker: Option<SimulationController>,
    /// Whether live closed-loop stepping is currently active.
    pub playing: bool,
    /// Canvas widget ID when the 2D phase-portrait perturbation pad owns keyboard focus.
    pub focused_canvas: Option<egui::Id>,
    /// Last rendered UI frame wall-clock duration in milliseconds.
    pub last_frame_ms: f64,
    suspended: bool,
}

impl Default for ClosedLoopControlTool {
    fn default() -> Self {
        let state = ClosedLoopState::default();
        let pipeline = ClosedLoopPipeline::new(&state);
        Self {
            state,
            pipeline,
            worker: None,
            playing: false,
            focused_canvas: None,
            last_frame_ms: 0.0,
            suspended: false,
        }
    }
}

impl ClosedLoopControlTool {
    /// Advances the active plant twin, `FastEkf` observer, and RL controller by one zero-allocation step.
    pub fn step_closed_loop(&mut self) -> PlantStepOutput {
        self.pipeline.step_zero_alloc(&self.state)
    }

    /// Rebuilds the simulation pipeline, warm-start episodes, and preview traces from `self.state`.
    pub fn rebuild_simulation(&mut self) {
        self.playing = false;
        self.worker = None;
        self.pipeline.rebuild_all(&self.state);
    }

    /// Resets policies to untrained zero weights/Q-values and reruns open preview steps.
    pub fn reset_untrained_policy(&mut self) {
        self.playing = false;
        self.worker = None;
        self.pipeline.reset_untrained(&self.state);
        for _ in 0..64 {
            let _ = self.pipeline.step_zero_alloc(&self.state);
        }
    }

    /// Synchronously trains `episodes` zero-allocation GRPO or Q-learning rollouts and refreshes preview traces.
    pub fn train_episodes_sync(&mut self, episodes: usize) {
        for _ in 0..episodes {
            let _ = self.pipeline.train_episode_zero_alloc(&self.state);
        }
        self.pipeline.reset_live_traces_only(&self.state);
        for _ in 0..72 {
            let _ = self.pipeline.step_zero_alloc(&self.state);
        }
    }

    /// Launches cooperative asynchronous episodic training via `SimulationController` and `ClosedLoopRunner`.
    pub fn start_async_training(&mut self, episodes: usize) {
        let runner = ClosedLoopRunner::from_state_and_pipeline(self.state.clone(), &self.pipeline);
        let mut controller = SimulationController::new_with_suspended(runner, self.suspended);
        let _ = controller.send_command(SimCommand::TrainEpisodes(episodes));
        self.worker = Some(controller);
    }

    /// Polls the background `SimulationController`, applying new policy weights when available.
    pub fn poll_training_worker(&mut self) -> bool {
        let mut updated = false;
        let mut finished = false;
        if let Some(worker) = self.worker.as_mut() {
            if let Some(snap) = worker.update() {
                if let Some(payload) = snap
                    .structured_data
                    .as_ref()
                    .and_then(|d| d.downcast_ref::<ClosedLoopTrainingSnapshot>())
                {
                    self.pipeline.apply_training_snapshot(payload);
                    updated = true;
                }
            }
            finished = !worker.is_running();
        }
        if updated {
            self.pipeline.reset_live_traces_only(&self.state);
            for _ in 0..72 {
                let _ = self.pipeline.step_zero_alloc(&self.state);
            }
        }
        if finished && updated {
            self.worker = None;
        }
        updated
    }

    /// Applies a normalized `[dx, dy]` state perturbation kick and immediately updates EKF innovation.
    pub fn apply_kick(&mut self, dx_norm: f64, dy_norm: f64) -> PlantStepOutput {
        self.pipeline
            .apply_state_kick(dx_norm, dy_norm, &self.state)
    }
}

impl InteractiveTool for ClosedLoopControlTool {
    fn name(&self) -> &'static str {
        "Closed-Loop EKF Control"
    }

    fn domain(&self) -> &'static str {
        "ai"
    }

    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn show_inside(&mut self, ui: &mut egui::Ui) {
        ui::show_tool_inside(self, ui);
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            challenge: Some(self),
            exporter: Some(self),
            stepping: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for ClosedLoopControlTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn challenge_mut(&mut self) -> Option<&mut dyn crate::framework::ToolChallengeHost> {
        Some(self)
    }
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
    fn stepping_mut(&mut self) -> Option<&mut dyn crate::framework::ToolStepping> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for ClosedLoopControlTool {
    fn has_finite_parameters(&self) -> bool {
        self.state.is_finite()
    }

    fn state_bounds(&self) -> ToolStateBounds {
        ClosedLoopState::STATE_BOUNDS
    }

    fn state_revision(&self) -> u64 {
        crate::framework::hash_state_revision(&self.state)
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&self.state).ok()
    }

    fn try_load_state(&mut self, raw: &str) -> Result<(), crate::GuiError> {
        self.state_bounds().validate_json(raw)?;
        let loaded: ClosedLoopState = serde_json::from_str(raw)
            .map_err(|e| format!("Invalid ClosedLoopControlTool state: {e}"))?;
        loaded.validate_bounds()?;
        self.state = loaded;
        self.rebuild_simulation();
        Ok(())
    }

    fn clamp_parameters(&mut self) -> bool {
        self.state.clamp_in_place();
        self.rebuild_simulation();
        true
    }
}

impl crate::framework::ToolChallengeHost for ClosedLoopControlTool {
    fn observables(&self) -> Vec<(&'static str, f64)> {
        let out = self.pipeline.last_output;
        vec![
            ("controlled_primary", out.controlled_primary),
            ("uncontrolled_primary", out.uncontrolled_primary),
            ("ekf_primary", out.ekf_primary),
            ("ekf_primary_std", out.ekf_primary_std),
            ("innovation", out.innovation),
            ("actuation", out.actuation),
            ("tracking_metric", out.tracking_metric),
            (
                "episodes_trained",
                f64::from(self.pipeline.episodes_trained),
            ),
        ]
    }
}

impl crate::framework::ToolExporter for ClosedLoopControlTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot()
    }

    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        vec![
            (
                "Uncontrolled Open-Loop Twin".to_string(),
                self.pipeline.uncontrolled_trace.clone(),
            ),
            (
                "True Controlled State".to_string(),
                self.pipeline.controlled_trace.clone(),
            ),
            (
                "Noisy Sensor Measurement".to_string(),
                self.pipeline.noisy_meas_trace.clone(),
            ),
            (
                "EKF Posterior Estimate".to_string(),
                self.pipeline.ekf_primary_trace.clone(),
            ),
            (
                "EKF +1 Sigma Bound".to_string(),
                self.pipeline.ekf_upper_trace.clone(),
            ),
            (
                "EKF -1 Sigma Bound".to_string(),
                self.pipeline.ekf_lower_trace.clone(),
            ),
            (
                "Bounded Control Actuation".to_string(),
                self.pipeline.actuation_trace.clone(),
            ),
            (
                "EKF Innovation Residual".to_string(),
                self.pipeline.innovation_trace.clone(),
            ),
        ]
    }

    fn export_figure_options(&self) -> Option<plot_workbench::export::ExportOptions> {
        Some(plot_workbench::export::ExportOptions {
            line_thickness: 2.2,
            ..Default::default()
        })
    }
}

impl crate::framework::ToolStepping for ClosedLoopControlTool {
    fn set_suspended(&mut self, suspended: bool) {
        self.suspended = suspended;
        if let Some(worker) = &mut self.worker {
            worker.set_suspended(suspended);
        }
    }

    fn step_simulation(&mut self) {
        let _ = self.step_closed_loop();
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for ClosedLoopControlTool {
    fn theory_description(&self) -> String {
        "Nonlinear Extended Kalman Filtering propagates discrete RK4 tangent Jacobians $F_k = \\partial f_{\\text{RK4}} / \\partial x$ to reconstruct hidden state coordinates and posterior covariance $P_{k|k}$ from noisy scalar observations $z_k = h(x_k) + v_k$. Coupling $\\hat{x}_{k|k}$ to critic-free Group Relative Policy Optimization ($\\hat{A}_g = (R_g - \\mu_R)/(\\sigma_R + \\epsilon)$ with clipped importance ratios) or zero-allocation tabular Q-learning stabilizes unstable Lorenz periodic orbits via OGY Rayleigh thrusts, suppresses SEIR epidemic peaks from inferred latent exposures, and maintains Bateman ADME plasma drug levels inside $[\\text{MEC}, \\text{MTC}]$.".to_string()
    }

    fn phonetic_description(&self) -> String {
        "Closed-loop Extended Kalman Filter state estimation coupled to critic-free Group Relative Policy Optimization and discretized Q-learning across chaotic Lorenz convection, SEIR epidemic compartments, and Bateman pharmacokinetic dosing.".to_string()
    }

    fn theory_citation(&self) -> String {
        "Kalman, J. Basic Eng. 82(1), 35-45 (1960); Ott, Grebogi & Yorke, Phys. Rev. Lett. 64(11), 1196 (1990); Shao et al., DeepSeekMath GRPO, arXiv:2402.03300 (2024); Watkins & Dayan, Mach. Learn. 8, 279-292 (1992)".to_string()
    }

    fn available_descriptions(&self) -> HashMap<String, String> {
        let mut map = HashMap::new();
        map.insert(
            "Nonlinear EKF & RK4 Tangent Jacobians".to_string(),
            "Propagates $P_{k|k-1} = F_k P_{k-1|k-1} F_k^T + Q_k$ using exact 4-stage RK4 variational derivatives and updates $\\hat{x}_{k|k} = \\hat{x}_{k|k-1} + K_k (z_k - h(\\hat{x}_{k|k-1}))$ with floored measurement covariance $R \\ge 10^{-8}$.".to_string(),
        );
        map.insert(
            "Critic-Free GRPO & Zero-Alloc Q-Learning".to_string(),
            "GRPO normalizes group returns across $G$ sampled trajectories without a value critic and optimizes the PPO-clipped KL-regularized surrogate, while `FixedArrayQFunction` and `select_action_into` execute tabular Bellman control with zero heap allocations.".to_string(),
        );
        map
    }
}

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "ClosedLoopControlTool",
        display_name: "Closed-Loop EKF Control",
        domain: "ai",
        tags: &["ekf", "kalman", "grpo", "q-learning", "control", "lorenz", "seir", "pharmacokinetics"],
        legacy_aliases: &[],
        module_tokens: &["grpo"],
        paper_tokens: &["grpo"],
        default_priority: 1,
        build: || Box::new(ClosedLoopControlTool::default()),
    }
}

// [cite:grpo]
