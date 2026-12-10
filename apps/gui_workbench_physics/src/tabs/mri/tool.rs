#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::counterfactual::step_bloch_rotating_frame;
use super::pulse::{sync_mri_callouts, MriPulseMode, MriPulseWorkspace, RfPulseConfig};
use super::runner::{MriRunner, MriSharedParams, MAX_MRI_TIME_SCALE, MIN_MRI_TIME_SCALE};
use super::theory::MriBlochTheory;
use crate::async_sim::{BackgroundWorker, SimCommand, SimWorkerState};
use crate::framework::{CalloutManager, ChallengeEvaluation, ExportCapabilities, InteractiveTool};
use eframe::egui;
use egui_plot::PlotPoint;
use oxidizemath::engine_linalg::nalgebra::Vector3;
use oxidizemath::physics::mri::bloch::BlochSimulator;
use oxidizemath::pure_math::analysis::ode::RungeKutta4;
use oxidizemath::scientific_metadata::theory::TheoryDescribable;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// Default longitudinal relaxation time constant `T1` in seconds.
pub const DEFAULT_MRI_T1: f64 = 1.0;
/// Default transverse relaxation time constant `T2` in seconds.
pub const DEFAULT_MRI_T2: f64 = 0.1;
/// Default static longitudinal field `Bz` in Tesla.
pub const DEFAULT_MRI_BZ: f64 = 1.0;
/// Default simulation speed multiplier.
pub const DEFAULT_MRI_TIME_SCALE: f64 = 1.0;

/// Validated state schema for [`MriTool`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MriToolState {
    /// Longitudinal relaxation time `T1` (`0.1..=5.0`).
    pub t1: f64,
    /// Transverse relaxation time `T2` (`0.01..=2.0`).
    pub t2: f64,
    /// Transverse magnetic field `Bx` (`-50.0..=50.0`).
    pub bx: f64,
    /// Transverse magnetic field `By` (`-50.0..=50.0`).
    pub by: f64,
    /// Main longitudinal magnetic field `Bz` (`-50.0..=50.0`).
    pub bz: f64,
    /// Simulation speed multiplier (`1.0..=100.0`).
    pub time_scale: f64,
    /// Optional worker execution state (`Ready` when omitted unless `paused == Some(false)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<SimWorkerState>,
    /// Legacy boolean pause flag accepted on deserialization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paused: Option<bool>,
    /// Persisted non-mute acoustic synthesis settings.
    #[serde(
        default,
        skip_serializing_if = "crate::audio::AcousticSettings::is_default"
    )]
    pub audio: crate::audio::AcousticSettings,
    /// Optional compact counterfactual fork descriptor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fork: Option<super::MriForkDescriptor>,
    /// Optional rotating-frame RF pulse sequence parameters (omitted in default forward mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pulse: Option<RfPulseConfig>,
}

impl MriToolState {
    /// Validates finiteness and physical domain bounds for all 6 MRI parameters.
    pub fn validate(&self) -> Result<(), String> {
        let checks = [
            ("t1", self.t1, 0.1, 5.0),
            ("t2", self.t2, 0.01, 2.0),
            ("bx", self.bx, -50.0, 50.0),
            ("by", self.by, -50.0, 50.0),
            ("bz", self.bz, -50.0, 50.0),
            (
                "time_scale",
                self.time_scale,
                MIN_MRI_TIME_SCALE,
                MAX_MRI_TIME_SCALE,
            ),
        ];
        for (name, val, min, max) in checks {
            if !val.is_finite() || val < min || val > max {
                return Err(format!(
                    "MRI parameter '{name}' = {val} must be finite within [{min}, {max}]"
                ));
            }
        }
        self.audio.validate()?;
        if let Some(ref pulse) = self.pulse {
            pulse.validate()?;
        }
        Ok(())
    }

    pub(super) fn resolve_target_state(&self) -> SimWorkerState {
        self.state.unwrap_or_else(|| {
            if self.paused.unwrap_or(true) {
                SimWorkerState::Ready
            } else {
                SimWorkerState::Running
            }
        })
    }
}

/// Interactive tool for MRI Bloch precession and T1/T2 relaxation dynamics.
pub struct MriTool {
    pub(crate) simulator: BlochSimulator,
    pub(crate) solver: RungeKutta4<Vector3<f64>>,
    /// Simulation speed multiplier (`1.0..=100.0`).
    pub time_scale: f64,
    /// Current simulated time in seconds.
    pub current_time: f64,
    pub(crate) history: VecDeque<(f64, Vector3<f64>)>,
    pub(crate) max_history: usize,
    /// Cached plot series for `Mx(t)`.
    pub mx_points: Vec<PlotPoint>,
    /// Cached plot series for `My(t)`.
    pub my_points: Vec<PlotPoint>,
    /// Cached plot series for `Mz(t)`.
    pub mz_points: Vec<PlotPoint>,
    /// Shared worker parameter handle.
    pub params: Arc<std::sync::RwLock<MriSharedParams>>,
    /// Background Bloch worker controller.
    pub worker: BackgroundWorker<MriRunner>,
    /// Persisted non-mute acoustic synthesis settings.
    pub audio_settings: crate::audio::AcousticSettings,
    /// Optional counterfactual shadow twin state (`Branch A` + spin-echo ensemble).
    pub twin: Option<super::MriTwinState>,
    /// Shared framework `CounterfactualBranchEngine` state.
    pub branch_engine: crate::framework::CounterfactualBranchEngine,
    /// Automated target & extremum plot callouts.
    pub callout_manager: CalloutManager,
    /// Rotating-frame RF pulse sequence settings.
    pub pulse_config: RfPulseConfig,
    /// Preallocated zero-allocation workspace for pulse sequences.
    pub pulse_workspace: MriPulseWorkspace,
    /// Latest stack-allocated sonification frame for Web Audio and `.wav` export.
    pub latest_sonification: crate::audio::SonificationFrame,
    pub(crate) fault_notified: bool,
    /// Active inverse challenge identifier, if any.
    pub active_challenge: Option<&'static str>,
    theory: MriBlochTheory,
}

impl Default for MriTool {
    fn default() -> Self {
        let initial_m = Vector3::new(1.0, 0.0, 0.0);
        let m0 = 1.0;
        let mut simulator = BlochSimulator::new(initial_m, m0);
        simulator.set_relaxation(DEFAULT_MRI_T1, DEFAULT_MRI_T2);
        simulator.set_b_field(Vector3::new(0.0, 0.0, DEFAULT_MRI_BZ));
        let solver = RungeKutta4::new(&initial_m);

        let params = Arc::new(std::sync::RwLock::new(MriSharedParams {
            t1: DEFAULT_MRI_T1,
            t2: DEFAULT_MRI_T2,
            b_field: Vector3::new(0.0, 0.0, DEFAULT_MRI_BZ),
            time_scale: DEFAULT_MRI_TIME_SCALE,
        }));

        let runner = MriRunner::new(Arc::clone(&params), initial_m, m0);
        let worker = BackgroundWorker::new(runner);
        let mut callout_manager = CalloutManager::new();
        let pulse_config = RfPulseConfig::default();
        sync_mri_callouts(
            &mut callout_manager,
            MriPulseMode::ContinuousField,
            m0,
            DEFAULT_MRI_T2,
            &pulse_config,
            0.0,
            initial_m,
        );

        let latest_sonification = super::audio_mapping::mri_bloch_frame(
            initial_m,
            m0,
            Vector3::new(0.0, 0.0, DEFAULT_MRI_BZ),
            0.0,
        );

        Self {
            simulator,
            solver,
            time_scale: DEFAULT_MRI_TIME_SCALE,
            current_time: 0.0,
            history: VecDeque::new(),
            max_history: crate::math_commons::registry::MAX_ITERATIONS,
            mx_points: Vec::new(),
            my_points: Vec::new(),
            mz_points: Vec::new(),
            params,
            worker,
            audio_settings: crate::audio::AcousticSettings::default(),
            twin: None,
            branch_engine: crate::framework::CounterfactualBranchEngine::with_delta(0.0),
            callout_manager,
            pulse_config,
            pulse_workspace: MriPulseWorkspace::default(),
            latest_sonification,
            fault_notified: false,
            active_challenge: None,
            theory: MriBlochTheory,
        }
    }
}

impl MriTool {
    /// Repopulates cached plot point buffers from `history` while preserving allocated capacity.
    pub fn update_plot_buffers(&mut self) {
        self.mx_points.clear();
        self.my_points.clear();
        self.mz_points.clear();
        self.mx_points.reserve(self.history.len());
        self.my_points.reserve(self.history.len());
        self.mz_points.reserve(self.history.len());
        for (t, m) in &self.history {
            self.mx_points.push(PlotPoint::new(*t, m.x));
            self.my_points.push(PlotPoint::new(*t, m.y));
            self.mz_points.push(PlotPoint::new(*t, m.z));
        }
        sync_mri_callouts(
            &mut self.callout_manager,
            self.pulse_config.mode,
            self.simulator.m0,
            self.simulator.t2,
            &self.pulse_config,
            self.current_time,
            self.simulator.magnetization,
        );
    }

    /// Restores factory default `t1`, `t2`, `b_field`, and `time_scale` and resets magnetization to `(M0, 0, 0)`.
    pub fn reset(&mut self) {
        let default_b = Vector3::new(0.0, 0.0, DEFAULT_MRI_BZ);
        self.simulator.t1 = DEFAULT_MRI_T1;
        self.simulator.t2 = DEFAULT_MRI_T2;
        self.simulator.b_field = default_b;
        self.time_scale = DEFAULT_MRI_TIME_SCALE;
        {
            let mut p = self.params.write().unwrap_or_else(|e| e.into_inner());
            p.t1 = DEFAULT_MRI_T1;
            p.t2 = DEFAULT_MRI_T2;
            p.b_field = default_b;
            p.time_scale = DEFAULT_MRI_TIME_SCALE;
        }
        let initial_m = Vector3::new(self.simulator.m0, 0.0, 0.0);
        self.simulator.magnetization = initial_m;
        self.current_time = 0.0;
        self.history.clear();
        self.mx_points.clear();
        self.my_points.clear();
        self.mz_points.clear();
        self.twin = None;
        self.branch_engine.clear();
        if self.active_challenge.is_none() {
            self.pulse_config = RfPulseConfig::default();
        }
        self.pulse_workspace.playhead_playing = false;
        self.pulse_workspace.playhead_idx = super::pulse::MRI_PULSE_SAMPLES - 1;
        self.fault_notified = false;
        let params = Arc::clone(&self.params);
        let m0 = self.simulator.m0;
        self.worker
            .reset_or_respawn(|| MriRunner::new(params, initial_m, m0));
        if !self.pulse_config.mode.is_continuous() {
            self.recompute_pulse_sequence();
        } else {
            sync_mri_callouts(
                &mut self.callout_manager,
                MriPulseMode::ContinuousField,
                m0,
                self.simulator.t2,
                &self.pulse_config,
                0.0,
                initial_m,
            );
        }
        self.latest_sonification = self.current_sonification_frame();
    }

    pub(super) fn apply_worker_state(&mut self, target_state: SimWorkerState) {
        if target_state == SimWorkerState::Running {
            if !self.worker.is_running() {
                let _ = self.worker.send_command(SimCommand::Start);
            }
        } else if self.worker.is_running() {
            let _ = self.worker.send_command(SimCommand::Pause);
        }
    }
}

impl InteractiveTool for MriTool {
    fn name(&self) -> &'static str {
        "MRI Bloch Relaxation"
    }

    fn domain(&self) -> &'static str {
        "mri"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui) {
        self.show_ui_inside(ui);
    }

    fn theory(&self) -> &dyn TheoryDescribable {
        &self.theory
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            challenge: Some(self),
            exporter: Some(self),
            stepping: Some(self),
            sonifier: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for MriTool {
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
    fn sonifier_mut(&mut self) -> Option<&mut dyn crate::framework::ToolSonifier> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for MriTool {
    fn state_revision(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.simulator.t1.to_bits().hash(&mut h);
        self.simulator.t2.to_bits().hash(&mut h);
        self.simulator.b_field.x.to_bits().hash(&mut h);
        self.simulator.b_field.y.to_bits().hash(&mut h);
        self.simulator.b_field.z.to_bits().hash(&mut h);
        self.time_scale.to_bits().hash(&mut h);
        self.audio_settings.gain.to_bits().hash(&mut h);
        self.audio_settings.pitch_scale.to_bits().hash(&mut h);
        std::mem::discriminant(&self.worker.state()).hash(&mut h);
        if let Some(ref twin) = self.twin {
            true.hash(&mut h);
            twin.fork_step.hash(&mut h);
            twin.delta_x.to_bits().hash(&mut h);
            twin.spin_echo.is_some().hash(&mut h);
        } else {
            false.hash(&mut h);
        }
        self.pulse_config.mode.hash(&mut h);
        self.pulse_config.b1_amp.to_bits().hash(&mut h);
        self.pulse_config.duration_tau.to_bits().hash(&mut h);
        self.pulse_config.phase_deg.to_bits().hash(&mut h);
        self.pulse_config.detuning_hz.to_bits().hash(&mut h);
        self.pulse_config.echo_time_te.to_bits().hash(&mut h);
        self.active_challenge.hash(&mut h);
        h.finish().max(1)
    }

    fn save_state(&self) -> Option<String> {
        self.serialize_mri_state()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), String> {
        self.deserialize_mri_state(state)
    }

    fn has_finite_parameters(&self) -> bool {
        self.simulator.t1.is_finite()
            && self.simulator.t2.is_finite()
            && self.simulator.b_field.x.is_finite()
            && self.simulator.b_field.y.is_finite()
            && self.simulator.b_field.z.is_finite()
            && self.time_scale.is_finite()
            && self.pulse_config.validate().is_ok()
    }

    fn runtime_divergence_status(&self) -> Option<crate::framework::DiagnosticReport> {
        crate::async_sim::ui::worker_divergence_status(
            self.worker.state(),
            self.worker.diagnostic_report(),
        )
    }

    fn apply_runtime_recovery(&mut self, _action: crate::framework::RecoveryAction) -> bool {
        self.reset();
        true
    }
}

impl crate::framework::ToolChallengeHost for MriTool {
    fn apply_challenge(&mut self, challenge_id: Option<&str>) -> Result<(), String> {
        self.set_mri_challenge(challenge_id)
    }

    fn active_challenge_id(&self) -> Option<&'static str> {
        self.active_challenge
    }

    fn evaluate_challenge(&self) -> Option<ChallengeEvaluation> {
        self.eval_mri_challenge()
    }
}

impl crate::framework::ToolExporter for MriTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot().with_audio()
    }

    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        self.collect_mri_export_datasets()
    }
}

impl crate::framework::ToolStepping for MriTool {
    fn set_suspended(&mut self, suspended: bool) {
        self.worker.set_suspended(suspended);
    }

    fn counterfactual_snapshot(&self) -> Option<crate::framework::DivergenceSnapshot> {
        self.branch_engine.active_snapshot.clone()
    }

    fn apply_counterfactual_action(
        &mut self,
        action: crate::framework::BranchControlAction,
    ) -> bool {
        self.apply_mri_branch_action(action)
    }

    fn step_simulation(&mut self) {
        if !self.pulse_config.mode.is_continuous() {
            self.recompute_pulse_sequence();
            return;
        }
        if self.history.is_empty() {
            self.history
                .push_back((self.current_time, self.simulator.magnetization));
        }
        let dt = 0.01;
        let next_t = self.current_time + dt;
        if let Some(ref mut twin) = self.twin {
            twin.step_branch_a(next_t, dt, self.max_history);
        }
        let used_echo = self.twin.as_mut().is_some_and(|twin| {
            twin.step_branch_b_spin_echo(&mut self.simulator, &mut self.solver, dt)
        });
        if !used_echo {
            step_bloch_rotating_frame(&mut self.simulator, &mut self.solver, dt, 0.0);
        }
        self.current_time = next_t;
        if self.history.len() >= self.max_history {
            self.history.pop_front();
        }
        self.history
            .push_back((self.current_time, self.simulator.magnetization));
        if let Some(ref mut twin) = self.twin {
            twin.observe_lockstep(self.current_time, self.simulator.magnetization);
        }
        self.latest_sonification = self.current_sonification_frame();
        self.update_plot_buffers();
        self.sync_mri_branch_engine();
    }
}

impl crate::framework::ToolSonifier for MriTool {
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

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "MriTool",
        display_name: "MRI Bloch Relaxation",
        domain: "mri",
        tags: &[
            "mri",
            "bloch",
            "t1",
            "t2",
            "larmor",
            "magnetization",
            "nuclear induction",
        ],
        legacy_aliases: &[],
        module_tokens: &[],
        paper_tokens: &[],
        default_priority: 1,
        build: || Box::new(MriTool::default()),
    }
}
