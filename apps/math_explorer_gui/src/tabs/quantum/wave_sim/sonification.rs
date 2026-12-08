//! Periodic-wave modal sonification helpers and WAV frame sampling for [`crate::tabs::quantum::wave_sim::WaveSimulatorTool`].
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{WaveRunner, WaveSimulatorTool};
use crate::framework::ToolPersistence as _;
use crate::framework::ToolSonifier as _;
use crate::framework::ToolStepping as _;
use std::sync::{atomic::AtomicUsize, Arc};

impl WaveRunner {
    pub(crate) fn refresh_sonification(&mut self, dt: f64) {
        let modes = self.psi.project_spatial_modes::<8>();
        self.sonification = crate::audio::mappings::quantum_wavepacket_frame(
            &modes,
            &mut self.prev_mode_phases,
            dt.max(1.0e-4),
        );
    }

    /// Current modal sonification frame emitted by the quantum wavepacket.
    #[must_use]
    pub(crate) const fn sonification_frame(&self) -> crate::audio::SonificationFrame {
        self.sonification
    }

    pub(crate) const fn active_sonification_frame(&self) -> crate::audio::SonificationFrame {
        if self.diverged {
            crate::audio::SonificationFrame::silent()
        } else {
            self.sonification
        }
    }
}

impl WaveSimulatorTool {
    pub(super) fn sample_wave_sonification_frames(
        &self,
        num_frames: usize,
    ) -> Vec<crate::audio::SonificationFrame> {
        let count = num_frames.max(1);
        let mut runner = WaveRunner::new_with_counter(
            Arc::clone(&self.shared_config),
            Arc::new(AtomicUsize::new(0)),
        );
        let sub_steps = self.steps_per_frame.clamp(1, 20);
        let dt = self.dt;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            for _ in 0..sub_steps {
                runner.step_with_dt(dt);
            }
            out.push(runner.sonification_frame().sanitize());
        }
        out
    }

    pub(super) fn build_wave_compute_wgsl(&self) -> Result<String, String> {
        use super::presets::{WavePotentialPreset, GRID_POINTS, GRID_X_MAX, GRID_X_MIN};
        use crate::framework::shader_foundry::{
            emit_quantum_wave_compute_wgsl, QuantumWaveComputeSpec,
        };
        use math_commons::ast::{parse_equation, Expr};
        let owned_expr: Option<Expr> = match self.preset {
            WavePotentialPreset::InfiniteWell => parse_equation("0.0").ok().map(|(_, e)| e),
            WavePotentialPreset::HarmonicOscillator => {
                parse_equation("0.5 * x^2").ok().map(|(_, e)| e)
            }
            _ => None,
        };
        let mut params = Vec::new();
        let potential_expr = match self.preset {
            WavePotentialPreset::InfiniteWell | WavePotentialPreset::HarmonicOscillator => {
                owned_expr.as_ref()
            }
            WavePotentialPreset::RectangularBarrier | WavePotentialPreset::DoubleBarrier => None,
            WavePotentialPreset::Custom => {
                for (name, val) in self.math_input.params_map() {
                    if !matches!(name.as_str(), "x" | "v0" | "width") {
                        params.push((name, val));
                    }
                }
                Some(self.math_input.expr().unwrap_or(&self.last_valid_expr))
            }
        };
        emit_quantum_wave_compute_wgsl(&QuantumWaveComputeSpec {
            grid_points: GRID_POINTS as u32,
            domain: [GRID_X_MIN, GRID_X_MAX],
            dt: self.dt,
            v0: self.v0,
            width: self.width,
            potential_expr,
            params,
        })
    }
}

#[cfg(test)]
mod sonification_tests {
    use super::super::{WavePotentialPreset, WaveSimulatorTool};
    use crate::framework::InteractiveTool;
    use crate::framework::ToolPersistence as _;
    use crate::framework::ToolSonifier as _;
    use crate::framework::ToolStepping as _;

    #[test]
    fn test_wave_simulator_sonification_and_audio_roundtrip() {
        let mut tool = WaveSimulatorTool::new();
        tool.preset = WavePotentialPreset::Custom;
        tool.math_input.set_expression("v0 * cos(x)^2");
        tool.last_valid_expr = tool.math_input.expr().unwrap().clone();
        tool.set_acoustic_settings(crate::audio::AcousticSettings {
            gain: 0.68,
            pitch_scale: 1.35,
        });
        tool.sync_config_and_reset(None);
        tool.step_simulation();

        let live_frame = tool.sonification_frame().expect("sonification frame");
        assert!(live_frame.is_audible());
        assert!(live_frame.custom_harmonics.is_some());

        let saved = tool.save_state().expect("save wave simulator state");
        assert!(saved.len() < crate::url_state::MAX_DECODED_URL_STATE_BYTES);
        let mut restored = WaveSimulatorTool::new();
        restored
            .try_load_state(&saved)
            .expect("load wave simulator state");
        assert_eq!(restored.preset, WavePotentialPreset::Custom);
        assert!((restored.acoustic_settings().gain - 0.68).abs() < 1e-5);
        assert!((restored.acoustic_settings().pitch_scale - 1.35).abs() < 1e-5);
    }
}

impl crate::framework::ToolSonifier for WaveSimulatorTool {
    fn sonification_frame(&self) -> Option<crate::audio::SonificationFrame> {
        use crate::framework::ToolPersistence;
        if !self.has_finite_parameters() {
            return Some(crate::audio::SonificationFrame::silent());
        }
        Some(self.latest_sonification.sanitize())
    }

    fn acoustic_settings(&self) -> crate::audio::AcousticSettings {
        self.audio_settings
    }

    fn set_acoustic_settings(&mut self, settings: crate::audio::AcousticSettings) {
        self.audio_settings = settings.sanitized();
    }

    fn sample_sonification_frames(
        &mut self,
        num_frames: usize,
    ) -> Vec<crate::audio::SonificationFrame> {
        self.sample_wave_sonification_frames(num_frames)
    }
}
