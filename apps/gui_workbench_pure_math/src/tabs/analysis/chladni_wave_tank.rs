#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

// [cite:graph_parameters_rust]

use std::collections::BTreeMap;

use eframe::egui;
use egui_plot::ExportPrimitive;
use oxidizemath::pure_math::analysis::pde::wave_2d::{
    BoundaryMode2D, ChladniSandSystem, MarchingSquares2D, SpectralAnalyzer2D, SpectralPeak2D,
    Wave2DMedium, Wave2DSolver, WaveProbeSample,
};

use crate::async_sim::atlas::ParameterAtlasController;
use crate::framework::{
    CalloutManager, CalloutSpec, ChallengeEvaluation, ExportCapabilities, InteractionContext,
    InteractiveTool, SpatialBrushKit, ToolStateBounds,
};

pub(crate) mod atlas;
mod canvas;
pub(crate) mod challenge;
mod eigenmodes;
mod export;
pub(crate) mod lock_in;
#[cfg(feature = "quantum")]
mod metamaterial;
mod presets;
#[doc(hidden)]
pub mod refractive;
mod sculpt;
mod sculpt_codec;
mod sim;
mod sonification;
mod ui;
mod ui_readouts;

#[doc(hidden)]
pub use refractive::RefractiveMode;

#[cfg(test)]
mod atlas_tests;
#[cfg(test)]
mod modal_and_lens_tests;
#[cfg(test)]
mod tests;
#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests;
#[cfg(test)]
mod workbench_tests;

#[doc(hidden)]
pub const GRID_SIZE: usize = 128;
pub(crate) const SAND_COUNT: usize = 4_000;
pub(crate) const FREQ_MIN: f64 = 0.02;
pub(crate) const FREQ_MAX: f64 = 40.0;
pub(crate) const AMP_MIN: f64 = 0.0;
pub(crate) const AMP_MAX: f64 = 200.0;
pub(crate) const SPEED_MIN: f64 = 0.0;
pub(crate) const SPEED_MAX: f64 = 5.0;
pub(crate) const STIFFNESS_MIN: f64 = 0.0;
pub(crate) const STIFFNESS_MAX: f64 = 0.05;
pub(crate) const DAMPING_MIN: f64 = 0.0;
pub(crate) const DAMPING_MAX: f64 = 5.0;
pub(crate) const DT_MIN: f64 = 1.0e-4;
pub(crate) const DT_MAX: f64 = 0.65;
pub(crate) const SLIT_SEP_MIN: f64 = 6.0;
pub(crate) const SLIT_SEP_MAX: f64 = 64.0;
pub(crate) const REFRACTIVE_MIN: f64 = 0.6;
pub(crate) const REFRACTIVE_MAX: f64 = 3.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[doc(hidden)]
pub enum TankPreset {
    SquareChladniPlate,
    CircularDrumhead,
    DoubleSlitInterference,
    AcousticLens,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[doc(hidden)]
pub enum ClampLayout {
    None,
    CenterPin,
    QuadSymmetry,
    EdgeMidpoints,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[doc(hidden)]
pub enum WaveColormap {
    PerceptualThermal,
    BipolarPhase,
    WcagHighContrast,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[doc(hidden)]
pub enum SecondaryPlotMode {
    DetectorCrossSection,
    RadialFftSpectrum,
    PhononDispersion,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
#[doc(hidden)]
pub struct ChladniWaveTankState {
    pub preset: TankPreset,
    pub medium: Wave2DMedium,
    pub boundary: BoundaryMode2D,
    pub clamp_layout: ClampLayout,
    pub colormap: WaveColormap,
    pub secondary_plot: SecondaryPlotMode,
    pub wave_speed: f64,
    pub plate_stiffness: f64,
    pub damping: f64,
    pub time_step: f64,
    pub driver_enabled: bool,
    pub line_source: bool,
    pub driver_x: f64,
    pub driver_y: f64,
    pub driver_frequency: f64,
    pub driver_amplitude: f64,
    pub barrier_enabled: bool,
    pub slit_count: usize,
    pub slit_width: usize,
    pub slit_separation: f64,
    pub barrier_x: usize,
    pub detector_x: usize,
    pub lens_enabled: bool,
    pub refractive_index: f64,
    pub lens_aperture: f64,
    pub show_nodal_contours: bool,
    pub show_sand_particles: bool,
    pub rng_seed: u64,
    #[serde(default, skip_serializing_if = "atlas::is_false")]
    pub atlas_visible: bool,
    #[serde(
        default = "atlas::default_chladni_atlas_axes",
        skip_serializing_if = "atlas::is_default_chladni_atlas_axes"
    )]
    pub atlas_axes: [String; 2],
    #[serde(
        default = "presets::default_pickup_x",
        skip_serializing_if = "presets::is_default_pickup_x"
    )]
    pub pickup_x: f64,
    #[serde(
        default = "presets::default_pickup_y",
        skip_serializing_if = "presets::is_default_pickup_y"
    )]
    pub pickup_y: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sculpt_rle: Vec<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub custom_clamps: Vec<[f64; 2]>,
    #[serde(default, skip_serializing_if = "RefractiveMode::is_default")]
    pub refractive_mode: RefractiveMode,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub refractive_expr: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub refractive_params: BTreeMap<String, f64>,
}

pub(super) struct ChladniSculptState {
    pub(super) sculpt_mask: Vec<u8>,
    pub(super) brush_kit: SpatialBrushKit,
    pub(super) last_brush_grid_pos: Option<[f64; 2]>,
    pub(super) pickup_drag_mode: bool,
}

pub(super) struct ChladniSpectralState {
    pub(super) fft: SpectralAnalyzer2D,
    pub(super) contours: MarchingSquares2D,
    pub(super) detector_buf: Vec<f64>,
    pub(super) radial_spectrum: Vec<f64>,
    pub(super) radial_counts: Vec<usize>,
    pub(super) modal_peaks: [SpectralPeak2D; 8],
    pub(super) active_peak_count: usize,
    pub(super) dominant_peak: SpectralPeak2D,
    pub(super) latest_probe: WaveProbeSample,
}

pub(super) struct ChladniRenderState {
    pub(super) rgba_pixels: Vec<egui::Color32>,
    pub(super) texture: Option<egui::TextureHandle>,
    pub(super) callout_manager: CalloutManager,
}

#[doc(hidden)]
pub struct ChladniPlaybackState {
    pub(super) paused: bool,
    pub(super) last_reduced_motion: bool,
    pub(super) steps_per_frame: usize,
    pub(super) last_step_ms: f64,
    pub(super) last_substeps: usize,
    #[doc(hidden)]
    pub state_rev: u64,
    pub(super) analysis_dirty: bool,
    pub(super) active_challenge: Option<&'static str>,
}

/// `ChladniWaveTankTool` (a struct).
pub struct ChladniWaveTankTool {
    #[doc(hidden)]
    pub state: ChladniWaveTankState,
    active_mode: (usize, usize),
    #[doc(hidden)]
    pub refractive: refractive::RefractiveSandbox,
    audio: sonification::ChladniSonificationState,
    #[doc(hidden)]
    pub solver: Wave2DSolver,
    sand: ChladniSandSystem,
    #[cfg(feature = "quantum")]
    metamaterial: metamaterial::MetamaterialWorkbench,
    atlas: ParameterAtlasController,
    sculpt: ChladniSculptState,
    spectral: ChladniSpectralState,
    render: ChladniRenderState,
    #[doc(hidden)]
    pub playback: ChladniPlaybackState,
}

impl Default for ChladniWaveTankTool {
    fn default() -> Self {
        let state = presets::default_state_for_preset(TankPreset::SquareChladniPlate);
        let solver = Wave2DSolver::new_unit_square(GRID_SIZE);
        let sand = ChladniSandSystem::new(
            SAND_COUNT,
            state.rng_seed,
            GRID_SIZE,
            GRID_SIZE,
            &solver.wall_mask,
        );
        let active_mode = eigenmodes::default_mode_for_preset(state.preset);
        let mut tool = Self {
            state,
            active_mode,
            refractive: refractive::RefractiveSandbox::new(),
            audio: sonification::ChladniSonificationState::default(),
            solver,
            sand,
            #[cfg(feature = "quantum")]
            metamaterial: metamaterial::MetamaterialWorkbench::default(),
            atlas: ParameterAtlasController::new(atlas::CHLADNI_ATLAS_AXIS_PAIRS.to_vec()),
            sculpt: ChladniSculptState {
                sculpt_mask: vec![0_u8; GRID_SIZE * GRID_SIZE],
                brush_kit: sculpt::default_chladni_brush_kit(),
                last_brush_grid_pos: None,
                pickup_drag_mode: false,
            },
            spectral: ChladniSpectralState {
                fft: SpectralAnalyzer2D::new(GRID_SIZE, GRID_SIZE),
                contours: MarchingSquares2D::new(8_192),
                detector_buf: vec![0.0; GRID_SIZE],
                radial_spectrum: vec![0.0; GRID_SIZE / 2],
                radial_counts: vec![0; GRID_SIZE / 2],
                modal_peaks: [SpectralPeak2D::default(); 8],
                active_peak_count: 0,
                dominant_peak: SpectralPeak2D::default(),
                latest_probe: WaveProbeSample::default(),
            },
            render: ChladniRenderState {
                rgba_pixels: vec![egui::Color32::BLACK; GRID_SIZE * GRID_SIZE],
                texture: None,
                callout_manager: CalloutManager::new(),
            },
            playback: ChladniPlaybackState {
                paused: false,
                last_reduced_motion: false,
                steps_per_frame: 2,
                last_step_ms: 0.0,
                last_substeps: 1,
                state_rev: 1,
                analysis_dirty: true,
                active_challenge: None,
            },
        };
        tool.rebuild_domain_and_warmup(0);
        tool
    }
}

impl InteractiveTool for ChladniWaveTankTool {
    fn name(&self) -> &'static str {
        "Wave Tank & 2D Chladni Plate"
    }

    fn domain(&self) -> &'static str {
        "analysis"
    }

    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        let reduced_motion = crate::app::theme::is_reduced_motion_active(parent_ui.ctx());
        if reduced_motion && !self.playback.last_reduced_motion {
            self.playback.paused = true;
        }
        self.playback.last_reduced_motion = reduced_motion;
        if !self.playback.paused {
            for _ in 0..self.playback.steps_per_frame {
                self.advance_physics_step();
            }
            self.refresh_analysis_outputs();
            parent_ui.ctx().request_repaint();
        } else if self.playback.analysis_dirty {
            self.refresh_analysis_outputs();
        }
        ui::draw_controls_panel(self, parent_ui);
        canvas::draw_central_workspace(self, parent_ui);
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            input: Some(self),
            persistence: Some(self),
            challenge: Some(self),
            exporter: Some(self),
            stepping: Some(self),
            any: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for ChladniWaveTankTool {
    fn input_mut(&mut self) -> Option<&mut dyn crate::framework::ToolInputTarget> {
        Some(self)
    }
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
    fn any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

impl crate::framework::ToolInputTarget for ChladniWaveTankTool {
    fn on_brush(&mut self, ctx: &InteractionContext) {
        if let Some(stroke) = ctx.brush_stroke {
            if self.playback.active_challenge.is_none() {
                self.apply_sculpt_stroke(stroke);
            }
        }
    }
}

impl crate::framework::ToolPersistence for ChladniWaveTankTool {
    fn state_revision(&self) -> u64 {
        self.playback.state_rev
    }

    fn state_bounds(&self) -> ToolStateBounds {
        ToolStateBounds::new(8_192, 6, 1_024)
    }

    fn has_finite_parameters(&self) -> bool {
        presets::is_valid_state(&self.state)
    }

    fn clamp_parameters(&mut self) -> bool {
        presets::clamp_state_fields(&mut self.state);
        self.playback.state_rev = self.playback.state_rev.wrapping_add(1);
        crate::audio::notify_solver_diverged();
        true
    }

    fn save_state(&self) -> Option<String> {
        self.serialize_chladni_state()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        self.state_bounds().validate_json(state)?;
        let parsed: ChladniWaveTankState = serde_json::from_str(state)
            .map_err(|e| format!("Invalid Chladni Wave Tank state JSON: {e}"))?;
        if !presets::is_valid_state(&parsed) {
            return Err("Chladni Wave Tank parameters out of finite valid bounds".into());
        }
        self.atlas
            .set_axis_keys(&parsed.atlas_axes[0], &parsed.atlas_axes[1])?;
        self.atlas.set_visible(parsed.atlas_visible);
        sculpt::decode_sculpt_rle_into(&parsed.sculpt_rle, &mut self.sculpt.sculpt_mask);
        self.state = parsed;
        self.enforce_chladni_challenge_locks();
        self.active_mode = eigenmodes::default_mode_for_preset(self.state.preset);
        self.refractive.sync_from_state(&self.state);
        self.playback.state_rev = self.playback.state_rev.wrapping_add(1);
        self.rebuild_domain_and_warmup(0);
        Ok(())
    }
}

impl crate::framework::ToolChallengeHost for ChladniWaveTankTool {
    fn apply_challenge(&mut self, challenge_id: Option<&str>) -> Result<(), crate::GuiError> {
        (self.set_chladni_challenge(challenge_id)).map_err(crate::GuiError::from)
    }

    fn active_challenge_id(&self) -> Option<&'static str> {
        self.playback.active_challenge
    }

    fn evaluate_challenge(&self) -> Option<ChallengeEvaluation> {
        challenge::eval_chladni_challenge(self)
    }

    fn observables(&self) -> Vec<(&'static str, f64)> {
        self.compute_observables()
    }

    fn sync_callouts(&mut self, callouts: &[CalloutSpec]) {
        self.render.callout_manager.sync_specs(callouts);
    }
}

impl crate::framework::ToolExporter for ChladniWaveTankTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot()
    }

    fn export_raster_image(&self) -> Option<egui::ColorImage> {
        Some(export::build_export_color_image(self))
    }

    fn export_plot_primitives(&self) -> Vec<ExportPrimitive> {
        export::build_export_primitives(self)
    }

    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        export::build_export_datasets(self)
    }
}

impl crate::framework::ToolStepping for ChladniWaveTankTool {
    fn step_simulation(&mut self) {
        self.advance_physics_step();
        self.refresh_analysis_outputs();
    }

    fn set_suspended(&mut self, suspended: bool) {
        self.atlas.set_suspended(suspended);
    }
}
