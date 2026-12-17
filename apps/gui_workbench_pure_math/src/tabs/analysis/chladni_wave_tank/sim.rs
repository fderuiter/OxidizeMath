//! Domain mask assembly, physics stepping, and spectral/contour analysis refresh for [`super::ChladniWaveTankTool`].

use oxidizemath::pure_math::analysis::pde::wave_2d::{
    apply_circular_drumhead_mask, apply_multi_slit_barrier, apply_sponge_layer, BoundaryMode2D,
    DriverConfig2D, Wave2DParams, Wave2DSolver,
};

use super::{eigenmodes, presets, sculpt, ChladniWaveTankTool, TankPreset, GRID_SIZE};

impl ChladniWaveTankTool {
    #[oxidizemath::verified_engine::verified]
    #[doc(hidden)]
    pub fn apply_preset(&mut self, preset: TankPreset) {
        self.sculpt.sculpt_mask.fill(0);
        self.state = presets::default_state_for_preset(preset);
        self.active_mode = eigenmodes::default_mode_for_preset(preset);
        self.refractive.sync_from_state(&self.state);
        self.playback.state_rev = self.playback.state_rev.wrapping_add(1);
        let warmup = match preset {
            TankPreset::DoubleSlitInterference | TankPreset::AcousticLens => 24,
            TankPreset::SquareChladniPlate | TankPreset::CircularDrumhead => 6,
        };
        self.rebuild_domain_and_warmup(warmup);
    }

    pub(crate) fn rebuild_domain_and_warmup(&mut self, warmup_steps: usize) {
        let cell_spacing = if self.state.barrier_enabled
            || self.state.lens_enabled
            || self.state.boundary == BoundaryMode2D::Sponge
        {
            1.0
        } else {
            1.0 / ((GRID_SIZE - 1) as f64)
        };
        if (self.solver.dx() - cell_spacing).abs() > 1.0e-12 {
            self.solver = Wave2DSolver::new(GRID_SIZE, GRID_SIZE, cell_spacing, cell_spacing);
        } else {
            self.solver.reset_all();
        }
        self.rebuild_masks();
        eigenmodes::seed_eigenmode_field(
            &mut self.solver,
            &self.state,
            self.active_mode.0,
            self.active_mode.1,
        );
        self.sand.reseed(
            self.state.rng_seed,
            GRID_SIZE,
            GRID_SIZE,
            &self.solver.wall_mask,
        );
        if warmup_steps > 0 {
            for _ in 0..warmup_steps {
                self.advance_physics_step();
            }
            self.refresh_analysis_outputs();
        } else {
            self.playback.analysis_dirty = true;
        }
    }

    #[doc(hidden)]
    pub fn rebuild_masks(&mut self) {
        self.solver.wall_mask.fill(1.0);
        self.solver.sponge_mask.fill(0.0);
        self.solver.wave_speed_mask.fill(1.0);

        if self.state.preset == TankPreset::CircularDrumhead {
            apply_circular_drumhead_mask(&mut self.solver.wall_mask, GRID_SIZE, GRID_SIZE, 0.45);
        }
        if self.state.boundary == BoundaryMode2D::Sponge {
            apply_sponge_layer(&mut self.solver.sponge_mask, GRID_SIZE, GRID_SIZE, 12, 1.8);
        }
        presets::apply_clamp_pins(&mut self.solver.wall_mask, &self.state);
        if self.state.barrier_enabled {
            apply_multi_slit_barrier(
                &mut self.solver.wall_mask,
                GRID_SIZE,
                GRID_SIZE,
                self.state.barrier_x,
                2,
                self.state.slit_count,
                self.state.slit_width,
                self.state.slit_separation,
            );
        }
        if self.state.lens_enabled {
            self.apply_active_lens_mask();
        }
        #[cfg(feature = "quantum")]
        self.metamaterial.apply_ast_to_wave_speed_mask(
            &mut self.solver.wave_speed_mask,
            GRID_SIZE,
            GRID_SIZE,
        );
        sculpt::replay_sculpt_mask_on_solver(&self.sculpt.sculpt_mask, &mut self.solver);
    }

    pub(crate) fn advance_physics_step(&mut self) {
        let start = crate::web_io::PlatformInstant::now();
        let params = self.pde_params();
        let driver = self.driver_config();
        let det_col = Some(self.state.detector_x.min(GRID_SIZE - 2));
        self.playback.last_substeps =
            self.solver
                .step_driven(&params, &driver, self.state.time_step, det_col);
        if self.state.show_sand_particles {
            self.sand.step(
                self.solver.energy_field(),
                &self.solver.wall_mask,
                GRID_SIZE,
                GRID_SIZE,
                14.0,
                0.30,
                0.15,
            );
        }
        self.playback.last_step_ms = start.elapsed().as_secs_f64() * 1_000.0;
    }

    pub(crate) fn refresh_analysis_outputs(&mut self) {
        self.playback.analysis_dirty = false;
        self.spectral.latest_probe = self
            .solver
            .sample_probe(self.state.pickup_x, self.state.pickup_y);
        self.solver
            .read_detector_profile(self.state.detector_x, &mut self.spectral.detector_buf);
        self.spectral
            .fft
            .compute_spectrum(self.solver.displacement());
        self.spectral.active_peak_count =
            self.spectral.fft.top_peaks(&mut self.spectral.modal_peaks);
        self.spectral.dominant_peak = self.spectral.modal_peaks[0];
        self.spectral.fft.compute_radial_profile(
            &mut self.spectral.radial_spectrum,
            &mut self.spectral.radial_counts,
        );
        super::sonification::update_sonification_frame(self);
        if self.state.show_nodal_contours {
            let field = if self.state.driver_enabled && !self.state.line_source {
                self.solver.modal_field()
            } else {
                self.solver.displacement()
            };
            self.spectral.contours.extract_zero_contours(
                field,
                &self.solver.wall_mask,
                GRID_SIZE,
                GRID_SIZE,
                1.0e-5,
            );
        }
    }

    pub(crate) fn pde_params(&self) -> Wave2DParams {
        super::sculpt_codec::pde_params(self)
    }

    pub(crate) fn driver_config(&self) -> DriverConfig2D {
        super::sculpt_codec::driver_config(self)
    }

    #[cfg(test)]
    pub(crate) fn select_eigenmode(&mut self, m: usize, n: usize) {
        super::eigenmodes::select_eigenmode(self, m, n);
    }

    pub(super) fn trigger_mallet_pulse(
        &mut self,
        nx: f64,
        ny: f64,
        sigma: f64,
        amplitude: f64,
        impulse: f32,
    ) {
        super::sonification::trigger_mallet_pulse(self, nx, ny, sigma, amplitude, impulse);
    }

    pub(crate) fn enforce_chladni_challenge_locks(&mut self) {
        super::challenge::enforce_chladni_challenge_locks(self);
    }

    pub(crate) fn set_chladni_challenge(
        &mut self,
        challenge_id: Option<&str>,
    ) -> Result<(), String> {
        super::challenge::set_chladni_challenge(self, challenge_id)
    }

    #[cfg(all(test, feature = "quantum"))]
    pub(crate) fn stamp_bravais_crystal(&mut self) {
        super::metamaterial::stamp_bravais_crystal(self);
    }

    #[cfg(all(test, feature = "quantum"))]
    pub(crate) fn stamp_ast_potential_to_sculpt(&mut self) {
        super::metamaterial::stamp_ast_potential_to_sculpt(self);
    }
}
