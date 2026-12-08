#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

// [cite:graph_parameters_rust]

use eframe::egui;
use egui_plot::commands::{CommandRegistryData, CommandTrigger};
use math_explorer::pure_math::analysis::pde::wave_2d::{
    young_double_slit_fringe_spacing, BoundaryMode2D, Wave2DMedium,
};

use super::*;
use crate::accessibility::{
    attach_accessible_label, labeled_bounded_drag_value, labeled_combo_box,
    register_scroll_area_a11y,
};
use crate::framework::bounded_drag_value;
use crate::reflective_ui::render_copyable_metric;

impl ChladniWaveTankTool {
    pub(super) fn draw_controls_panel(&mut self, parent_ui: &mut egui::Ui) {
        self.register_shortcuts(parent_ui.ctx());
        let panel_id = crate::framework::scoped_panel_id(parent_ui, "chladni_wave_tank_controls");
        crate::framework::PaneSidePanel::left(panel_id).show_inside(parent_ui, |ui| {
            let scroll = egui::ScrollArea::vertical().show(ui, |ui| {
                ui.heading("Wave Tank & Plate");
                ui.separator();
                self.draw_preset_and_transport_controls(ui);
                ui.separator();
                self.draw_sonification_section(ui);
                ui.separator();
                self.draw_sculpt_controls(ui);
                #[cfg(feature = "physics")]
                {
                    ui.separator();
                    self.draw_physics_metamaterial_controls(ui);
                }
                ui.separator();
                self.draw_medium_and_clamp_controls(ui);
                ui.separator();
                self.draw_driver_controls(ui);
                ui.separator();
                self.draw_optics_and_barrier_controls(ui);
                ui.separator();
                self.draw_visual_and_metric_readouts(ui);
            });
            register_scroll_area_a11y(ui.ctx(), scroll.id, "Wave tank controls", true, false);
        });
    }

    fn register_shortcuts(&self, ctx: &egui::Context) {
        CommandRegistryData::register(
            ctx,
            "Chladni Wave Tank: Inject Pulse",
            "Inject a localized Gaussian wave pulse at the active driver coordinates",
            CommandTrigger::Shortcut(egui::Modifiers::NONE, egui::Key::Enter),
            true,
            "Analysis & Calculus",
        );
    }

    fn draw_preset_and_transport_controls(&mut self, ui: &mut egui::Ui) {
        let mut selected = self.state.preset;
        let combo =
            egui::ComboBox::from_id_salt("chladni_preset_selector").selected_text(selected.label());
        labeled_combo_box(ui, "Starter Preset:", combo, |ui| {
            for p in [
                TankPreset::SquareChladniPlate,
                TankPreset::CircularDrumhead,
                TankPreset::DoubleSlitInterference,
                TankPreset::AcousticLens,
            ] {
                ui.selectable_value(&mut selected, p, p.label());
            }
        });
        if selected != self.state.preset && self.playback.active_challenge.is_none() {
            self.apply_preset(selected);
        }

        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            let play_label = if self.playback.paused {
                "▶ Play"
            } else {
                "⏸ Pause"
            };
            if ui.button(play_label).clicked() {
                self.playback.paused = !self.playback.paused;
                if self.playback.paused {
                    crate::audio::notify_playback_paused();
                }
            }
            if ui.button("⏭ Step").clicked() {
                self.advance_physics_step();
                self.refresh_analysis_outputs();
            }
            if ui.button("💥 Pulse").clicked() {
                self.trigger_mallet_pulse(
                    self.state.driver_x,
                    self.state.driver_y,
                    0.045,
                    1.0,
                    1.0,
                );
            }
            if ui.button("↺ Reset").clicked() {
                crate::audio::notify_playback_reset();
                self.rebuild_domain_and_warmup(12);
            }
            let _ = self.atlas.show_toggle_button(ui);
        });
        if self.playback.active_challenge.is_some() {
            ui.small(
                "🔒 Challenge active: Center-pinned Neumann square plate (D = 0.0004) locked.",
            );
        }
    }

    fn draw_medium_and_clamp_controls(&mut self, ui: &mut egui::Ui) {
        let mut mask_dirty = false;
        let mut domain_dirty = false;
        let prev_med = self.state.medium;
        let med_combo =
            egui::ComboBox::from_id_salt("chladni_medium").selected_text(match self.state.medium {
                Wave2DMedium::AcousticWave => "2D Hyperbolic Wave",
                Wave2DMedium::BiharmonicPlate => "Kirchhoff-Love Biharmonic Plate",
            });
        labeled_combo_box(ui, "Governing PDE:", med_combo, |ui| {
            ui.selectable_value(
                &mut self.state.medium,
                Wave2DMedium::BiharmonicPlate,
                "Kirchhoff-Love Biharmonic Plate",
            );
            ui.selectable_value(
                &mut self.state.medium,
                Wave2DMedium::AcousticWave,
                "2D Hyperbolic Wave",
            );
        });
        mask_dirty |= self.state.medium != prev_med;

        let prev_bnd = self.state.boundary;
        let bnd_combo = egui::ComboBox::from_id_salt("chladni_boundary")
            .selected_text(format!("{:?}", self.state.boundary));
        labeled_combo_box(ui, "Perimeter Boundary:", bnd_combo, |ui| {
            for b in [
                BoundaryMode2D::Dirichlet,
                BoundaryMode2D::Neumann,
                BoundaryMode2D::Clamped,
                BoundaryMode2D::Sponge,
            ] {
                ui.selectable_value(&mut self.state.boundary, b, format!("{b:?}"));
            }
        });
        domain_dirty |= self.state.boundary != prev_bnd;

        mask_dirty |= self.draw_clamp_selector(ui);
        let param_changed = self.draw_pde_parameter_drags(ui);
        if domain_dirty {
            self.enforce_chladni_challenge_locks();
            self.playback.state_rev = self.playback.state_rev.wrapping_add(1);
            self.rebuild_domain_and_warmup(8);
        } else if mask_dirty {
            self.enforce_chladni_challenge_locks();
            self.playback.state_rev = self.playback.state_rev.wrapping_add(1);
            self.rebuild_masks();
            self.playback.analysis_dirty = true;
        } else if param_changed {
            self.enforce_chladni_challenge_locks();
            self.playback.state_rev = self.playback.state_rev.wrapping_add(1);
            self.playback.analysis_dirty = true;
        }
    }

    fn draw_clamp_selector(&mut self, ui: &mut egui::Ui) -> bool {
        let mut mask_dirty = false;
        let prev_clamp = self.state.clamp_layout;
        let combo = egui::ComboBox::from_id_salt("chladni_clamps")
            .selected_text(self.state.clamp_layout.label());
        labeled_combo_box(ui, "Plate Nodal Clamps:", combo, |ui| {
            for c in [
                ClampLayout::None,
                ClampLayout::CenterPin,
                ClampLayout::QuadSymmetry,
                ClampLayout::EdgeMidpoints,
            ] {
                ui.selectable_value(&mut self.state.clamp_layout, c, c.label());
            }
        });
        mask_dirty |= self.state.clamp_layout != prev_clamp;
        if !self.state.custom_clamps.is_empty()
            && ui
                .add(egui::Button::new("Clear Custom Pins").min_size(egui::vec2(24.0, 24.0)))
                .clicked()
        {
            self.state.custom_clamps.clear();
            mask_dirty = true;
        }
        mask_dirty
    }

    fn draw_pde_parameter_drags(&mut self, ui: &mut egui::Ui) -> bool {
        let mut param_changed = false;
        ui.horizontal(|ui| {
            param_changed |= labeled_bounded_drag_value(
                ui,
                "Wave Speed c:",
                &mut self.state.wave_speed,
                SPEED_MIN..=SPEED_MAX,
                0.05,
            )
            .changed();
        });
        ui.horizontal(|ui| {
            param_changed |= labeled_bounded_drag_value(
                ui,
                "Plate Stiffness D:",
                &mut self.state.plate_stiffness,
                STIFFNESS_MIN..=STIFFNESS_MAX,
                1.0e-5,
            )
            .changed();
        });
        ui.horizontal(|ui| {
            param_changed |= labeled_bounded_drag_value(
                ui,
                "Damping γ:",
                &mut self.state.damping,
                DAMPING_MIN..=DAMPING_MAX,
                0.01,
            )
            .changed();
        });
        ui.horizontal(|ui| {
            param_changed |= labeled_bounded_drag_value(
                ui,
                "Step Δt:",
                &mut self.state.time_step,
                DT_MIN..=DT_MAX,
                0.002,
            )
            .changed();
        });
        param_changed
    }

    fn draw_driver_controls(&mut self, ui: &mut egui::Ui) {
        let mut changed = false;
        ui.horizontal(|ui| {
            changed |= ui
                .checkbox(&mut self.state.driver_enabled, "Harmonic Driver")
                .changed();
            changed |= ui
                .checkbox(&mut self.state.line_source, "Plane-Wave Line")
                .changed();
        });
        ui.horizontal(|ui| {
            let freq_lbl = ui.label("Freq (Hz):");
            changed |= ui
                .add(
                    bounded_drag_value(
                        &mut self.state.driver_frequency,
                        FREQ_MIN..=FREQ_MAX,
                        0.001,
                    )
                    .fixed_decimals(3),
                )
                .labelled_by(freq_lbl.id)
                .changed();
            changed |= labeled_bounded_drag_value(
                ui,
                "Amp:",
                &mut self.state.driver_amplitude,
                AMP_MIN..=AMP_MAX,
                0.5,
            )
            .changed();
        });
        changed |= draw_unit_pair_drags(
            ui,
            "Driver (x, y):",
            &mut self.state.driver_x,
            &mut self.state.driver_y,
        );
        if ui
            .add(egui::Button::new("🎯 Lock Mode").min_size(egui::vec2(24.0, 24.0)))
            .clicked()
        {
            let ctx = ui.ctx().clone();
            let _ = self.snap_to_nearest_eigenmode(Some(&ctx));
        }
        changed |= draw_unit_pair_drags(
            ui,
            "Pickup (x, y):",
            &mut self.state.pickup_x,
            &mut self.state.pickup_y,
        );
        if changed {
            self.enforce_chladni_challenge_locks();
            self.playback.state_rev = self.playback.state_rev.wrapping_add(1);
            self.playback.analysis_dirty = true;
            self.solver.reset_detector();
        }
        if !self.state.line_source {
            ui.add_space(4.0);
            self.draw_eigenmode_lattice_ui(ui);
        }
    }

    fn draw_optics_and_barrier_controls(&mut self, ui: &mut egui::Ui) {
        let mut mask_changed = false;
        let prev_bar = self.state.barrier_enabled;
        let prev_lens = self.state.lens_enabled;
        ui.horizontal(|ui| {
            mask_changed |= ui
                .checkbox(&mut self.state.barrier_enabled, "Multi-Slit Wall")
                .changed();
            mask_changed |= ui
                .checkbox(&mut self.state.lens_enabled, "Acoustic Lens")
                .changed();
        });
        if self.state.barrier_enabled {
            mask_changed |= ui
                .add(egui::Slider::new(&mut self.state.slit_count, 1..=5).text("Slits"))
                .changed();
            mask_changed |= ui
                .add(egui::Slider::new(&mut self.state.slit_width, 1..=8).text("Slit Width"))
                .changed();
            ui.horizontal(|ui| {
                mask_changed |= labeled_bounded_drag_value(
                    ui,
                    "Slit Sep d:",
                    &mut self.state.slit_separation,
                    SLIT_SEP_MIN..=SLIT_SEP_MAX,
                    0.5,
                )
                .changed();
            });
        }
        if self.state.lens_enabled {
            mask_changed |= self.draw_refractive_controls(ui);
        }
        if ui
            .add(egui::Slider::new(&mut self.state.detector_x, 16..=118).text("Detector X"))
            .changed()
        {
            self.solver.reset_detector();
            self.playback.state_rev = self.playback.state_rev.wrapping_add(1);
        }
        if self.state.barrier_enabled != prev_bar || self.state.lens_enabled != prev_lens {
            self.playback.state_rev = self.playback.state_rev.wrapping_add(1);
            self.rebuild_domain_and_warmup(16);
        } else if mask_changed {
            self.playback.state_rev = self.playback.state_rev.wrapping_add(1);
            self.rebuild_masks();
            self.solver.reset_detector();
        }
    }

    fn draw_visual_and_metric_readouts(&mut self, ui: &mut egui::Ui) {
        let mut vis_changed = false;
        let cm_resp = egui::ComboBox::from_id_salt("chladni_colormap")
            .selected_text(self.state.colormap.label())
            .show_ui(ui, |ui| {
                for cm in [
                    WaveColormap::PerceptualThermal,
                    WaveColormap::BipolarPhase,
                    WaveColormap::WcagHighContrast,
                ] {
                    vis_changed |= ui
                        .selectable_value(&mut self.state.colormap, cm, cm.label())
                        .changed();
                }
            });
        attach_accessible_label(cm_resp.response, "Wave Colormap");
        ui.horizontal(|ui| {
            vis_changed |= ui
                .checkbox(&mut self.state.show_nodal_contours, "Nodal Contours")
                .changed();
            vis_changed |= ui
                .checkbox(&mut self.state.show_sand_particles, "Chladni Sand (4k)")
                .changed();
        });
        ui.horizontal(|ui| {
            if ui
                .add(egui::Button::new("Reseed Sand").min_size(egui::vec2(24.0, 24.0)))
                .clicked()
            {
                self.state.rng_seed = self.state.rng_seed.wrapping_add(1);
                self.sand.reseed(
                    self.state.rng_seed,
                    GRID_SIZE,
                    GRID_SIZE,
                    &self.solver.wall_mask,
                );
                vis_changed = true;
            }
            vis_changed |= self.draw_secondary_plot_selector(ui);
        });
        if vis_changed {
            self.playback.state_rev = self.playback.state_rev.wrapping_add(1);
            self.refresh_analysis_outputs();
        }
        ui.separator();
        self.draw_metric_cards(ui);
    }

    fn draw_secondary_plot_selector(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        let resp = egui::ComboBox::from_id_salt("chladni_sec_plot")
            .selected_text(match self.state.secondary_plot {
                SecondaryPlotMode::DetectorCrossSection => "Detector I(y)",
                SecondaryPlotMode::RadialFftSpectrum => "2D FFT Spectrum",
                SecondaryPlotMode::PhononDispersion => "Phonon ω(|k|)",
            })
            .show_ui(ui, |ui| {
                changed |= ui
                    .selectable_value(
                        &mut self.state.secondary_plot,
                        SecondaryPlotMode::DetectorCrossSection,
                        "Detector I(y)",
                    )
                    .changed();
                changed |= ui
                    .selectable_value(
                        &mut self.state.secondary_plot,
                        SecondaryPlotMode::RadialFftSpectrum,
                        "2D FFT Spectrum",
                    )
                    .changed();
                #[cfg(feature = "physics")]
                {
                    changed |= ui
                        .selectable_value(
                            &mut self.state.secondary_plot,
                            SecondaryPlotMode::PhononDispersion,
                            "Phonon ω(|k|)",
                        )
                        .changed();
                }
            });
        attach_accessible_label(resp.response, "Secondary Plot Mode");
        changed
    }

    fn draw_metric_cards(&self, ui: &mut egui::Ui) {
        let cfl = self
            .solver
            .effective_courant(&self.pde_params(), self.state.time_step);
        render_copyable_metric(
            ui,
            "Courant / Substeps",
            &format!("{cfl:.3} ({}x)", self.playback.last_substeps),
        );
        render_copyable_metric(
            ui,
            "Step Budget",
            &format!("{:.2} ms", self.playback.last_step_ms),
        );
        render_copyable_metric(
            ui,
            "Dominant 2D FFT |k|",
            &format!("{:.2}", self.spectral.dominant_peak.k_radial),
        );
        if self.state.barrier_enabled && self.state.wave_speed > 0.0 {
            let lam = self.state.wave_speed / self.state.driver_frequency.max(1.0e-3);
            let screen_d =
                (self.state.detector_x.saturating_sub(self.state.barrier_x)).max(1) as f64;
            let dy = young_double_slit_fringe_spacing(lam, self.state.slit_separation, screen_d);
            render_copyable_metric(ui, "Young Fringe Δy", &format!("{dy:.2} cells"));
        } else if self.state.lens_enabled {
            let (gain, fwhm) =
                super::refractive::detector_focal_metrics(&self.spectral.detector_buf);
            render_copyable_metric(
                ui,
                "Focal Gain / FWHM",
                &format!("{gain:.2}x ({fwhm:.0} cells)"),
            );
        } else {
            let (m, n) = self.active_mode;
            let label = super::eigenmodes::mode_metric_label(&self.state, m, n);
            let hz = super::eigenmodes::mode_frequency_hz(&self.state, self.solver.dx(), m, n);
            render_copyable_metric(ui, &label, &format!("{hz:.4} Hz"));
            self.draw_eigenmode_metric_cards(ui);
        }
    }
}

fn draw_unit_pair_drags(ui: &mut egui::Ui, label: &str, x: &mut f64, y: &mut f64) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(label);
        changed |= attach_accessible_label(
            ui.add(bounded_drag_value(x, 0.0..=1.0, 0.01)),
            format!("{label} X"),
        )
        .changed();
        changed |= attach_accessible_label(
            ui.add(bounded_drag_value(y, 0.0..=1.0, 0.01)),
            format!("{label} Y"),
        )
        .changed();
    });
    changed
}
