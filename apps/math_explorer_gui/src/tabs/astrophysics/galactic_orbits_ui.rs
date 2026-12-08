#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::galactic_orbits_tool::{GalacticOrbitSimulator, TRAIL_CAPACITY};
use super::HaloKindChoice;
use crate::audio::render_sonification_panel;
use crate::framework::{
    BrushInteractionMode, BrushMode, BrushStroke, PlaybackAction, PlaybackTransport,
};
use crate::reflective_ui::render_copyable_metric;
use eframe::egui;
use egui_plot::{Line, LineStyle, MarkerShape, Plot, PlotPoints, Points};
use math_explorer::physics::astrophysics::{
    decompose_rotation_curve, DwarfMorphology, OrbitParticleKind, SLINGSHOT_RING_CAPACITY,
};

impl GalacticOrbitSimulator {
    pub(super) fn render_transport_and_metrics(&mut self, ui: &mut egui::Ui) {
        if let Some(action) = PlaybackTransport::in_thread(
            "galactic_orbits_transport",
            "Galactic Orbit Simulator",
            self.cfg.is_playing,
        )
        .reset_label("↺ Reset Orbits")
        .show(ui)
        {
            match action {
                PlaybackAction::Play => self.cfg.is_playing = true,
                PlaybackAction::Pause => {
                    self.cfg.is_playing = false;
                    crate::audio::notify_playback_paused();
                }
                PlaybackAction::Step => {
                    self.cfg.is_playing = false;
                    self.advance_burst();
                }
                PlaybackAction::StepBack | PlaybackAction::ScrubTo(_) => {}
                PlaybackAction::Reset => {
                    self.cfg.is_playing = false;
                    crate::audio::notify_playback_reset();
                    self.rebuild_system(0);
                }
            }
            self.revision = self.revision.wrapping_add(1).max(1);
        }

        let outer_v = decompose_rotation_curve(
            4.0 * self.cfg.disk_scale_kpc,
            &self.system.baryons,
            &self.system.halo,
        )
        .v_circ_kms;
        render_copyable_metric(
            ui,
            "Elapsed Galactic Time",
            &format!("{:.1} Myr", self.system.elapsed_myr()),
        );
        render_copyable_metric(ui, "Outer v_circ (4 R_d)", &format!("{:.2} km/s", outer_v));
        render_copyable_metric(
            ui,
            "Relative Energy Drift |ΔE/E0|",
            &format!("{:.2e}", self.system.relative_energy_drift()),
        );
        render_copyable_metric(
            ui,
            "Angular Momentum Drift |ΔLz/Lz0|",
            &format!("{:.2e}", self.system.relative_angular_momentum_drift()),
        );
        let audio_frame = self.build_audio_frame();
        render_sonification_panel(ui, "galactic_orbits", &audio_frame, !self.cfg.is_playing);
    }

    pub(super) fn render_controls(&mut self, ui: &mut egui::Ui) -> bool {
        self.render_slingshot_brush_controls(ui);
        ui.separator();
        let mut rebuild = self.render_potential_controls(ui);
        ui.separator();
        ui.heading("Symplectic Leapfrog");
        if ui
            .add(egui::Slider::new(&mut self.cfg.dt_myr, 0.1..=10.0).text("Leapfrog Step dt (Myr)"))
            .changed()
            || ui
                .add(
                    egui::Slider::new(&mut self.cfg.substeps_per_frame, 1..=16)
                        .text("Substeps / Frame"),
                )
                .changed()
        {
            self.revision = self.revision.wrapping_add(1).max(1);
        }
        rebuild |= ui
            .add(egui::Slider::new(&mut self.cfg.disk_tracers, 4..=48).text("Disk Tracer Stars"))
            .changed();
        rebuild |= ui
            .add(egui::Slider::new(&mut self.cfg.tidal_tracers, 0..=24).text("Tidal Stream Stars"))
            .changed();
        rebuild |= ui
            .add(
                egui::Slider::new(&mut self.cfg.tidal_tangential_ratio, 0.2..=1.2)
                    .text("Stream v_tan / v_circ"),
            )
            .changed();
        rebuild |= self.render_bh_and_caustic_controls(ui);
        rebuild
    }

    fn render_slingshot_brush_controls(&mut self, ui: &mut egui::Ui) {
        ui.heading("Canvas Slingshot");
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(
                &mut self.brush_kit.interaction_mode,
                BrushInteractionMode::Pan,
                "✋ Pan / Zoom",
            );
            if ui
                .selectable_value(
                    &mut self.brush_kit.interaction_mode,
                    BrushInteractionMode::Sculpt,
                    "🎯 Slingshot Launch",
                )
                .clicked()
            {
                if let Some(pid) = self.last_plot_id {
                    ui.ctx().memory_mut(|m| m.request_focus(pid));
                }
            }
        });
        if self.brush_kit.is_sculpting() {
            ui.add(
                egui::Slider::new(&mut self.launch_speed_factor, 0.2..=2.2)
                    .text("Reticle Speed / v_circ"),
            );
            ui.horizontal_wrapped(|ui| {
                if ui.button("🚀 Launch at Reticle").clicked() {
                    let [cx, cy] = self.brush_kit.cursor_pos;
                    self.launch_probe_at_cursor(cx, cy);
                }
                if ui.button("🧹 Clear Probes").clicked() {
                    self.rebuild_system(0);
                }
            });
            ui.small(format!(
                "Drag velocity vector on plot or steer with Arrow keys + Space/Enter ({}/{} probes).",
                self.system.slingshot_probe_count(),
                SLINGSHOT_RING_CAPACITY
            ));
        }
    }

    fn render_potential_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let c = &mut self.cfg;
        let mut rebuild = false;
        ui.heading("Galactic Potential");
        egui::ComboBox::from_label("Galaxy Morphology")
            .selected_text(c.morphology.label())
            .show_ui(ui, |ui| {
                for m in [
                    DwarfMorphology::GeneralIrregular,
                    DwarfMorphology::TypeCode10,
                    DwarfMorphology::TypeCode95To99,
                ] {
                    rebuild |= ui
                        .selectable_value(&mut c.morphology, m, m.label())
                        .changed();
                }
            });
        egui::ComboBox::from_label("Dark Halo Profile")
            .selected_text(c.halo_kind.label())
            .show_ui(ui, |ui| {
                for h in [
                    HaloKindChoice::BaryonicOnly,
                    HaloKindChoice::NfwCusp,
                    HaloKindChoice::BurkertCore,
                ] {
                    rebuild |= ui
                        .selectable_value(&mut c.halo_kind, h, h.label())
                        .changed();
                }
            });
        rebuild |= ui
            .add(egui::Slider::new(&mut c.distance_mpc, 0.5..=250.0).text("Distance D (Mpc)"))
            .changed();
        rebuild |= ui
            .add(egui::Slider::new(&mut c.gas_fraction, 0.0..=0.95).text("HI Gas Fraction"))
            .changed();
        rebuild |= ui
            .add(egui::Slider::new(&mut c.disk_scale_kpc, 0.2..=5.0).text("Disk Scale R_d (kpc)"))
            .changed();
        rebuild |= ui
            .add(
                egui::Slider::new(&mut c.halo_log10_mass, 8.0..=12.0)
                    .text("Halo log10(M200 / M_sun)"),
            )
            .changed();
        rebuild |= ui
            .add(
                egui::Slider::new(&mut c.halo_scale_kpc, 0.3..=10.0)
                    .text("Halo Scale / Core r_s (kpc)"),
            )
            .changed();
        rebuild |= ui
            .add(egui::Slider::new(&mut c.halo_concentration, 4.0..=25.0).text("Concentration c"))
            .changed();
        rebuild
    }

    pub(super) fn render_orbit_plot(&mut self, ui: &mut egui::Ui) {
        let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
        let pts = partition_orbit_points(self.system.particles());
        let scale_ring = self.scale_ring_points(64);
        let domain_r = self.plot_domain_extent();
        let sculpting = self.brush_kit.is_sculpting();
        let drag_lens = self.cfg.lens_overlay.enabled && self.cfg.lens_overlay.drag_on_canvas;
        let primary_down = ui.ctx().input(|i| i.pointer.primary_down());

        let resp = Plot::new("galactic_orbits_midplane_plot")
            .data_aspect(1.0)
            .view_aspect(1.35)
            .allow_drag(!sculpting && !drag_lens)
            .x_axis_label("Galactocentric x (kpc)")
            .y_axis_label("Galactocentric y (kpc)")
            .legend(egui_plot::Legend::default())
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new("Halo Scale / Core Radius", PlotPoints::new(scale_ring))
                        .color(palette.info)
                        .style(LineStyle::Dashed { length: 6.0 }),
                );
                self.draw_orbit_trails(plot_ui, &palette);
                self.draw_orbit_point_markers(plot_ui, pts, &palette);
                self.draw_relativistic_orbit_overlays(plot_ui, &palette);
                let strokes = self.brush_kit.sample_plot(
                    plot_ui,
                    [-domain_r, -domain_r],
                    [domain_r, domain_r],
                    Some(BrushMode::Erase),
                );
                self.process_plot_slingshot_strokes(plot_ui, &strokes, primary_down, &palette);
            });
        self.last_plot_id = Some(resp.response.id);
        if resp.response.clicked() {
            resp.response.request_focus();
        }
        if drag_lens && !sculpting && resp.response.dragged() {
            if let Some(pos) = resp.response.interact_pointer_pos() {
                let val = resp.transform.value_from_position(pos);
                self.drag_orbit_lens_to([val.x, val.y]);
            }
        }
    }

    fn draw_orbit_point_markers(
        &self,
        plot_ui: &mut egui_plot::PlotUi<'_>,
        pts: OrbitPointSets,
        palette: &crate::app::SemanticPalette,
    ) {
        if !self.cfg.central_bh.enabled {
            plot_ui.points(
                Points::new("Disk Tracer Stars", PlotPoints::new(pts.disk))
                    .color(palette.accent)
                    .radius(4.0_f32)
                    .shape(MarkerShape::Circle),
            );
            if !pts.stream.is_empty() {
                plot_ui.points(
                    Points::new("Tidal Stream Stars", PlotPoints::new(pts.stream))
                        .color(palette.axis_x)
                        .radius(4.5_f32)
                        .shape(MarkerShape::Diamond),
                );
            }
        }
        if !pts.probe.is_empty() {
            plot_ui.points(
                Points::new("Slingshot Probes", PlotPoints::new(pts.probe))
                    .color(palette.warning)
                    .radius(6.0_f32)
                    .shape(MarkerShape::Asterisk),
            );
        }
    }

    fn draw_orbit_trails(
        &self,
        plot_ui: &mut egui_plot::PlotUi<'_>,
        palette: &crate::app::SemanticPalette,
    ) {
        let mut trail_buf = [[0.0_f64; 2]; TRAIL_CAPACITY];
        for (idx, p) in self.system.particles().iter().enumerate() {
            if idx % 2 != 0 && p.kind == OrbitParticleKind::DiskTracer {
                continue;
            }
            let n = self.system.copy_particle_trail(idx, &mut trail_buf);
            if n >= 2 {
                let (col, width) = match p.kind {
                    OrbitParticleKind::DiskTracer => (palette.axis_z, 1.2_f32),
                    OrbitParticleKind::TidalStream => (palette.axis_x, 1.3_f32),
                    OrbitParticleKind::SlingshotProbe => (palette.warning, 2.1_f32),
                };
                plot_ui.line(
                    Line::new("", PlotPoints::new(trail_buf[..n].to_vec()))
                        .color(col)
                        .width(width),
                );
            }
        }
    }

    fn process_plot_slingshot_strokes(
        &mut self,
        plot_ui: &mut egui_plot::PlotUi<'_>,
        strokes: &[BrushStroke],
        primary_down: bool,
        palette: &crate::app::SemanticPalette,
    ) {
        for stroke in strokes {
            self.apply_brush_slingshot_stroke(stroke, primary_down);
        }
        if !primary_down {
            if let (Some(anchor), Some(tip)) =
                (self.slingshot_anchor.take(), self.slingshot_tip.take())
            {
                let dx = tip[0] - anchor[0];
                let dy = tip[1] - anchor[1];
                if dx.hypot(dy) < 0.08 {
                    self.launch_probe_at_cursor(anchor[0], anchor[1]);
                } else {
                    let v_scale = self.velocity_drag_scale_kms_per_kpc();
                    self.launch_slingshot_probe(anchor[0], anchor[1], dx * v_scale, dy * v_scale);
                }
            }
        } else if let (Some(anchor), Some(tip)) = (self.slingshot_anchor, self.slingshot_tip) {
            plot_ui.line(
                Line::new("Slingshot Vector", PlotPoints::new(vec![anchor, tip]))
                    .color(palette.warning)
                    .width(2.2_f32),
            );
        }
    }

    pub(super) fn apply_brush_slingshot_stroke(
        &mut self,
        stroke: &BrushStroke,
        primary_down: bool,
    ) {
        if stroke.mode == BrushMode::Erase {
            self.rebuild_system(0);
            return;
        }
        if primary_down {
            if self.slingshot_anchor.is_none() {
                self.slingshot_anchor = Some(stroke.start);
            }
            self.slingshot_tip = Some(stroke.end);
            return;
        }
        let dx = stroke.end[0] - stroke.start[0];
        let dy = stroke.end[1] - stroke.start[1];
        if dx.hypot(dy) > 1e-4 {
            let v_scale = self.velocity_drag_scale_kms_per_kpc();
            self.launch_slingshot_probe(
                stroke.start[0],
                stroke.start[1],
                dx * v_scale,
                dy * v_scale,
            );
        } else {
            self.launch_speed_factor = (0.35 + 0.85 * stroke.radius).clamp(0.2, 2.2);
            self.launch_probe_at_cursor(stroke.end[0], stroke.end[1]);
        }
    }

    fn velocity_drag_scale_kms_per_kpc(&self) -> f64 {
        let outer_v = decompose_rotation_curve(
            4.0 * self.cfg.disk_scale_kpc,
            &self.system.baryons,
            &self.system.halo,
        )
        .v_circ_kms
        .max(20.0);
        outer_v / self.cfg.disk_scale_kpc.max(0.35)
    }
}

#[derive(Default)]
struct OrbitPointSets {
    disk: Vec<[f64; 2]>,
    stream: Vec<[f64; 2]>,
    probe: Vec<[f64; 2]>,
}

fn partition_orbit_points(
    particles: &[math_explorer::physics::astrophysics::OrbitalState],
) -> OrbitPointSets {
    let mut sets = OrbitPointSets::default();
    for p in particles {
        if p.captured {
            continue;
        }
        match p.kind {
            OrbitParticleKind::DiskTracer => sets.disk.push([p.x_kpc, p.y_kpc]),
            OrbitParticleKind::TidalStream => sets.stream.push([p.x_kpc, p.y_kpc]),
            OrbitParticleKind::SlingshotProbe => sets.probe.push([p.x_kpc, p.y_kpc]),
        }
    }
    sets
}

impl crate::framework::ToolStepping for GalacticOrbitSimulator {
    fn step_simulation(&mut self) {
        self.advance_burst();
    }
}

impl crate::framework::ToolSonifier for GalacticOrbitSimulator {
    fn sonification_frame(&self) -> Option<crate::audio::SonificationFrame> {
        use crate::framework::ToolPersistence;
        Some(if self.has_finite_parameters() {
            self.build_audio_frame()
        } else {
            crate::audio::SonificationFrame::silent()
        })
    }
    fn acoustic_settings(&self) -> crate::audio::AcousticSettings {
        self.cfg.audio
    }
    fn set_acoustic_settings(&mut self, settings: crate::audio::AcousticSettings) {
        self.cfg.audio = settings.sanitized();
        self.revision = self.revision.wrapping_add(1).max(1);
    }
}

// [cite:dwarf_galaxy_empirical_dependencies]
