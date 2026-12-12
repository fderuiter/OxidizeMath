#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

// [cite:graph_parameters_rust]

use eframe::egui;
use egui_plot::commands::{CommandRegistryData, CommandTrigger};
use oxidizemath::pure_math::analysis::pde::wave_2d::{BoundaryMode2D, Wave2DMedium};

use super::*;
use crate::accessibility::{
    attach_accessible_label, labeled_bounded_drag_value, labeled_combo_box,
    register_scroll_area_a11y,
};
use crate::framework::bounded_drag_value;

pub(super) fn draw_controls_panel(tool: &mut ChladniWaveTankTool, parent_ui: &mut egui::Ui) {
    register_shortcuts(parent_ui.ctx());
    let panel_id = crate::framework::scoped_panel_id(parent_ui, "chladni_wave_tank_controls");
    crate::framework::PaneSidePanel::left(panel_id).show_inside(parent_ui, |ui| {
        let scroll = egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Wave Tank & Plate");
            ui.separator();
            draw_preset_and_transport_controls(tool, ui);
            ui.separator();
            super::sonification::draw_sonification_section(tool, ui);
            ui.separator();
            tool.draw_sculpt_controls(ui);
            #[cfg(feature = "physics")]
            {
                ui.separator();
                super::metamaterial::draw_physics_metamaterial_controls(tool, ui);
            }
            ui.separator();
            draw_medium_and_clamp_controls(tool, ui);
            ui.separator();
            draw_driver_controls(tool, ui);
            ui.separator();
            draw_optics_and_barrier_controls(tool, ui);
            ui.separator();
            super::ui_readouts::draw_visual_and_metric_readouts(tool, ui);
        });
        register_scroll_area_a11y(ui.ctx(), scroll.id, "Wave tank controls", true, false);
    });
}

fn register_shortcuts(ctx: &egui::Context) {
    CommandRegistryData::register(
        ctx,
        "Chladni Wave Tank: Inject Pulse",
        "Inject a localized Gaussian wave pulse at the active driver coordinates",
        CommandTrigger::Shortcut(egui::Modifiers::NONE, egui::Key::Enter),
        true,
        "Analysis & Calculus",
    );
}

fn draw_preset_and_transport_controls(tool: &mut ChladniWaveTankTool, ui: &mut egui::Ui) {
    let mut selected = tool.state.preset;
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
    if selected != tool.state.preset && tool.playback.active_challenge.is_none() {
        tool.apply_preset(selected);
    }

    ui.add_space(6.0);
    ui.horizontal_wrapped(|ui| {
        let play_label = if tool.playback.paused {
            "▶ Play"
        } else {
            "⏸ Pause"
        };
        if ui.button(play_label).clicked() {
            tool.playback.paused = !tool.playback.paused;
            if tool.playback.paused {
                crate::audio::notify_playback_paused();
            }
        }
        if ui.button("⏭ Step").clicked() {
            tool.advance_physics_step();
            tool.refresh_analysis_outputs();
        }
        if ui.button("💥 Pulse").clicked() {
            tool.trigger_mallet_pulse(tool.state.driver_x, tool.state.driver_y, 0.045, 1.0, 1.0);
        }
        if ui.button("↺ Reset").clicked() {
            crate::audio::notify_playback_reset();
            tool.rebuild_domain_and_warmup(12);
        }
        let _ = tool.atlas.show_toggle_button(ui);
    });
    if tool.playback.active_challenge.is_some() {
        ui.small("🔒 Challenge active: Center-pinned Neumann square plate (D = 0.0004) locked.");
    }
}

fn draw_medium_and_clamp_controls(tool: &mut ChladniWaveTankTool, ui: &mut egui::Ui) {
    let mut mask_dirty = false;
    let mut domain_dirty = false;
    let prev_med = tool.state.medium;
    let med_combo =
        egui::ComboBox::from_id_salt("chladni_medium").selected_text(match tool.state.medium {
            Wave2DMedium::AcousticWave => "2D Hyperbolic Wave",
            Wave2DMedium::BiharmonicPlate => "Kirchhoff-Love Biharmonic Plate",
        });
    labeled_combo_box(ui, "Governing PDE:", med_combo, |ui| {
        ui.selectable_value(
            &mut tool.state.medium,
            Wave2DMedium::BiharmonicPlate,
            "Kirchhoff-Love Biharmonic Plate",
        );
        ui.selectable_value(
            &mut tool.state.medium,
            Wave2DMedium::AcousticWave,
            "2D Hyperbolic Wave",
        );
    });
    mask_dirty |= tool.state.medium != prev_med;

    let prev_bnd = tool.state.boundary;
    let bnd_combo = egui::ComboBox::from_id_salt("chladni_boundary")
        .selected_text(format!("{:?}", tool.state.boundary));
    labeled_combo_box(ui, "Perimeter Boundary:", bnd_combo, |ui| {
        for b in [
            BoundaryMode2D::Dirichlet,
            BoundaryMode2D::Neumann,
            BoundaryMode2D::Clamped,
            BoundaryMode2D::Sponge,
        ] {
            ui.selectable_value(&mut tool.state.boundary, b, format!("{b:?}"));
        }
    });
    domain_dirty |= tool.state.boundary != prev_bnd;

    mask_dirty |= draw_clamp_selector(tool, ui);
    let param_changed = draw_pde_parameter_drags(tool, ui);
    if domain_dirty {
        tool.enforce_chladni_challenge_locks();
        tool.playback.state_rev = tool.playback.state_rev.wrapping_add(1);
        tool.rebuild_domain_and_warmup(8);
    } else if mask_dirty {
        tool.enforce_chladni_challenge_locks();
        tool.playback.state_rev = tool.playback.state_rev.wrapping_add(1);
        tool.rebuild_masks();
        tool.playback.analysis_dirty = true;
    } else if param_changed {
        tool.enforce_chladni_challenge_locks();
        tool.playback.state_rev = tool.playback.state_rev.wrapping_add(1);
        tool.playback.analysis_dirty = true;
    }
}

fn draw_clamp_selector(tool: &mut ChladniWaveTankTool, ui: &mut egui::Ui) -> bool {
    let mut mask_dirty = false;
    let prev_clamp = tool.state.clamp_layout;
    let combo = egui::ComboBox::from_id_salt("chladni_clamps")
        .selected_text(tool.state.clamp_layout.label());
    labeled_combo_box(ui, "Plate Nodal Clamps:", combo, |ui| {
        for c in [
            ClampLayout::None,
            ClampLayout::CenterPin,
            ClampLayout::QuadSymmetry,
            ClampLayout::EdgeMidpoints,
        ] {
            ui.selectable_value(&mut tool.state.clamp_layout, c, c.label());
        }
    });
    mask_dirty |= tool.state.clamp_layout != prev_clamp;
    if !tool.state.custom_clamps.is_empty()
        && ui
            .add(egui::Button::new("Clear Custom Pins").min_size(egui::vec2(24.0, 24.0)))
            .clicked()
    {
        tool.state.custom_clamps.clear();
        mask_dirty = true;
    }
    mask_dirty
}

fn draw_pde_parameter_drags(tool: &mut ChladniWaveTankTool, ui: &mut egui::Ui) -> bool {
    let mut param_changed = false;
    ui.horizontal(|ui| {
        param_changed |= labeled_bounded_drag_value(
            ui,
            "Wave Speed c:",
            &mut tool.state.wave_speed,
            SPEED_MIN..=SPEED_MAX,
            0.05,
        )
        .changed();
    });
    ui.horizontal(|ui| {
        param_changed |= labeled_bounded_drag_value(
            ui,
            "Plate Stiffness D:",
            &mut tool.state.plate_stiffness,
            STIFFNESS_MIN..=STIFFNESS_MAX,
            1.0e-5,
        )
        .changed();
    });
    ui.horizontal(|ui| {
        param_changed |= labeled_bounded_drag_value(
            ui,
            "Damping γ:",
            &mut tool.state.damping,
            DAMPING_MIN..=DAMPING_MAX,
            0.01,
        )
        .changed();
    });
    ui.horizontal(|ui| {
        param_changed |= labeled_bounded_drag_value(
            ui,
            "Step Δt:",
            &mut tool.state.time_step,
            DT_MIN..=DT_MAX,
            0.002,
        )
        .changed();
    });
    param_changed
}

fn draw_driver_controls(tool: &mut ChladniWaveTankTool, ui: &mut egui::Ui) {
    let mut changed = false;
    ui.horizontal(|ui| {
        changed |= ui
            .checkbox(&mut tool.state.driver_enabled, "Harmonic Driver")
            .changed();
        changed |= ui
            .checkbox(&mut tool.state.line_source, "Plane-Wave Line")
            .changed();
    });
    ui.horizontal(|ui| {
        let freq_lbl = ui.label("Freq (Hz):");
        changed |= ui
            .add(
                bounded_drag_value(&mut tool.state.driver_frequency, FREQ_MIN..=FREQ_MAX, 0.001)
                    .fixed_decimals(3),
            )
            .labelled_by(freq_lbl.id)
            .changed();
        changed |= labeled_bounded_drag_value(
            ui,
            "Amp:",
            &mut tool.state.driver_amplitude,
            AMP_MIN..=AMP_MAX,
            0.5,
        )
        .changed();
    });
    changed |= draw_unit_pair_drags(
        ui,
        "Driver (x, y):",
        &mut tool.state.driver_x,
        &mut tool.state.driver_y,
    );
    if ui
        .add(egui::Button::new("🎯 Lock Mode").min_size(egui::vec2(24.0, 24.0)))
        .clicked()
    {
        let ctx = ui.ctx().clone();
        let _ = tool.snap_to_nearest_eigenmode(Some(&ctx));
    }
    changed |= draw_unit_pair_drags(
        ui,
        "Pickup (x, y):",
        &mut tool.state.pickup_x,
        &mut tool.state.pickup_y,
    );
    if changed {
        tool.enforce_chladni_challenge_locks();
        tool.playback.state_rev = tool.playback.state_rev.wrapping_add(1);
        tool.playback.analysis_dirty = true;
        tool.solver.reset_detector();
    }
    if !tool.state.line_source {
        ui.add_space(4.0);
        super::eigenmodes::draw_eigenmode_lattice_ui(tool, ui);
    }
}

fn draw_optics_and_barrier_controls(tool: &mut ChladniWaveTankTool, ui: &mut egui::Ui) {
    let mut mask_changed = false;
    let prev_bar = tool.state.barrier_enabled;
    let prev_lens = tool.state.lens_enabled;
    ui.horizontal(|ui| {
        mask_changed |= ui
            .checkbox(&mut tool.state.barrier_enabled, "Multi-Slit Wall")
            .changed();
        mask_changed |= ui
            .checkbox(&mut tool.state.lens_enabled, "Acoustic Lens")
            .changed();
    });
    if tool.state.barrier_enabled {
        mask_changed |= ui
            .add(egui::Slider::new(&mut tool.state.slit_count, 1..=5).text("Slits"))
            .changed();
        mask_changed |= ui
            .add(egui::Slider::new(&mut tool.state.slit_width, 1..=8).text("Slit Width"))
            .changed();
        ui.horizontal(|ui| {
            mask_changed |= labeled_bounded_drag_value(
                ui,
                "Slit Sep d:",
                &mut tool.state.slit_separation,
                SLIT_SEP_MIN..=SLIT_SEP_MAX,
                0.5,
            )
            .changed();
        });
    }
    if tool.state.lens_enabled {
        mask_changed |= tool.draw_refractive_controls(ui);
    }
    if ui
        .add(egui::Slider::new(&mut tool.state.detector_x, 16..=118).text("Detector X"))
        .changed()
    {
        tool.solver.reset_detector();
        tool.playback.state_rev = tool.playback.state_rev.wrapping_add(1);
    }
    if tool.state.barrier_enabled != prev_bar || tool.state.lens_enabled != prev_lens {
        tool.playback.state_rev = tool.playback.state_rev.wrapping_add(1);
        tool.rebuild_domain_and_warmup(16);
    } else if mask_changed {
        tool.playback.state_rev = tool.playback.state_rev.wrapping_add(1);
        tool.rebuild_masks();
        tool.solver.reset_detector();
    }
}

fn draw_unit_pair_drags(ui: &mut egui::Ui, label: &str, x: &mut f64, y: &mut f64) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(label);
        for (axis, val) in [("X", x), ("Y", y)] {
            let r = ui.add(bounded_drag_value(val, 0.0..=1.0, 0.01));
            changed |= attach_accessible_label(r, format!("{label} {axis}")).changed();
        }
    });
    changed
}
