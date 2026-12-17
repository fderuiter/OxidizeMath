#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

// [cite:graph_parameters_rust]

use eframe::egui;
use oxidizemath::pure_math::analysis::pde::wave_2d::young_double_slit_fringe_spacing;

use super::*;
use crate::accessibility::attach_accessible_label;
use crate::reflective_ui::render_copyable_metric;

pub(super) fn draw_visual_and_metric_readouts(tool: &mut ChladniWaveTankTool, ui: &mut egui::Ui) {
    let mut vis_changed = false;
    let cm_resp = egui::ComboBox::from_id_salt("chladni_colormap")
        .selected_text(tool.state.colormap.label())
        .show_ui(ui, |ui| {
            for cm in [
                WaveColormap::PerceptualThermal,
                WaveColormap::BipolarPhase,
                WaveColormap::WcagHighContrast,
            ] {
                vis_changed |= ui
                    .selectable_value(&mut tool.state.colormap, cm, cm.label())
                    .changed();
            }
        });
    attach_accessible_label(cm_resp.response, "Wave Colormap");
    ui.horizontal(|ui| {
        vis_changed |= ui
            .checkbox(&mut tool.state.show_nodal_contours, "Nodal Contours")
            .changed();
        vis_changed |= ui
            .checkbox(&mut tool.state.show_sand_particles, "Chladni Sand (4k)")
            .changed();
    });
    ui.horizontal(|ui| {
        if ui
            .add(egui::Button::new("Reseed Sand").min_size(egui::vec2(24.0, 24.0)))
            .clicked()
        {
            tool.state.rng_seed = tool.state.rng_seed.wrapping_add(1);
            tool.sand.reseed(
                tool.state.rng_seed,
                GRID_SIZE,
                GRID_SIZE,
                &tool.solver.wall_mask,
            );
            vis_changed = true;
        }
        vis_changed |= draw_secondary_plot_selector(tool, ui);
    });
    if vis_changed {
        tool.playback.state_rev = tool.playback.state_rev.wrapping_add(1);
        tool.refresh_analysis_outputs();
    }
    ui.separator();
    draw_metric_cards(tool, ui);
}

fn draw_secondary_plot_selector(tool: &mut ChladniWaveTankTool, ui: &mut egui::Ui) -> bool {
    let mut changed = false;
    let resp = egui::ComboBox::from_id_salt("chladni_sec_plot")
        .selected_text(match tool.state.secondary_plot {
            SecondaryPlotMode::DetectorCrossSection => "Detector I(y)",
            SecondaryPlotMode::RadialFftSpectrum => "2D FFT Spectrum",
            SecondaryPlotMode::PhononDispersion => "Phonon ω(|k|)",
        })
        .show_ui(ui, |ui| {
            changed |= ui
                .selectable_value(
                    &mut tool.state.secondary_plot,
                    SecondaryPlotMode::DetectorCrossSection,
                    "Detector I(y)",
                )
                .changed();
            changed |= ui
                .selectable_value(
                    &mut tool.state.secondary_plot,
                    SecondaryPlotMode::RadialFftSpectrum,
                    "2D FFT Spectrum",
                )
                .changed();
            #[cfg(feature = "quantum")]
            {
                changed |= ui
                    .selectable_value(
                        &mut tool.state.secondary_plot,
                        SecondaryPlotMode::PhononDispersion,
                        "Phonon ω(|k|)",
                    )
                    .changed();
            }
        });
    attach_accessible_label(resp.response, "Secondary Plot Mode");
    changed
}

fn draw_metric_cards(tool: &ChladniWaveTankTool, ui: &mut egui::Ui) {
    let cfl = tool
        .solver
        .effective_courant(&tool.pde_params(), tool.state.time_step);
    render_copyable_metric(
        ui,
        "Courant / Substeps",
        &format!("{cfl:.3} ({}x)", tool.playback.last_substeps),
    );
    render_copyable_metric(
        ui,
        "Step Budget",
        &format!("{:.2} ms", tool.playback.last_step_ms),
    );
    render_copyable_metric(
        ui,
        "Dominant 2D FFT |k|",
        &format!("{:.2}", tool.spectral.dominant_peak.k_radial),
    );
    if tool.state.barrier_enabled && tool.state.wave_speed > 0.0 {
        let lam = tool.state.wave_speed / tool.state.driver_frequency.max(1.0e-3);
        let screen_d = (tool.state.detector_x.saturating_sub(tool.state.barrier_x)).max(1) as f64;
        let dy = young_double_slit_fringe_spacing(lam, tool.state.slit_separation, screen_d);
        render_copyable_metric(ui, "Young Fringe Δy", &format!("{dy:.2} cells"));
    } else if tool.state.lens_enabled {
        let (gain, fwhm) = super::refractive::detector_focal_metrics(&tool.spectral.detector_buf);
        render_copyable_metric(
            ui,
            "Focal Gain / FWHM",
            &format!("{gain:.2}x ({fwhm:.0} cells)"),
        );
    } else {
        let (m, n) = tool.active_mode;
        let label = super::eigenmodes::mode_metric_label(&tool.state, m, n);
        let hz = super::eigenmodes::mode_frequency_hz(&tool.state, tool.solver.dx(), m, n);
        render_copyable_metric(ui, &label, &format!("{hz:.4} Hz"));
        tool.draw_eigenmode_metric_cards(ui);
    }
}
