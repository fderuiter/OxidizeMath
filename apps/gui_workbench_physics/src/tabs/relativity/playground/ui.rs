#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Side-panel controls, $V_{\text{eff}}(r)$ with $\frac{1}{2}e^2$, twin worldline readouts,
//! Kerr/ISCO/photon-sphere overlays, 2D lensing atlas toggle, and Doppler sonification UI.

use crate::app::SemanticPalette;
use crate::audio::render_sonification_panel;
use crate::framework::{scoped_panel_id, PaneSidePanel, PlaybackAction, PlaybackTransport};
use crate::web_io::PlatformInstant;
use eframe::egui;
use egui_plot::{Line, LineStyle, Plot, PlotPoints, Points, VLine};

use super::{
    GeodesicInteractionMode, GeodesicMode, GeodesicPlaygroundTool, LensingBackgroundKind,
    SpacetimePreset, TrajectorySample, ViewportViewMode,
};

pub(super) fn render_tool(tool: &mut GeodesicPlaygroundTool, parent_ui: &mut egui::Ui) {
    if tool.samples.is_empty() {
        tool.rebuild_trajectory(560);
    }
    let ctx = parent_ui.ctx().clone();
    if tool.state.is_playing {
        let now = PlatformInstant::now();
        if now.duration_since(tool.last_tick).as_millis() >= 16 {
            tool.last_tick = now;
            tool.advance_steps(tool.state.steps_per_frame);
            tool.revision = tool.revision.wrapping_add(1);
        }
        ctx.request_repaint();
    }
    draw_side_panel(tool, parent_ui, &ctx);
    draw_bottom_diagnostics(tool, parent_ui);
    super::viewport_3d::draw_central_workspace(tool, parent_ui);
}

fn draw_side_panel(
    tool: &mut GeodesicPlaygroundTool,
    parent_ui: &mut egui::Ui,
    ctx: &egui::Context,
) {
    let panel_id = scoped_panel_id(parent_ui, "relativity_playground_side");
    PaneSidePanel::left(panel_id).show_inside_with_collapsed(
        parent_ui,
        tool,
        |tool, ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.heading("Geodesic Playground");
                draw_mode_and_view_selectors(tool, ui);
                ui.separator();
                let mut recompute = draw_mode_selectors(tool, ui);
                recompute |= super::sandbox::draw_sandbox_controls(tool, ui);
                recompute |= draw_parameter_sliders(tool, ui);
                ui.separator();
                if tool.atlas.show_toggle_button(ui) {
                    tool.state.atlas_visible = tool.atlas.is_visible();
                    tool.revision = tool.revision.wrapping_add(1);
                }
                ui.separator();
                draw_transport_and_scrubber(tool, ui, ctx, recompute);
                ui.separator();
                let audio_frame = tool.build_audio_frame();
                let is_paused = !tool.state.is_playing || tool.halted_near_singularity;
                render_sonification_panel(ui, "geodesic_playground", &audio_frame, is_paused);
                ui.separator();
                egui::CollapsingHeader::new("3D Camera")
                    .default_open(false)
                    .show(ui, |ui| tool.state.camera.ui(ui));
            });
        },
        |tool, ui| run_transport(tool, ui, ctx, false),
    );
}

fn draw_mode_and_view_selectors(tool: &mut GeodesicPlaygroundTool, ui: &mut egui::Ui) {
    ui.horizontal_wrapped(|ui| {
        ui.label("Gesture:");
        for mode in [
            GeodesicInteractionMode::Orbit,
            GeodesicInteractionMode::Slingshot,
            GeodesicInteractionMode::PhotonFan,
        ] {
            if ui
                .selectable_value(&mut tool.state.interaction_mode, mode, mode.label())
                .changed()
            {
                tool.rebuild_trajectory(560);
                tool.state.scrub_index = tool.samples.len().saturating_sub(1);
                tool.revision = tool.revision.wrapping_add(1);
            }
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("View:");
        for view in [
            ViewportViewMode::Embedding3D,
            ViewportViewMode::LensingCamera2D,
        ] {
            if ui
                .selectable_value(&mut tool.state.view_mode, view, view.label())
                .changed()
            {
                tool.lensing_dirty = true;
                tool.refresh_lensing_pixels_in_place();
                tool.revision = tool.revision.wrapping_add(1);
            }
        }
    });
    if tool.state.view_mode == ViewportViewMode::LensingCamera2D {
        egui::ComboBox::from_label("Lensing Source")
            .selected_text(tool.state.lensing_background.label())
            .show_ui(ui, |ui| {
                for bg in [
                    LensingBackgroundKind::GalacticDisk,
                    LensingBackgroundKind::LeniaPortal,
                    LensingBackgroundKind::Starfield,
                ] {
                    if ui
                        .selectable_value(&mut tool.state.lensing_background, bg, bg.label())
                        .changed()
                    {
                        tool.refresh_lensing_pixels_in_place();
                        tool.revision = tool.revision.wrapping_add(1);
                    }
                }
            });
    }
}

fn draw_mode_selectors(tool: &mut GeodesicPlaygroundTool, ui: &mut egui::Ui) -> bool {
    let mut recompute = false;
    egui::ComboBox::from_label("Spacetime")
        .selected_text(tool.state.spacetime.label())
        .show_ui(ui, |ui| {
            for candidate in SpacetimePreset::ALL {
                if ui
                    .selectable_value(&mut tool.state.spacetime, candidate, candidate.label())
                    .changed()
                {
                    tool.lensing_dirty = true;
                    recompute = true;
                }
            }
        });
    egui::ComboBox::from_label("Worldline")
        .selected_text(tool.state.mode.label())
        .show_ui(ui, |ui| {
            for candidate in [GeodesicMode::NullPhoton, GeodesicMode::TimelikeParticle] {
                recompute |= ui
                    .selectable_value(&mut tool.state.mode, candidate, candidate.label())
                    .changed();
            }
        });
    recompute
}

fn draw_parameter_sliders(tool: &mut GeodesicPlaygroundTool, ui: &mut egui::Ui) -> bool {
    let mut changed = false;
    let is_wh = tool.state.spacetime.is_wormhole();
    let scale_lbl = if is_wh {
        "Throat Radius b0"
    } else {
        "Schwarzschild Radius Rs"
    };
    if ui
        .add(egui::Slider::new(&mut tool.state.scale_radius, 0.5..=5.0).text(scale_lbl))
        .changed()
    {
        tool.lensing_dirty = true;
        changed = true;
    }
    if tool.state.spacetime == SpacetimePreset::KerrEquatorial
        && ui
            .add(egui::Slider::new(&mut tool.state.spin_chi, -0.95..=0.95).text("Kerr Spin chi"))
            .changed()
    {
        tool.lensing_dirty = true;
        changed = true;
    }
    let min_r = tool.min_launch_radius();
    let (r_range, r_lbl) = if is_wh {
        (-12.0..=12.0, "Launch Distance l0")
    } else {
        (min_r..=18.0, "Launch Radius r0")
    };
    changed |= ui
        .add(egui::Slider::new(&mut tool.state.initial_radius, r_range).text(r_lbl))
        .changed();
    let b_lbl = match tool.state.mode {
        GeodesicMode::NullPhoton => "Impact Parameter b",
        GeodesicMode::TimelikeParticle => "Angular Momentum l",
    };
    changed |= ui
        .add(egui::Slider::new(&mut tool.state.impact_or_momentum, -14.0..=14.0).text(b_lbl))
        .changed();
    changed |= ui
        .add(
            egui::Slider::new(&mut tool.state.twin_delta_b, -1.5..=1.5)
                .step_by(0.005)
                .text("Twin Offset delta_b"),
        )
        .changed();
    changed |= ui
        .add(egui::Slider::new(&mut tool.state.radial_bias, -0.98..=0.98).text("Radial Launch"))
        .changed();
    changed |= draw_fan_and_step_sliders(tool, ui);
    changed
}

fn draw_fan_and_step_sliders(tool: &mut GeodesicPlaygroundTool, ui: &mut egui::Ui) -> bool {
    let mut changed = false;
    if tool.state.interaction_mode == GeodesicInteractionMode::PhotonFan {
        changed |= ui
            .add(egui::Slider::new(&mut tool.state.fan_count, 2..=16).text("Fan Rays"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut tool.state.fan_spread, 0.1..=8.0).text("Fan Spread db"))
            .changed();
    }
    changed |= ui
        .add(egui::Slider::new(&mut tool.state.step_size, 0.005..=0.12).text("Step dlambda"))
        .changed();
    changed
}

fn run_transport(
    tool: &mut GeodesicPlaygroundTool,
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    render: bool,
) {
    let t = PlaybackTransport::in_thread(
        "geodesic_playground_transport",
        "Geodesic Playground",
        tool.state.is_playing,
    );
    let Some(action) = (if render {
        t.show(ui)
    } else {
        t.poll_headless(ui)
    }) else {
        return;
    };
    match action {
        PlaybackAction::Play => {
            if tool.samples.len() >= super::MAX_TRAJECTORY_SAMPLES || tool.halted_near_singularity {
                tool.rebuild_trajectory(80);
            }
            tool.state.is_playing = true;
            tool.last_tick = PlatformInstant::now();
        }
        PlaybackAction::Pause => {
            tool.state.is_playing = false;
            crate::audio::notify_playback_paused();
        }
        PlaybackAction::Step => {
            tool.state.is_playing = false;
            tool.advance_steps(1);
        }
        PlaybackAction::Reset => {
            tool.state.is_playing = false;
            crate::audio::notify_playback_reset();
            tool.rebuild_trajectory(560);
            tool.state.scrub_index = tool.samples.len().saturating_sub(1);
        }
        PlaybackAction::StepBack => {
            tool.state.is_playing = false;
            tool.state.scrub_index = tool.state.scrub_index.saturating_sub(1);
        }
        PlaybackAction::ScrubTo(step) => {
            tool.state.is_playing = false;
            tool.state.scrub_index = step.min(tool.samples.len().saturating_sub(1));
        }
    }
    tool.revision = tool.revision.wrapping_add(1);
    ctx.request_repaint();
}

fn draw_transport_and_scrubber(
    tool: &mut GeodesicPlaygroundTool,
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    recompute: bool,
) {
    if recompute {
        tool.clamp_state_in_place();
        tool.rebuild_trajectory(560);
        if tool.state.view_mode == ViewportViewMode::LensingCamera2D {
            tool.refresh_lensing_pixels_in_place();
        }
        tool.state.scrub_index = tool.samples.len().saturating_sub(1);
        tool.revision = tool.revision.wrapping_add(1);
    }
    run_transport(tool, ui, ctx, true);
    let max_idx = tool.samples.len().saturating_sub(1);
    if max_idx > 0
        && ui
            .add(egui::Slider::new(&mut tool.state.scrub_index, 0..=max_idx).text("Scrub Step"))
            .changed()
    {
        tool.revision = tool.revision.wrapping_add(1);
    }
}

fn draw_bottom_diagnostics(tool: &mut GeodesicPlaygroundTool, parent_ui: &mut egui::Ui) {
    let bottom_id = scoped_panel_id(parent_ui, "relativity_playground_bottom");
    egui::TopBottomPanel::bottom(bottom_id)
        .exact_height(205.0)
        .show_inside(parent_ui, |ui| {
            let palette = SemanticPalette::from_visuals(ui.visuals());
            ui.columns(2, |cols| {
                draw_effective_potential_panel(tool, &mut cols[0], &palette);
                draw_twin_clocks_panel(tool, &mut cols[1], &palette);
            });
        });
}

fn draw_effective_potential_panel(
    tool: &mut GeodesicPlaygroundTool,
    ui: &mut egui::Ui,
    palette: &SemanticPalette,
) {
    let e_half_sq = 0.5 * tool.launch_energy * tool.launch_energy;
    ui.strong(format!(
        "Effective Potential V_eff(r)  |  0.5 e^2 = {:.4} (e = {:.3})",
        e_half_sq, tool.launch_energy
    ));
    let curve = super::embedding::effective_potential_curve(tool, 72);
    let x_bounds = match (curve.first(), curve.last()) {
        (Some(f), Some(l)) => [f[0], l[0]],
        _ => [1.0, 18.0],
    };
    let active = active_sample(tool);
    let twin = active_twin_sample(tool);
    let (_, r_ergo, _, isco, r_ph) = tool
        .relativistic_radii_and_omega(active.map_or(tool.state.initial_radius, |s| s.radial_coord));
    let plot_id = scoped_panel_id(ui, "relativity_veff_plot");
    Plot::new(plot_id)
        .height(162.0)
        .allow_boxed_zoom(false)
        .show(ui, |plot_ui| {
            plot_ui
                .line(Line::new("V_eff(r)", PlotPoints::new(curve)).color(palette.series_color(2)));
            draw_veff_reference_lines(
                tool,
                plot_ui,
                palette,
                (x_bounds, e_half_sq),
                (r_ph, isco, r_ergo),
            );
            if let Some(sample) = active {
                plot_ui.points(
                    Points::new("Current Position", vec![[sample.radial_coord, e_half_sq]])
                        .radius(5.0_f32)
                        .color(palette.accent),
                );
            }
            if let Some(t_sample) = twin {
                let t_e = 0.5 * tool.twin_launch_energy * tool.twin_launch_energy;
                plot_ui.points(
                    Points::new("Twin Position", vec![[t_sample.radial_coord, t_e]])
                        .radius(4.5_f32)
                        .color(palette.series_color(1)),
                );
            }
            tool.callouts.render_on_plot(plot_ui);
        });
}

fn draw_veff_reference_lines(
    tool: &GeodesicPlaygroundTool,
    plot_ui: &mut egui_plot::PlotUi<'_>,
    palette: &SemanticPalette,
    (x_bounds, e_half_sq): ([f64; 2], f64),
    (r_ph, isco, r_ergo): (f64, f64, f64),
) {
    plot_ui.line(
        Line::new(
            "0.5 * e^2",
            PlotPoints::new(vec![[x_bounds[0], e_half_sq], [x_bounds[1], e_half_sq]]),
        )
        .color(palette.warning)
        .style(LineStyle::Dashed { length: 6.0 }),
    );
    if !tool.state.spacetime.is_wormhole() {
        if r_ph > 0.0 {
            plot_ui.vline(
                VLine::new("Photon Sphere", r_ph)
                    .color(palette.warning)
                    .style(LineStyle::Dashed { length: 5.0 }),
            );
        }
        if isco > 0.0 {
            plot_ui.vline(
                VLine::new("ISCO", isco)
                    .color(palette.info)
                    .style(LineStyle::Dotted { spacing: 5.0 }),
            );
        }
    }
    if tool.state.spacetime == SpacetimePreset::KerrEquatorial && r_ergo > 0.0 {
        plot_ui.vline(VLine::new("Ergosphere r_ergo", r_ergo).color(palette.error));
    }
}

fn draw_twin_clock_readout(
    tool: &GeodesicPlaygroundTool,
    ui: &mut egui::Ui,
    palette: &SemanticPalette,
    primary: TrajectorySample,
    twin: TrajectorySample,
) {
    let status = if tool.twin_halted_near_singularity {
        "captured"
    } else {
        "propagating"
    };
    ui.colored_label(
        palette.series_color(1),
        format!(
            "Twin (b{:+.3}): ct {:.3} (dct {:+.3}) | tau {:.3} (dtau {:+.3}) | r {:.3} [{}]",
            tool.state.twin_delta_b,
            twin.coord_ct,
            twin.coord_ct - primary.coord_ct,
            twin.proper_tau,
            twin.proper_tau - primary.proper_tau,
            twin.radial_coord,
            status
        ),
    );
}

fn draw_twin_clocks_panel(
    tool: &GeodesicPlaygroundTool,
    ui: &mut egui::Ui,
    palette: &SemanticPalette,
) {
    ui.strong("Twin Clocks, Horizons & Invariants");
    let Some(sample) = active_sample(tool) else {
        ui.label("No active trajectory sample.");
        return;
    };
    ui.label(format!(
        "Primary ct: {:.3}  |  tau/lambda: {:.3}  |  r: {:.3}  |  Rays: {}",
        sample.coord_ct,
        sample.proper_tau,
        sample.radial_coord,
        tool.active_ray_count.max(1)
    ));
    if let Some(twin) = active_twin_sample(tool) {
        draw_twin_clock_readout(tool, ui, palette, sample, twin);
    }
    let (r_plus, r_ergo, omega, isco, _) = tool.relativistic_radii_and_omega(sample.radial_coord);
    if !tool.state.spacetime.is_wormhole() {
        ui.colored_label(
            palette.info,
            format!(
                "r+ = {:.4}  |  r_ergo = {:.3}  |  ISCO = {:.3}  |  omega(r) = {:+.4}",
                r_plus, r_ergo, isco, omega
            ),
        );
    } else {
        ui.colored_label(
            palette.info,
            format!(
                "Clock Ratio dtau/dt: {:.4}  |  Lorentz gamma: {:.4}",
                sample.clock_rate, sample.lorentz_gamma
            ),
        );
    }
    ui.colored_label(
        palette.success,
        format!(
            "Metric Norm g_munu u^mu u^nu: {:.6}  |  Lapse: {:.4}",
            sample.metric_norm, sample.grav_dilation
        ),
    );
    if tool.halted_near_singularity || tool.twin_halted_near_singularity {
        ui.colored_label(
            palette.warning,
            "Horizon/singularity guard triggered cleanly with zero NaN propagation.",
        );
    }
}

fn sample_at(samples: &[TrajectorySample], idx: usize) -> Option<TrajectorySample> {
    samples
        .get(idx.min(samples.len().saturating_sub(1)))
        .copied()
}
pub(super) fn active_sample(tool: &GeodesicPlaygroundTool) -> Option<TrajectorySample> {
    sample_at(&tool.samples, tool.state.scrub_index)
}
pub(super) fn active_twin_sample(tool: &GeodesicPlaygroundTool) -> Option<TrajectorySample> {
    sample_at(&tool.twin_samples, tool.state.scrub_index)
}
