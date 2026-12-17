#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::sculpt::draw_morpho_sculpt_controls;
use super::MorphogenesisTool;
use crate::accessibility::AccessibleTheoryHover;
use crate::async_sim::ui::render_empty_plot_guidance;
use crate::async_sim::{SimCommand, SimulationRunner};
use crate::framework::recovery::FiniteStateGuard;
use crate::framework::InteractiveToolExt;
use crate::framework::{
    fork_marker_callout, render_divergence_strip, BrushMode, CounterfactualTransport,
    InteractiveTool, PlaybackAction, PlaybackTransport, PlotBrushController, PlotBrushFrame,
    RasterBrushCanvas,
};
use crate::presets::MorphogenesisKineticsMode;
use eframe::egui;
use egui_plot::{Plot, PlotImage, PlotPoint};
use oxidizemath::biology::morphogenesis::GrayScottKinetics;
use oxidizemath::scientific_metadata::theory::{ParameterConstraint, TheoryDescribable};

fn draw_kinetics_selector(tool: &mut MorphogenesisTool, ui: &mut egui::Ui) {
    let current_mode = tool
        .kinetics_state
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .mode;
    ui.label("Kinetics Model:");
    ui.horizontal_wrapped(|ui| {
        if ui
            .selectable_label(
                current_mode == MorphogenesisKineticsMode::Schnakenberg,
                "Schnakenberg",
            )
            .clicked()
            && current_mode != MorphogenesisKineticsMode::Schnakenberg
        {
            tool.apply_named_preset(0.1, 0.9, 1.0, 100.0, 0.05);
        }
        if ui
            .selectable_label(
                current_mode == MorphogenesisKineticsMode::GrayScott,
                "Gray-Scott",
            )
            .clicked()
            && current_mode != MorphogenesisKineticsMode::GrayScott
        {
            let mitosis = GrayScottKinetics::mitosis();
            tool.apply_gray_scott_preset(mitosis.f, mitosis.k);
        }
    });
}

fn draw_schnakenberg_sliders(tool: &mut MorphogenesisTool, ui: &mut egui::Ui) {
    let constraints = tool.theory.theory_parameters();
    let bound = |key: &str, min: f64, max: f64, step: f64| {
        constraints
            .get(key)
            .cloned()
            .unwrap_or(ParameterConstraint { min, max, step })
    };
    let ca = bound("a", 0.0, 1.0, 0.01);
    let cb = bound("b", 0.0, 2.0, 0.01);
    let cdu = bound("d_u", 0.1, 5.0, 0.05);
    let cdv = bound("d_v", 10.0, 200.0, 1.0);
    let cdt = bound("dt", 1e-4, 0.1, 5e-4);

    let mut changed = false;
    {
        let mut p = tool.params.write().unwrap_or_else(|e| e.into_inner());
        changed |= ui
            .add(
                egui::Slider::new(&mut p.a, ca.min..=ca.max)
                    .step_by(ca.step)
                    .text("a"),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut p.b, cb.min..=cb.max)
                    .step_by(cb.step)
                    .text("b"),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut p.d_u, cdu.min..=cdu.max)
                    .step_by(cdu.step)
                    .text("D_u"),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut p.d_v, cdv.min..=cdv.max)
                    .step_by(cdv.step)
                    .text("D_v"),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut p.dt, cdt.min..=cdt.max)
                    .logarithmic(true)
                    .text("dt"),
            )
            .changed();
    }
    if changed {
        tool.sync_worker_or_recover(None);
        let _ = tool.reseed_if_washed_out_entering_pattern();
    }
    let (_, _, _, combined_cfl) = tool.advection_diagnostics();
    if combined_cfl >= 1.0 && ui.button("⚡ Stabilize Step (CFL)").clicked() {
        super::advection::stabilize_combined_cfl_step(tool, ui.ctx(), cdt.min, cdt.max);
    }
}

fn draw_parameter_sliders(tool: &mut MorphogenesisTool, ui: &mut egui::Ui) {
    let mode = tool
        .kinetics_state
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .mode;
    match mode {
        MorphogenesisKineticsMode::Schnakenberg => draw_schnakenberg_sliders(tool, ui),
        MorphogenesisKineticsMode::GrayScott => {
            let mut changed = false;
            {
                let mut ks = tool
                    .kinetics_state
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                let mut params = tool.params.write().unwrap_or_else(|e| e.into_inner());
                changed |= ui
                    .add(egui::Slider::new(&mut ks.f, 0.01..=0.09).text("f (feed)"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut ks.k, 0.03..=0.08).text("k (kill)"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut params.d_u, 0.05..=0.40).text("D_u"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut params.d_v, 0.02..=0.25).text("D_v"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut params.dt, 0.1..=1.5).text("dt"))
                    .changed();
            }
            if changed {
                tool.sync_worker_or_recover(None);
                let _ = tool.reseed_if_washed_out_entering_pattern();
            }
            let (_, _, _, combined_cfl) = tool.advection_diagnostics();
            if combined_cfl >= 1.0 && ui.button("⚡ Stabilize Step (CFL)").clicked() {
                super::advection::stabilize_combined_cfl_step(tool, ui.ctx(), 0.1, 1.5);
            }
        }
    }
}

fn draw_presets(tool: &mut MorphogenesisTool, ui: &mut egui::Ui) {
    ui.separator();
    ui.label("Schnakenberg Presets:");
    ui.horizontal_wrapped(|ui| {
        if ui.button("Spots").clicked() {
            tool.apply_named_preset(0.1, 0.9, 1.0, 100.0, 0.05);
        }
        if ui.button("Stripes").clicked() {
            tool.apply_named_preset(0.14, 0.86, 1.0, 50.0, 0.02);
        }
    });
    ui.label("Gray-Scott Presets:");
    ui.horizontal_wrapped(|ui| {
        if ui.button("Mitosis").clicked() {
            let m = GrayScottKinetics::mitosis();
            tool.apply_gray_scott_preset(m.f, m.k);
        }
        if ui.button("Coral").clicked() {
            let c = GrayScottKinetics::coral();
            tool.apply_gray_scott_preset(c.f, c.k);
        }
        if ui.button("Solitons").clicked() {
            tool.apply_gray_scott_preset(0.030, 0.060);
        }
    });
    super::sculpt::draw_morpho_3d_bridges(tool, ui);
    let _ = tool.atlas.show_toggle_button(ui);
}

fn draw_playback_transport(
    tool: &mut MorphogenesisTool,
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    render: bool,
) {
    let canvas_focused = tool
        .focused_canvas_id()
        .is_some_and(|id| ctx.memory(|m| m.has_focus(id)));
    let transport = PlaybackTransport::from_worker_state(
        "morphogenesis_transport",
        "Morphogenesis",
        tool.worker.state(),
    )
    .timeline(tool.worker.timeline_metadata())
    .can_reset(true)
    .allow_space_shortcut(!canvas_focused);
    let Some(action) = (if render {
        transport.show(ui)
    } else {
        transport.poll_headless(ui)
    }) else {
        return;
    };
    match action {
        PlaybackAction::Play => {
            let _ = tool.worker.send_command(SimCommand::Start);
        }
        PlaybackAction::Pause => {
            let _ = tool.worker.send_command(SimCommand::Pause);
        }
        PlaybackAction::Step => {
            tool.local_runner.step();
            tool.live_velocity_peaks = [
                tool.local_runner.wind_tunnel.max_abs_ux,
                tool.local_runner.wind_tunnel.max_abs_uy,
            ];
            tool.sync_branch_engine_from_local();
            let _ = tool.worker.send_command(SimCommand::Step(1));
            tool.dirty = true;
        }
        PlaybackAction::StepBack => {
            let _ = tool.local_runner.clear_fork();
            tool.branch_engine.clear();
            let _ = tool.worker.send_command(SimCommand::StepBack(1));
        }
        PlaybackAction::ScrubTo(step) => {
            let _ = tool.local_runner.clear_fork();
            tool.branch_engine.clear();
            let _ = tool.worker.send_command(SimCommand::SeekStep(step));
        }
        PlaybackAction::Reset => {
            tool.reset();
            ctx.request_repaint();
        }
    }
}

pub(super) fn draw_controls(tool: &mut MorphogenesisTool, ui: &mut egui::Ui) {
    let ctx = ui.ctx().clone();
    let panel_id = crate::framework::scoped_panel_id(ui, "morphogenesis_controls");
    crate::framework::PaneSidePanel::left(panel_id).show_inside_with_collapsed(
        ui,
        tool,
        |tool, ui| {
            ui.heading("Morphogenesis Controls");
            ui.separator();

            draw_kinetics_selector(tool, ui);
            ui.separator();
            draw_parameter_sliders(tool, ui);
            super::minimap::draw_cfl_and_minimap(tool, ui);
            ui.separator();
            super::advection::draw_wind_tunnel_controls(tool, ui);
            ui.separator();
            draw_playback_transport(tool, ui, &ctx, true);

            let current_step = tool
                .worker
                .timeline_metadata()
                .map_or(tool.local_runner.step_count, |m| {
                    m.current_step.max(tool.local_runner.step_count)
                });
            let can_fork = current_step > 0 && FiniteStateGuard::is_finite_state(tool);
            let is_forked = tool.is_forked();
            if let Some(cf_action) =
                CounterfactualTransport::new(&mut tool.branch_engine, can_fork, is_forked).show(ui)
            {
                let _ = tool.apply_morpho_branch_action(cf_action);
                ctx.request_repaint();
            }

            tool.draw_heatmap_mode_selector(ui);
            if let Some(cmd) = draw_morpho_sculpt_controls(
                ui,
                &mut tool.brush_kit,
                &mut tool.sculpt_microfluidic_layer,
            ) {
                tool.apply_sculpt_quick_action(cmd, &ctx);
            }
            draw_presets(tool, ui);
            super::brush::draw_brush_section(tool, ui, &ctx);
        },
        |tool, ui| draw_playback_transport(tool, ui, &ctx, false),
    );
}

fn draw_turing_field_plot(
    tool: &mut MorphogenesisTool,
    ui: &mut egui::Ui,
    tex: &egui::TextureHandle,
) {
    let (w, h) = (tool.width as f32, tool.height as f32);
    let forked = tool.local_runner.twin.as_ref().map(|t| t.fork_step);
    let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
    let allow_pan = !tool.brush_kit.is_sculpting();
    let mut brush_frame: Option<PlotBrushFrame> = None;
    let plot_resp = Plot::new("morphogenesis_plot")
        .data_aspect(1.0)
        .view_aspect(1.0)
        .show_grid(false)
        .show_axes([false, false])
        .allow_drag(allow_pan)
        .allow_zoom(true)
        .show(ui, |plot_ui| {
            plot_ui.image(PlotImage::new(
                "morphogenesis_image",
                tex.id(),
                PlotPoint::new(f64::from(w) / 2.0, f64::from(h) / 2.0),
                [w, h],
            ));
            if let Some(step) = forked {
                let dt = tool.params.read().unwrap_or_else(|e| e.into_inner()).dt;
                plot_ui.callout(fork_marker_callout(
                    [f64::from(w) * 0.5, f64::from(h) * 0.94],
                    (step as f64) * dt,
                    &palette,
                ));
            }
            brush_frame = Some(PlotBrushController::capture_plot(
                &mut tool.brush_kit,
                plot_ui,
                [0.5, 0.5],
                [f64::from(w) - 0.5, f64::from(h) - 0.5],
                Some(BrushMode::Erase),
            ));
        });
    if let Some(frame) = brush_frame {
        frame.dispatch(ui, &plot_resp.response, tool);
    }
}

fn draw_turing_field_canvas(tool: &mut MorphogenesisTool, ui: &mut egui::Ui, ctx: &egui::Context) {
    let Some(tex) = tool.texture.clone() else {
        render_empty_plot_guidance(
            ui,
            "Reaction-diffusion grid ready — click ▶ Play or ⏭ Step to evolve Turing patterns.",
        );
        return;
    };
    if !tool.brush_kit.is_sculpting() || tool.is_forked() {
        draw_turing_field_plot(tool, ui, &tex);
        return;
    }
    let masked = tool.mask_cells.iter().filter(|&&c| c != 0).count();
    let summary = format!("{}x{} grid, {masked} masked cells", tool.width, tool.height);
    let (resp, stroke) = RasterBrushCanvas::new(
        "morphogenesis_canvas",
        tool.width,
        tool.height,
        "Turing Morphogenesis reaction-diffusion canvas",
    )
    .value_summary(&summary)
    .show_texture(ui, &tex, &mut tool.brush_state);
    let _ = resp.accessible_theory_hover(&tool.theory);
    if let Some(stroke) = stroke {
        if tool.sculpt_microfluidic_layer {
            tool.apply_microfluidic_raster_stroke(stroke, Some(ctx));
        } else {
            tool.apply_brush_stroke(stroke, Some(ctx));
        }
    }
}

pub(super) fn draw_canvas(tool: &mut MorphogenesisTool, ui: &mut egui::Ui) {
    let ctx = ui.ctx().clone();
    egui::CentralPanel::default().show_inside(ui, |ui| {
        if let Some(snap) = tool.counterfactual_snapshot() {
            render_divergence_strip(ui, tool.name(), &snap);
            ui.add_space(4.0);
        }
        tool.sync_texture_from_snapshot(&ctx);
        if !tool.atlas.is_visible() {
            draw_turing_field_canvas(tool, ui, &ctx);
            return;
        }
        let current_mode = tool
            .kinetics_state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .mode;
        super::atlas_bridge::sync_atlas_options_for_mode(tool, current_mode);
        let (ax, ay) = super::atlas_bridge::active_axis_values(tool);
        let sig = super::atlas_bridge::non_axis_context_sig(tool);
        let cart =
            super::atlas_bridge::build_active_morpho_cartographer(tool, tool.atlas.axis_keys());
        let mut teleport = None;
        if ui.available_width() >= 620.0 {
            ui.columns(2, |cols| {
                draw_turing_field_canvas(tool, &mut cols[0], &ctx);
                teleport =
                    tool.atlas
                        .show_panel(&mut cols[1], "morphogenesis", ax, ay, sig, |_| {
                            std::sync::Arc::clone(&cart)
                        });
            });
        } else {
            teleport = tool
                .atlas
                .show_panel(ui, "morphogenesis", ax, ay, sig, |_| {
                    std::sync::Arc::clone(&cart)
                });
            ui.separator();
            draw_turing_field_canvas(tool, ui, &ctx);
        }
        if let Some(ev) = teleport {
            tool.apply_atlas_teleport(ev);
            ctx.request_repaint();
        }
    });
}
