#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::AttractorPlotter;
use crate::accessibility::AccessibleTheoryHover;
use crate::async_sim::ui::render_empty_plot_guidance;
use crate::async_sim::SimWorkerState;
use crate::framework::InteractiveToolExt;
use crate::framework::{
    fork_marker_callout, render_divergence_strip, CounterfactualTransport, PlaybackTransport,
    Plot3DViewport,
};
use eframe::egui::{self, Color32, CornerRadius, Stroke, Vec2};
use egui_plot::{Callout, PlotPoint};
use oxidizemath::engine_linalg::Vec3 as Vector3;

pub(super) fn draw_side_panel(
    tool: &mut AttractorPlotter,
    parent_ui: &mut egui::Ui,
    ctx: &egui::Context,
) {
    let worker_faulted = tool.worker.state() == SimWorkerState::Faulted;
    let panel_id = crate::framework::scoped_panel_id(parent_ui, "attractor_controls");
    crate::framework::PaneSidePanel::left(panel_id).show_inside_with_collapsed(
        parent_ui,
        tool,
        |tool, ui| {
            ui.heading("3D Chaotic Attractor");
            ui.separator();

            draw_mode_and_atlas_selector(tool, ui, ctx);
            ui.separator();

            draw_parameter_sliders(tool, ui);
            super::divergence_plot::draw_initial_and_twin_controls(tool, ui, ctx);
            draw_simulation_controls(tool, ui, ctx, worker_faulted);
            ui.separator();
            crate::audio::render_sonification_panel(
                ui,
                "attractors",
                &tool.latest_sonification,
                tool.is_paused() || worker_faulted,
            );

            egui::CollapsingHeader::new("View")
                .default_open(true)
                .show(ui, |ui| tool.camera.ui(ui));

            if tool.mode == super::AttractorMode::Lorenz {
                ui.separator();
                ui.checkbox(&mut tool.show_annotations, "Show Fixed Points");
            }

            ui.separator();
            tool.draw_telemetry_and_handoff(ui, ctx);
        },
        |tool, ui| run_attractor_transport(tool, ui, ctx, worker_faulted, false),
    );
}

fn draw_mode_and_atlas_selector(
    tool: &mut AttractorPlotter,
    ui: &mut egui::Ui,
    ctx: &egui::Context,
) {
    ui.horizontal(|ui| {
        let prev_mode = tool.mode;
        ui.radio_value(&mut tool.mode, super::AttractorMode::Lorenz, "Lorenz");
        ui.radio_value(
            &mut tool.mode,
            super::AttractorMode::Custom,
            "Custom 3D Flow",
        );
        if tool.mode != prev_mode {
            if tool.mode == super::AttractorMode::Custom {
                let _ = tool.atlas.set_axis_keys("param_0", "param_1");
            } else if tool.atlas.axis_keys().0 == "param_0" {
                let _ = tool.atlas.set_axis_keys("sigma", "rho");
            }
            tool.reset();
            ctx.request_repaint();
        }
    });
    let _ = tool.atlas.show_toggle_button(ui);
}

fn draw_parameter_sliders(tool: &mut AttractorPlotter, ui: &mut egui::Ui) {
    if tool.mode == super::AttractorMode::Custom {
        egui::CollapsingHeader::new("Vector Field Equations")
            .default_open(true)
            .show(ui, |ui| {
                if tool.flow_bank.ui(ui) {
                    tool.on_slider_changed();
                }
                ui.add(
                    egui::Slider::new(
                        &mut tool.tube_radius,
                        super::export::MIN_TUBE_RADIUS..=super::export::MAX_TUBE_RADIUS,
                    )
                    .text("3D Tube Radius"),
                );
            });
        return;
    }
    ui.collapsing("Parameters", |ui| {
        if ui
            .add(
                crate::reflective_ui::AnimatedSlider::new(&mut tool.system.sigma, 0.0..=50.0)
                    .text("Prandtl Number (σ)")
                    .widget_id("lorenz_sigma"),
            )
            .changed()
        {
            tool.on_slider_changed();
        }
        if ui
            .add(
                crate::reflective_ui::AnimatedSlider::new(&mut tool.system.rho, 0.0..=100.0)
                    .text("Rayleigh Number (ρ)")
                    .widget_id("lorenz_rho"),
            )
            .changed()
        {
            tool.on_slider_changed();
        }
        if ui
            .add(
                crate::reflective_ui::AnimatedSlider::new(&mut tool.system.beta, 0.0..=10.0)
                    .text("Geometric Factor (β)")
                    .widget_id("lorenz_beta"),
            )
            .changed()
        {
            tool.on_slider_changed();
        }
        ui.add(
            egui::Slider::new(
                &mut tool.tube_radius,
                super::export::MIN_TUBE_RADIUS..=super::export::MAX_TUBE_RADIUS,
            )
            .text("3D Tube Radius"),
        );
    });
}

fn run_attractor_transport(
    tool: &mut AttractorPlotter,
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    worker_faulted: bool,
    render: bool,
) {
    let transport_state = if tool.diverged() || worker_faulted {
        SimWorkerState::Faulted
    } else if tool.worker.state().is_stepping() {
        SimWorkerState::Stepping
    } else if tool.is_paused() {
        SimWorkerState::Ready
    } else {
        tool.worker.state()
    };

    let transport = PlaybackTransport::from_worker_state(
        "attractor_transport",
        "Attractor Plotter",
        transport_state,
    )
    .timeline(tool.worker.timeline_metadata())
    .can_reset(true);
    let action = if render {
        transport.show(ui)
    } else {
        transport.poll_headless(ui)
    };
    if let Some(action) = action {
        super::timeline::handle_transport_action(tool, action, ctx);
    }
}

fn draw_transport_and_fork_controls(
    tool: &mut AttractorPlotter,
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    worker_faulted: bool,
) {
    run_attractor_transport(tool, ui, ctx, worker_faulted, true);

    let can_fork = tool.step_count > 0 && !tool.diverged() && !worker_faulted;
    let is_forked = tool.twin.is_some();
    if let Some(cf_action) =
        CounterfactualTransport::new(&mut tool.branch_engine, can_fork, is_forked).show(ui)
    {
        let _ = tool.apply_counterfactual_action(cf_action);
        ctx.request_repaint();
    }
}

fn draw_simulation_controls(
    tool: &mut AttractorPlotter,
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    worker_faulted: bool,
) {
    egui::CollapsingHeader::new("Simulation")
        .default_open(true)
        .show(ui, |ui| {
            draw_transport_and_fork_controls(tool, ui, ctx, worker_faulted);
            draw_simulation_sliders(tool, ui);
        });
}

fn draw_simulation_sliders(tool: &mut AttractorPlotter, ui: &mut egui::Ui) {
    if ui
        .add(
            egui::Slider::new(&mut tool.simulation_speed, 1..=super::MAX_SIMULATION_SPEED)
                .text("Speed (steps/frame)"),
        )
        .changed()
    {
        tool.on_slider_changed();
    }
    if ui
        .add(egui::Slider::new(&mut tool.dt, 0.001..=0.05).text("Time Step (dt)"))
        .changed()
    {
        tool.on_slider_changed();
    }
    if ui
        .add(egui::Slider::new(&mut tool.max_points, 100..=10000).text("Max Points"))
        .changed()
    {
        tool.on_slider_changed();
    }
}

fn clear_callout_drag(tool: &mut AttractorPlotter, plot_ui: &egui_plot::PlotUi<'_>) {
    if tool.dragged_callout.take().is_some() {
        let pid = plot_ui.plot_id();
        plot_ui.ctx().data_mut(|d| {
            d.remove_temp::<bool>(pid.with("dragging_callout"));
        });
    }
}

fn callout_frame_rect(
    plot_ui: &egui_plot::PlotUi<'_>,
    target: [f64; 2],
    offset: Vec2,
    label: &str,
) -> egui::Rect {
    let ctx = plot_ui.ctx();
    let font_id = egui::TextStyle::Small.resolve(&ctx.global_style());
    let galley = ctx.fonts_mut(|f| f.layout_no_wrap(label.to_owned(), font_id, Color32::WHITE));
    let target_pos = plot_ui.screen_from_plot(PlotPoint::new(target[0], target[1]));
    let padding = Vec2::new(6.0, 4.0);
    egui::Align2::CENTER_CENTER.anchor_size(target_pos + offset, galley.size() + 2.0 * padding)
}

fn update_fixed_callout_drag(
    tool: &mut AttractorPlotter,
    plot_ui: &egui_plot::PlotUi<'_>,
    rects: &[egui::Rect; 2],
) {
    let ctx = plot_ui.ctx().clone();
    let plot_id = plot_ui.plot_id();
    let (pointer_down, primary_pressed, hit_pos, drag_delta) = ctx.input(|i| {
        let hit = if i.pointer.primary_pressed() {
            i.pointer.press_origin().or_else(|| i.pointer.latest_pos())
        } else {
            i.pointer.latest_pos()
        };
        (
            i.pointer.primary_down(),
            i.pointer.primary_pressed(),
            hit,
            i.pointer.delta(),
        )
    });

    if !pointer_down {
        clear_callout_drag(tool, plot_ui);
    }

    if tool.dragged_callout.is_none() {
        if let Some(pos) = hit_pos {
            if let Some(idx) = rects.iter().position(|r| r.expand(4.0).contains(pos)) {
                ctx.set_cursor_icon(egui::CursorIcon::Grab);
                if primary_pressed {
                    tool.dragged_callout = Some(idx);
                }
            }
        }
    }

    if pointer_down {
        if let Some(idx) = tool.dragged_callout {
            ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
            tool.fixed_callout_offsets[idx] += drag_delta;
            ctx.data_mut(|d| {
                d.insert_temp(plot_id.with("dragging_callout"), true);
            });
        }
    }
}

fn draw_fixed_point_callouts(tool: &mut AttractorPlotter, plot_ui: &mut egui_plot::PlotUi<'_>) {
    if tool.mode != super::AttractorMode::Lorenz
        || !tool.show_annotations
        || tool.system.rho <= 1.0
        || tool.system.beta <= 0.0
        || !tool.system.rho.is_finite()
        || !tool.system.beta.is_finite()
    {
        clear_callout_drag(tool, plot_ui);
        return;
    }

    let x = (tool.system.beta * (tool.system.rho - 1.0)).sqrt();
    let z = tool.system.rho - 1.0;
    if !x.is_finite() || !z.is_finite() {
        clear_callout_drag(tool, plot_ui);
        return;
    }

    let c_pos = tool.project(Vector3::new(x, x, z));
    let c_neg = tool.project(Vector3::new(-x, -x, z));
    let label_pos = format!("Fixed Point C+ ({x:.1}, {x:.1}, {z:.1})");
    let label_neg = format!("Fixed Point C- ({:.1}, {:.1}, {z:.1})", -x, -x);
    let rects = [
        callout_frame_rect(plot_ui, c_pos, tool.fixed_callout_offsets[0], &label_pos),
        callout_frame_rect(plot_ui, c_neg, tool.fixed_callout_offsets[1], &label_neg),
    ];
    update_fixed_callout_drag(tool, plot_ui, &rects);

    let visuals = plot_ui.ctx().global_style().visuals.clone();
    let palette = crate::app::SemanticPalette::from_visuals(&visuals);
    let bg_fill = Color32::from_rgba_unmultiplied(
        visuals.window_fill().r(),
        visuals.window_fill().g(),
        visuals.window_fill().b(),
        230,
    );
    let frame_stroke = visuals.widgets.noninteractive.bg_stroke;

    let callout_pos = Callout::new(c_pos, label_pos)
        .offset(tool.fixed_callout_offsets[0])
        .leader_stroke(Stroke::new(1.5_f32, palette.series_color(3)))
        .frame(bg_fill, frame_stroke)
        .corner_radius(CornerRadius::same(4))
        .text_color(visuals.text_color());

    let callout_neg = Callout::new(c_neg, label_neg)
        .offset(tool.fixed_callout_offsets[1])
        .leader_stroke(Stroke::new(1.5_f32, palette.series_color(4)))
        .frame(bg_fill, frame_stroke)
        .corner_radius(CornerRadius::same(4))
        .text_color(visuals.text_color());

    plot_ui.callout(callout_pos);
    plot_ui.callout(callout_neg);
}

fn draw_3d_viewport(tool: &mut AttractorPlotter, ui: &mut egui::Ui) {
    if tool.history.is_empty() && !tool.diverged() {
        let init = tool.twin_cfg.initial_state;
        let guidance = format!(
            "Initial state ({:.2}, {:.2}, {:.2}) ready — click ▶ Play or ⏭ Step to trace the strange attractor.",
            init.x, init.y, init.z
        );
        render_empty_plot_guidance(ui, &guidance);
    }
    let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
    tool.populate_scene_with_palette(&palette);
    let fork_callout = tool.twin.as_ref().map(|twin| {
        fork_marker_callout(
            tool.project(twin.fork_point),
            twin.tracker.fork_time(),
            &palette,
        )
    });
    let mut camera = tool.camera;
    let response = Plot3DViewport::new("attractor_plot", 32.0)
        .show(ui, &mut camera, |plot_ui| {
            tool.scene_builder.finish(plot_ui);
            if let Some(callout) = fork_callout {
                plot_ui.callout(callout);
            }
            draw_fixed_point_callouts(tool, plot_ui);
        })
        .response;
    tool.camera = camera;
    if tool.mode == super::AttractorMode::Lorenz {
        response.accessible_theory_hover(&tool.system);
    } else {
        response.accessible_theory_hover(tool);
    }
}

pub(super) fn draw_central_panel(
    tool: &mut AttractorPlotter,
    parent_ui: &mut egui::Ui,
    _ctx: &egui::Context,
) {
    super::divergence_plot::draw_divergence_panel(tool, parent_ui);
    egui::CentralPanel::default().show(parent_ui, |ui| {
        if let Some(ref snap) = tool.branch_engine.active_snapshot {
            render_divergence_strip(ui, "Attractor Plotter", snap);
        }
        if tool.atlas.is_visible() && ui.available_width() >= 620.0 {
            ui.columns(2, |cols| {
                draw_3d_viewport(tool, &mut cols[0]);
                super::atlas::render_attractor_atlas_panel(tool, &mut cols[1]);
            });
        } else {
            if tool.atlas.is_visible() {
                super::atlas::render_attractor_atlas_panel(tool, ui);
                ui.separator();
            }
            draw_3d_viewport(tool, ui);
        }
    });
}
