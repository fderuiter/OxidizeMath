#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Accessible pointer click-to-seed, keyboard `Arrow` + `Enter` cursor seeding,
//! and `PhasePortrait` `egui_plot` drawing for [`OdeSolverTool`].

use super::PlotViewMode;
use crate::accessibility::{
    announce_live_status, lock_canvas_arrow_keys, paint_canvas_focus_ring,
    register_canvas_accessibility,
};
use crate::framework::recovery::FiniteStateGuard;
use crate::tabs::analysis::ode::OdeSolverTool;
use eframe::egui;
use egui_plot::{Arrows, Line, LineStyle, Plot, PlotPoint, PlotPoints, PlotUi, Points, VLine};
use std::sync::Arc;

/// Seeds initial conditions from canvas coordinates, pushing the prior run to `snapshot_manager`.
pub fn seed_from_canvas_point(
    tool: &mut OdeSolverTool,
    ctx: Option<&egui::Context>,
    x: f64,
    y: f64,
) {
    if !x.is_finite() || !y.is_finite() {
        return;
    }
    tool.analysis.pending_sweep_run = None;
    let prev_summary = tool.params.last_param_summary.clone();
    let prev_series = tool.build_current_trace_series();
    tool.snapshot_manager
        .push_history_run(prev_summary, prev_series);

    let msg = if tool.is_2d_phase_portrait() {
        tool.params.ic_y0 = x.clamp(-1e3, 1e3);
        tool.params.ic_v0 = y.clamp(-1e3, 1e3);
        tool.phase.phase_cursor = Some([tool.params.ic_y0, tool.params.ic_v0]);
        format!(
            "Seeded phase trajectory at y(0) = {:.3}, v(0) = {:.3}",
            tool.params.ic_y0, tool.params.ic_v0
        )
    } else {
        tool.params.ic_y0 = y.clamp(-1e3, 1e3);
        tool.phase.phase_cursor = Some([
            x.clamp(0.0, tool.params.total_time.max(0.0)),
            tool.params.ic_y0,
        ]);
        format!("Seeded trajectory at y(0) = {:.3}", tool.params.ic_y0)
    };
    tool.recalculate();
    if let Some(egui_ctx) = ctx {
        announce_live_status(egui_ctx, msg);
    }
}

fn consume_canvas_keyboard_cursor(tool: &mut OdeSolverTool, ui: &mut egui::Ui) -> Option<bool> {
    let (xb, yb) = crate::tabs::analysis::ode::phase::phase_window_bounds(tool);
    let default_cur = if tool.is_2d_phase_portrait() {
        [
            tool.params.ic_y0.clamp(xb.0, xb.1),
            tool.params.ic_v0.clamp(yb.0, yb.1),
        ]
    } else {
        [
            tool.phase.t_slice.clamp(xb.0, xb.1),
            tool.params.ic_y0.clamp(yb.0, yb.1),
        ]
    };
    let mut cur = tool.phase.phase_cursor.unwrap_or(default_cur);
    let dx = ((xb.1 - xb.0) * 0.04).max(1e-3);
    let dy = ((yb.1 - yb.0) * 0.04).max(1e-3);
    let mut moved = false;
    let mut seed_now = false;

    ui.input_mut(|i| {
        for (key, idx, delta) in [
            (egui::Key::ArrowLeft, 0usize, -dx),
            (egui::Key::ArrowRight, 0usize, dx),
            (egui::Key::ArrowDown, 1usize, -dy),
            (egui::Key::ArrowUp, 1usize, dy),
        ] {
            if i.consume_key(egui::Modifiers::NONE, key) {
                cur[idx] = if idx == 0 {
                    (cur[0] + delta).clamp(xb.0, xb.1)
                } else {
                    (cur[1] + delta).clamp(yb.0, yb.1)
                };
                moved = true;
            }
        }
        if i.consume_key(egui::Modifiers::NONE, egui::Key::Enter) {
            seed_now = true;
        }
    });

    if moved || tool.phase.phase_cursor.is_none() {
        tool.phase.phase_cursor = Some(cur);
    }
    (moved || seed_now).then_some(seed_now)
}

/// Consumes `Arrow` + `Enter` keys for seed-cursor navigation when `ode_plot` holds focus,
/// running before `egui_plot::Plot::show` so arrow presses move the seed cursor cleanly.
pub(in crate::tabs::analysis::ode) fn handle_pre_plot_keyboard_seeding(
    tool: &mut OdeSolverTool,
    ui: &mut egui::Ui,
    changed: &mut bool,
) {
    let is_plot_focused = tool
        .phase
        .focused_canvas
        .is_some_and(|id| ui.memory(|m| m.has_focus(id)));
    if !is_plot_focused || !ui.is_enabled() || !crate::framework::is_pane_shortcut_allowed(ui) {
        return;
    }
    let ctx = ui.ctx().clone();
    if let Some(seed_now) = consume_canvas_keyboard_cursor(tool, ui) {
        if let Some([kx, ky]) = tool.phase.phase_cursor {
            if seed_now {
                seed_from_canvas_point(tool, Some(&ctx), kx, ky);
                tool.sync_series_cache();
                *changed = true;
            } else {
                let spec = tool.build_custom_ode_spec();
                let [fx, fy] = crate::tabs::analysis::ode::phase::evaluate_field_vector(
                    tool,
                    kx,
                    ky,
                    spec.as_ref(),
                );
                announce_live_status(
                    &ctx,
                    format!(
                        "Phase cursor ({kx:.2}, {ky:.2}) — vector ({fx:.3}, {fy:.3}); press Enter to seed"
                    ),
                );
            }
        }
    }
}

pub(in crate::tabs::analysis::ode) fn attach_ode_plot_accessibility_and_seeding(
    tool: &mut OdeSolverTool,
    ui: &mut egui::Ui,
    raw_resp: egui::Response,
    hover_coord: Option<[f64; 2]>,
    changed: &mut bool,
) {
    let focus_resp = raw_resp.interact(egui::Sense::click());
    let mode_label = match tool.phase.view_mode {
        PlotViewMode::TimeSeries => "ODE Solution Trajectory Canvas",
        PlotViewMode::PhasePortrait if tool.has_second_state() => "ODE 2D Phase Portrait Canvas",
        PlotViewMode::PhasePortrait => "ODE 1D Slope Field Canvas",
    };
    let a11y_val = format!(
        "y(0) = {:.2}, v(0) = {:.2}, t_slice = {:.2}",
        tool.params.ic_y0, tool.params.ic_v0, tool.phase.t_slice
    );
    register_canvas_accessibility(
        ui,
        &focus_resp,
        crate::accessibility::CanvasSemanticRole::GraphicsDocument,
        mode_label,
        Some(&a11y_val),
    );
    lock_canvas_arrow_keys(ui, &focus_resp);
    paint_canvas_focus_ring(ui, &focus_resp);
    let has_focus = focus_resp.has_focus() || ui.memory(|m| m.has_focus(focus_resp.id));
    tool.phase.focused_canvas = has_focus.then_some(focus_resp.id);

    if focus_resp.clicked() {
        focus_resp.request_focus();
        tool.phase.focused_canvas = Some(focus_resp.id);
        if let Some([hx, hy]) = hover_coord {
            let ctx = ui.ctx().clone();
            seed_from_canvas_point(tool, Some(&ctx), hx, hy);
            *changed = true;
        }
    }
}

pub(in crate::tabs::analysis::ode) fn render_phase_portrait_canvas(
    tool: &mut OdeSolverTool,
    ui: &mut egui::Ui,
    palette: &crate::app::SemanticPalette,
    changed: &mut bool,
) {
    handle_pre_plot_keyboard_seeding(tool, ui, changed);
    let is_2d = tool.has_second_state();
    let (origins, tips) = tool.quiver_vectors();
    let (x_label, y_label, aspect) = if is_2d {
        ("y(t)", tool.second_state_label(), 1.25_f32)
    } else {
        ("t \\text{ (Time)}", "y(t)", 2.0_f32)
    };
    let weak = ui.visuals().weak_text_color();
    let quiver_color = egui::Color32::from_rgba_unmultiplied(weak.r(), weak.g(), weak.b(), 190);
    let mut hover_coord = None;
    let plot_resp = Plot::new("ode_plot")
        .view_aspect(aspect)
        .x_axis_label(x_label)
        .y_axis_label(y_label)
        .legend(egui_plot::Legend::default())
        .show(ui, |plot_ui| {
            draw_phase_plot_contents(tool, plot_ui, palette, is_2d, quiver_color, origins, tips);
            hover_coord = plot_ui.pointer_coordinate().map(|pt| [pt.x, pt.y]);
        });

    attach_ode_plot_accessibility_and_seeding(tool, ui, plot_resp.response, hover_coord, changed);
}

fn draw_phase_plot_contents(
    tool: &mut OdeSolverTool,
    plot_ui: &mut PlotUi<'_>,
    palette: &crate::app::SemanticPalette,
    is_2d: bool,
    quiver_color: egui::Color32,
    origins: Arc<Vec<PlotPoint>>,
    tips: Arc<Vec<PlotPoint>>,
) {
    let quiver_name = if is_2d { "Vector Field" } else { "Slope Field" };
    plot_ui.arrows(
        Arrows::new(
            quiver_name,
            PlotPoints::from_shared(origins),
            PlotPoints::from_shared(tips),
        )
        .color(quiver_color),
    );
    if !is_2d {
        plot_ui.vline(
            VLine::new("t_slice", tool.phase.t_slice)
                .color(palette.info)
                .style(LineStyle::Dashed { length: 4.0 }),
        );
    }
    if is_2d {
        draw_2d_phase_trajectories(tool, plot_ui, palette);
    } else {
        draw_1d_slope_trajectories(tool, plot_ui, palette);
    }
    if let Some(kb) = tool.phase.phase_cursor {
        plot_ui.points(
            Points::new("Seed Cursor", vec![kb])
                .radius(4.5_f32)
                .color(palette.accent),
        );
    }
    if tool.show_annotations && !FiniteStateGuard::diverged(tool) {
        crate::tabs::analysis::ode::annotations::render_ode_callouts(plot_ui, tool);
    }
    tool.callout_manager.render_on_plot(plot_ui);
}

fn draw_2d_phase_trajectories(
    tool: &OdeSolverTool,
    plot_ui: &mut PlotUi<'_>,
    palette: &crate::app::SemanticPalette,
) {
    if !tool.analysis.comparison_mode {
        plot_ui.line(
            Line::new(
                "Phase Orbit (y, v)",
                PlotPoints::from_shared(Arc::clone(&tool.display.display_phase)),
            )
            .color(palette.series_color(0))
            .width(2.0_f32),
        );
        if tool.params.ic_y0.is_finite() && tool.params.ic_v0.is_finite() {
            plot_ui.points(
                Points::new(
                    "Initial State",
                    vec![[tool.params.ic_y0, tool.params.ic_v0]],
                )
                .radius(5.0_f32)
                .color(palette.series_color(0)),
            );
        }
    } else {
        for (idx, (name, pts)) in
            crate::tabs::analysis::ode::phase::projected_comparison_orbits(tool)
                .into_iter()
                .enumerate()
        {
            plot_ui.line(
                Line::new(name, PlotPoints::from_shared(pts))
                    .color(palette.series_color(idx))
                    .width(1.8_f32),
            );
        }
    }
    for (idx, (label, pts, is_history)) in
        crate::tabs::analysis::ode::phase::projected_snapshot_orbits(tool)
            .into_iter()
            .enumerate()
    {
        let base = palette.series_color(idx + 2);
        let (col, dash, width) = if is_history {
            (
                egui::Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), 160),
                5.0_f32,
                1.2_f32,
            )
        } else {
            (base, 6.0_f32, 1.5_f32)
        };
        plot_ui.line(
            Line::new(label, PlotPoints::from_shared(pts))
                .color(col)
                .style(LineStyle::Dashed { length: dash })
                .width(width),
        );
    }
}

fn draw_1d_slope_trajectories(
    tool: &OdeSolverTool,
    plot_ui: &mut PlotUi<'_>,
    palette: &crate::app::SemanticPalette,
) {
    if !tool.analysis.comparison_mode {
        plot_ui.line(
            Line::new(
                "y(t)",
                PlotPoints::from_shared(Arc::clone(&tool.display.display_y)),
            )
            .color(palette.series_color(0))
            .width(2.0_f32),
        );
    } else {
        tool.analysis.comparison_manager.render_on_plot(plot_ui);
    }
    tool.snapshot_manager.render_on_plot(plot_ui);
}
