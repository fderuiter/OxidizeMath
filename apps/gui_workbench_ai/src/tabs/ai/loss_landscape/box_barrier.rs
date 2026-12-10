//! Optional 2D hyper-rectangle box-constraint barrier $[w_{\min}, w_{\max}] \times [b_{\min}, b_{\max}]$
//! for [`super::LossLandscapeTool`] projecting racer particles via [`project_box_in_place`].
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:pure_math]

use super::arena::ParticleArena;
use super::surfaces::{SurfaceEvaluator, SurfaceGrid};
use super::{LossLandscapeTool, LOSS_MIN_SPAN, LOSS_PARAM_MAX_BOUND, LOSS_PARAM_MIN_BOUND};
use crate::app::SemanticPalette;
use crate::camera::Scene3DBuilder;
use crate::framework::enforce_ordered_drag_range;
use eframe::egui::{self, Stroke};
use egui_plot::{Line, LineStyle, MarkerShape, PlotPoints, PlotUi, Points};
use oxidizemath::engine_linalg::nalgebra::Point3;
use oxidizemath::pure_math::analysis::optimization::project_box_in_place;

/// Optional 2D box-constraint barrier configuration for [`LossLandscapeTool`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BoxBarrierConfig {
    /// Whether racer particles are projected onto `[w_bounds] x [b_bounds]`.
    pub enabled: bool,
    /// Inclusive `[w_low, w_high]` weight box barrier bounds.
    pub w_bounds: [f64; 2],
    /// Inclusive `[b_low, b_high]` bias box barrier bounds.
    pub b_bounds: [f64; 2],
}

impl Default for BoxBarrierConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            w_bounds: [0.4, 2.2],
            b_bounds: [-0.2, 1.8],
        }
    }
}

impl BoxBarrierConfig {
    #[inline]
    #[must_use]
    /// `fn` (a method).
    pub const fn is_disabled(&self) -> bool {
        !self.enabled
    }

    #[must_use]
    /// `is_valid` (a method).
    pub fn is_valid(&self) -> bool {
        let [w0, w1] = self.w_bounds;
        let [b0, b1] = self.b_bounds;
        w0.is_finite()
            && w1.is_finite()
            && b0.is_finite()
            && b1.is_finite()
            && (LOSS_PARAM_MIN_BOUND..=LOSS_PARAM_MAX_BOUND).contains(&w0)
            && (LOSS_PARAM_MIN_BOUND..=LOSS_PARAM_MAX_BOUND).contains(&w1)
            && (LOSS_PARAM_MIN_BOUND..=LOSS_PARAM_MAX_BOUND).contains(&b0)
            && (LOSS_PARAM_MIN_BOUND..=LOSS_PARAM_MAX_BOUND).contains(&b1)
            && w0 < w1
            && b0 < b1
    }

    /// `clamp_in_place` (a method).
    pub fn clamp_in_place(&mut self) {
        let [w_min, w_max] = &mut self.w_bounds;
        enforce_ordered_drag_range(
            w_min,
            w_max,
            LOSS_PARAM_MIN_BOUND,
            LOSS_PARAM_MAX_BOUND,
            LOSS_MIN_SPAN,
            false,
            false,
        );
        let [b_min, b_max] = &mut self.b_bounds;
        enforce_ordered_drag_range(
            b_min,
            b_max,
            LOSS_PARAM_MIN_BOUND,
            LOSS_PARAM_MAX_BOUND,
            LOSS_MIN_SPAN,
            false,
            false,
        );
    }

    /// Clamps all active racer positions onto `[w_bounds] x [b_bounds]` via `project_box_in_place`.
    pub fn project_arena_racers(&self, arena: &mut ParticleArena, eval: SurfaceEvaluator<'_>) {
        if !self.enabled {
            return;
        }
        let lower = [self.w_bounds[0], self.b_bounds[0]];
        let upper = [self.w_bounds[1], self.b_bounds[1]];
        for racer in &mut arena.racers {
            let mut coords = [racer.phase.q.x, racer.phase.q.y];
            if project_box_in_place(&mut coords, &lower, &upper).is_ok() {
                if (coords[0] - racer.phase.q.x).abs() > 1e-12 {
                    racer.phase.q.x = coords[0];
                    racer.phase.p.x = 0.0;
                    racer.adam_state.m.x = 0.0;
                }
                if (coords[1] - racer.phase.q.y).abs() > 1e-12 {
                    racer.phase.q.y = coords[1];
                    racer.phase.p.y = 0.0;
                    racer.adam_state.m.y = 0.0;
                }
                let pot = eval.evaluate(racer.phase.q.x, racer.phase.q.y);
                if pot.is_finite() {
                    racer.potential_energy = pot;
                }
            }
        }
    }

    /// Renders side-panel controls for enabling and tuning the 2D box-constraint barrier.
    pub fn draw_ui(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = ui
            .checkbox(&mut self.enabled, "2D Box-Constraint Barrier")
            .changed();
        if self.enabled {
            let clamp_job = egui_plot::parse_prose_with_inline_math(
                "Clamps racers onto [w_min, w_max] × [b_min, b_max]",
                egui::TextStyle::Small,
                ui,
                ui.visuals().weak_text_color(),
            );
            ui.label(clamp_job);
            let [mut w0, mut w1] = self.w_bounds;
            if LossLandscapeTool::draw_ordered_bound_pair(ui, "Barrier w Bounds", &mut w0, &mut w1)
            {
                self.w_bounds = [w0, w1];
                changed = true;
            }
            let [mut b0, mut b1] = self.b_bounds;
            if LossLandscapeTool::draw_ordered_bound_pair(ui, "Barrier b Bounds", &mut b0, &mut b1)
            {
                self.b_bounds = [b0, b1];
                changed = true;
            }
        }
        changed
    }

    /// Draws the feasible box-barrier boundary on the 2D contour plot.
    pub fn draw_2d_overlay(&self, plot_ui: &mut PlotUi<'_>, palette: &SemanticPalette) {
        if !self.enabled {
            return;
        }
        let [w0, w1] = self.w_bounds;
        let [b0, b1] = self.b_bounds;
        let loop_pts = vec![[w0, b0], [w1, b0], [w1, b1], [w0, b1], [w0, b0]];
        plot_ui.line(
            Line::new("Box-Constraint Barrier", PlotPoints::from(loop_pts))
                .color(palette.error)
                .style(LineStyle::Dashed { length: 7.5_f32 })
                .width(2.4_f32),
        );
        plot_ui.points(
            Points::new("Box Vertices", vec![[w0, b0], [w1, b0], [w1, b1], [w0, b1]])
                .color(palette.error)
                .shape(MarkerShape::Square)
                .radius(4.5_f32)
                .companion_visual_only(true),
        );
    }

    /// Projects the 4 box-barrier edges onto the 3D surface mesh.
    pub fn populate_3d_overlay(
        &self,
        scene: &mut Scene3DBuilder,
        grid: &SurfaceGrid,
        eval: SurfaceEvaluator<'_>,
        palette: &SemanticPalette,
    ) {
        if !self.enabled {
            return;
        }
        let [w0, w1] = self.w_bounds;
        let [b0, b1] = self.b_bounds;
        let corners = [[w0, b0], [w1, b0], [w1, b1], [w0, b1], [w0, b0]];
        let samples_per_edge = 16usize;
        let mut r_pts = Vec::with_capacity(corners.len() * samples_per_edge);
        let mut w_pts = Vec::with_capacity(corners.len() * samples_per_edge);
        for edge in corners.windows(2) {
            let (a, b) = (edge[0], edge[1]);
            for s in 0..=samples_per_edge {
                let t = (s as f64) / (samples_per_edge as f64);
                let w = a[0] + t * (b[0] - a[0]);
                let bv = a[1] + t * (b[1] - a[1]);
                let loss = eval.evaluate(w, bv);
                r_pts.push(Point3::from(grid.world_point(w, bv, loss, 0.04)));
                w_pts.push([w, bv, loss]);
            }
        }
        scene.add_polyline_with_world(
            "Box-Constraint Barrier",
            &r_pts,
            &w_pts,
            Stroke::new(2.3_f32, palette.error),
            LineStyle::Dashed { length: 7.0_f32 },
            true,
        );
    }
}
