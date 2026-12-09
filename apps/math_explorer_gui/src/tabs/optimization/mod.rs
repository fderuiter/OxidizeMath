//! Interactive Mathematical Optimization tab hosting Linear Programming (Two-Phase Simplex),
//! Convex Quadratic Programming (Primal Active-Set), Constrained Nonlinear Optimization
//! (`L-BFGS-B`, `ProjectedGradient`, `AugmentedLagrangian`, `NelderMead`), and Multi-Objective
//! Pareto Frontier workbenches.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use crate::accessibility::AccessibleHoverText;
use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;

pub mod lp_tool;
mod lp_ui;
pub mod nonlinear_tool;
mod nonlinear_ui;
pub mod pareto_tool;
mod pareto_ui;
pub mod qp_tool;
mod qp_ui;

/// Interactive Mathematical Optimization tab (`#tab=optimization`).
pub struct OptimizationTab {
    framework: crate::framework::SimulationFramework,
}

impl Default for OptimizationTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("optimization"),
        }
    }
}

pub(super) fn render_tool_header(ui: &mut egui::Ui, tool_name: &str) {
    ui.horizontal(|ui| {
        ui.heading(tool_name);
        let help_btn = ui
            .add(egui::Button::new("❓").min_size(egui::vec2(24.0, 24.0)))
            .accessible_hover_text(format!("Toggle Theory Context Portal for {tool_name}"));
        if help_btn.clicked() {
            let ctx = ui.ctx();
            let next = !ctx.data(|d| {
                d.get_temp::<bool>(egui::Id::new("SHOW_THEORY_PORTAL"))
                    .unwrap_or(false)
            });
            crate::framework::record_theory_portal_toggle(ctx, help_btn.id, next);
        }
    });
    ui.separator();
}

/// Clips a convex 2D polygon `poly` against the half-plane `a_x * x + a_y * y <= rhs`.
pub(super) fn clip_polygon_le(poly: &[[f64; 2]], a_x: f64, a_y: f64, rhs: f64) -> Vec<[f64; 2]> {
    if poly.is_empty() {
        return Vec::new();
    }
    let eval = |pt: [f64; 2]| a_x * pt[0] + a_y * pt[1] - rhs;
    let mut out = Vec::with_capacity(poly.len() + 2);
    for idx in 0..poly.len() {
        let cur = poly[idx];
        let nxt = poly[(idx + 1) % poly.len()];
        let d_cur = eval(cur);
        let d_nxt = eval(nxt);
        let in_cur = d_cur <= 1e-9;
        let in_nxt = d_nxt <= 1e-9;
        if in_cur {
            out.push(cur);
        }
        if in_cur != in_nxt {
            let denom = d_cur - d_nxt;
            if denom.abs() > 1e-12 {
                let t = (d_cur / denom).clamp(0.0, 1.0);
                out.push([
                    cur[0] + t * (nxt[0] - cur[0]),
                    cur[1] + t * (nxt[1] - cur[1]),
                ]);
            }
        }
    }
    out
}

/// Computes segment endpoints of line `a_x * x + a_y * y = rhs` clipped to `[x_min, x_max] x [y_min, y_max]`.
pub(super) fn clip_line_to_box(
    a_x: f64,
    a_y: f64,
    rhs: f64,
    bounds: [f64; 4],
) -> Option<[[f64; 2]; 2]> {
    let [x0, x1, y0, y1] = bounds;
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(4);
    if a_y.abs() > 1e-10 {
        for x in [x0, x1] {
            let y = (rhs - a_x * x) / a_y;
            if y >= y0 - 1e-7 && y <= y1 + 1e-7 {
                pts.push([x, y.clamp(y0, y1)]);
            }
        }
    }
    if a_x.abs() > 1e-10 {
        for y in [y0, y1] {
            let x = (rhs - a_y * y) / a_x;
            if x >= x0 - 1e-7 && x <= x1 + 1e-7 {
                let cand = [x.clamp(x0, x1), y];
                if !pts
                    .iter()
                    .any(|p| (p[0] - cand[0]).hypot(p[1] - cand[1]) < 1e-6)
                {
                    pts.push(cand);
                }
            }
        }
    }
    (pts.len() >= 2).then(|| [pts[0], pts[1]])
}

impl ExplorerTab for OptimizationTab {
    fn name(&self) -> &'static str {
        "Optimization"
    }

    fn academic_domain(&self) -> &'static str {
        "Applied Math"
    }

    fn url_slug(&self) -> &'static str {
        "optimization"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "optimization");
    }

    fn state_revision(&self) -> u64 {
        self.framework.state_revision()
    }

    fn save_state(&self) -> Option<String> {
        self.framework.save_state()
    }

    fn load_state(&mut self, state: &str) {
        self.framework.load_state(state);
    }

    fn select_tool_by_name(&mut self, name: &str) -> bool {
        self.framework.select_tool_by_name(name)
    }

    fn framework(&self) -> Option<&crate::framework::SimulationFramework> {
        Some(&self.framework)
    }

    fn framework_mut(&mut self) -> Option<&mut crate::framework::SimulationFramework> {
        Some(&mut self.framework)
    }
}

inventory::submit! {
    TabDescriptor {
        id: "optimization",
        display_name: "Optimization",
        academic_domain: crate::app::AcademicDomain::AppliedMath,
        legacy_aliases: &[],
        module_tokens: &["pure_math"],
        paper_tokens: &[],
        order: 32,
        build: || Box::new(OptimizationTab::default()),
    }
}

// [cite:pure_math]

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::{MathExplorerApp, ThemeMode};
    use math_explorer::pure_math::analysis::optimization::{LpStatus, QpStatus};

    #[test]
    fn test_optimization_tab_autodiscovery_and_all_four_tools() {
        crate::test_isolation::reset_thread_local_gui_mocks();
        let app = MathExplorerApp::default();
        let tab = app
            .tabs
            .iter()
            .find(|t| t.url_slug() == "optimization")
            .expect("OptimizationTab must be auto-discovered");
        assert_eq!(tab.name(), "Optimization");
        assert_eq!(tab.academic_domain(), "Applied Math");

        let mut local = OptimizationTab::default();
        for tool_id in [
            "LpSimplexTool",
            "QpActiveSetTool",
            "ConstrainedContourTool",
            "ParetoWorkbenchTool",
        ] {
            assert!(local.select_tool_by_name(tool_id), "missing {tool_id}");
            assert_eq!(local.active_tool_id(), Some(tool_id));
        }
    }

    #[test]
    fn test_optimization_solvers_and_three_theme_rendering() {
        crate::test_isolation::reset_thread_local_gui_mocks();
        let lp = lp_tool::LpSimplexTool::default();
        assert_eq!(lp.metrics().status, LpStatus::Optimal);
        assert!(lp.metrics().pivot_path.len() >= 2);

        let qp = qp_tool::QpActiveSetTool::default();
        assert_eq!(qp.metrics().status, QpStatus::Optimal);

        let nl = nonlinear_tool::ConstrainedContourTool::default();
        assert!(nl.metrics().converged);

        let pareto = pareto_tool::ParetoWorkbenchTool::default();
        assert!(pareto.epsilon_frontier_len() >= 5);

        let ctx = egui::Context::default();
        let mut frame = eframe::Frame::_new_kittest();
        let mut app = MathExplorerApp::default();
        let idx = app
            .tabs
            .iter()
            .position(|t| t.url_slug() == "optimization")
            .unwrap();
        app.select_tab(&ctx, idx);
        for tool_id in [
            "LpSimplexTool",
            "QpActiveSetTool",
            "ConstrainedContourTool",
            "ParetoWorkbenchTool",
        ] {
            assert!(app.tabs[idx].select_tool_by_name(tool_id));
            for theme in [ThemeMode::Dark, ThemeMode::Light, ThemeMode::HighContrast] {
                app.theme = theme;
                let _ = ctx.run(egui::RawInput::default(), |ctx| {
                    eframe::App::update(&mut app, ctx, &mut frame);
                });
            }
        }
    }
}

#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test]
    fn wasm_optimization_tab_and_all_four_tools() {
        let mut tab = OptimizationTab::default();
        assert_eq!(tab.url_slug(), "optimization");
        for id in [
            "LpSimplexTool",
            "QpActiveSetTool",
            "ConstrainedContourTool",
            "ParetoWorkbenchTool",
        ] {
            assert!(tab.select_tool_by_name(id));
        }
    }
}
