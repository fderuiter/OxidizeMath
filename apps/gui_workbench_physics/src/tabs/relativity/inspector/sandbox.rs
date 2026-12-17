#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Custom AST metric connection evaluation and radial/throat profiles for [`ChristoffelInspectorTool`].

use eframe::egui;
use oxidizemath::engine_linalg::StaticVec as SVector;
use oxidizemath::physics::high_energy::{SymbolicLapseConnection4D, SymbolicWormholeConnection3D};
use oxidizemath::pure_math::tensor::StaticMetric;

use super::super::playground::sandbox::{MIN_REGULAR_LAPSE, MIN_REGULAR_THROAT};
use super::{ChristoffelEvaluation, ChristoffelInspectorTool, InspectorManifold};

impl ChristoffelInspectorTool {
    pub(super) fn draw_inspector_sandbox_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut quick_changed = false;
        if self.state.manifold == InspectorManifold::CustomRadialLapse4D {
            ui.horizontal_wrapped(|ui| {
                ui.small("Templates:");
                for (label, expr) in [
                    ("Schwarzschild (1 - 2/r)", "1 - 2 / r"),
                    ("Reissner-Nordstrom", "1 - Rs / r + q^2 / r^2"),
                ] {
                    if ui
                        .add(egui::Button::new(label).min_size(egui::vec2(24.0, 24.0)))
                        .clicked()
                    {
                        self.set_custom_lapse_expression(expr);
                        quick_changed = true;
                    }
                }
            });
        }
        let changed = match self.state.manifold {
            InspectorManifold::CustomRadialLapse4D => self.sandbox.lapse_bar.ui(ui),
            InspectorManifold::CustomWormhole3D => self.sandbox.wormhole_bar.ui(ui),
            _ => false,
        };
        if changed {
            self.sync_sandbox_to_state();
        }
        changed || quick_changed
    }

    pub(super) fn sync_sandbox_to_state(&mut self) {
        self.state.custom_lapse_expr = self.sandbox.lapse_bar.raw_text.clone();
        self.state.custom_wormhole_expr = self.sandbox.wormhole_bar.raw_text.clone();
        self.state.custom_params = self.sandbox.merged_params_map();
    }

    pub(super) fn evaluate_custom_lapse(&self) -> Option<ChristoffelEvaluation> {
        let s = &self.state;
        let expr = self.sandbox.lapse_bar.cached_expr()?;
        let compiled = self.sandbox.lapse_bar.active_compiled()?;
        let params = self.sandbox.lapse_bar.param_slice();
        let f_here = compiled.eval_2d(s.radial_coord, s.scale_radius, params);
        if !f_here.is_finite() || f_here <= MIN_REGULAR_LAPSE {
            return None;
        }
        let sym = SymbolicLapseConnection4D::compile(expr).ok()?;
        let bound = sym.bind(s.scale_radius, params);
        let pt = SVector::<f64, 4>::new(0.0, s.radial_coord, s.theta, 0.4);
        Self::pack_eval::<_, 4>(&bound, &pt)
    }

    pub(super) fn evaluate_custom_wormhole(&self) -> Option<ChristoffelEvaluation> {
        let s = &self.state;
        let expr = self.sandbox.wormhole_bar.cached_expr()?;
        let compiled = self.sandbox.wormhole_bar.active_compiled()?;
        let params = self.sandbox.wormhole_bar.param_slice();
        let b_here = compiled.eval_2d(s.radial_coord, s.scale_radius, params);
        if !b_here.is_finite() || b_here <= MIN_REGULAR_THROAT {
            return None;
        }
        let sym = SymbolicWormholeConnection3D::compile(expr).ok()?;
        let bound = sym.bind(s.scale_radius, params);
        let pt = SVector::<f64, 3>::new(0.0, s.radial_coord, 0.4);
        Self::pack_eval::<_, 3>(&bound, &pt)
    }

    pub(super) fn custom_lapse_profiles(&self, rs: f64, n: usize) -> Vec<(String, Vec<[f64; 2]>)> {
        let Some(expr) = self.sandbox.lapse_bar.cached_expr() else {
            return Vec::new();
        };
        let Ok(sym) = SymbolicLapseConnection4D::compile(expr) else {
            return Vec::new();
        };
        let params = self.sandbox.lapse_bar.param_slice();
        let bound = sym.bind(rs, params);
        let r_start = (1.12 * self.sandbox.estimate_lapse_horizon(rs)).max(0.5);
        let mut g00 = Vec::with_capacity(n);
        let mut g11 = Vec::with_capacity(n);
        for i in 0..n {
            let r = r_start + 14.0 * (i as f64) / ((n - 1) as f64);
            let pt = SVector::<f64, 4>::new(0.0, r, self.state.theta, 0.0);
            if let Ok(g) = bound.christoffel_at(&pt) {
                g00.push([r, g[1][(0, 0)]]);
                g11.push([r, g[0][(0, 1)]]);
            }
        }
        vec![
            ("Gamma^r_(ct ct)(r) [Custom f(r)]".to_string(), g00),
            ("Gamma^ct_(ct r)(r) [Custom f(r)]".to_string(), g11),
        ]
    }

    pub(super) fn custom_wormhole_profiles(
        &self,
        b0: f64,
        n: usize,
    ) -> Vec<(String, Vec<[f64; 2]>)> {
        let Some(expr) = self.sandbox.wormhole_bar.cached_expr() else {
            return Vec::new();
        };
        let Ok(sym) = SymbolicWormholeConnection3D::compile(expr) else {
            return Vec::new();
        };
        let params = self.sandbox.wormhole_bar.param_slice();
        let bound = sym.bind(b0, params);
        let mut g_phi = Vec::with_capacity(n);
        let mut g_l = Vec::with_capacity(n);
        for i in 0..n {
            let l = -8.0 + 16.0 * (i as f64) / ((n - 1) as f64);
            let pt = SVector::<f64, 3>::new(0.0, l, 0.0);
            if let Ok(g) = bound.christoffel_at(&pt) {
                g_phi.push([l, g[2][(1, 2)]]);
                g_l.push([l, 0.1 * g[1][(2, 2)]]);
            }
        }
        vec![
            ("Gamma^phi_(l phi)(l) [Custom b(l)]".to_string(), g_phi),
            ("0.1 * Gamma^l_(phi phi)(l) [Custom b(l)]".to_string(), g_l),
        ]
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{ChristoffelInspectorTool, InspectorManifold};

    #[test]
    fn reissner_nordstrom_inspector_matches_symbolic_christoffel_within_1e_9() {
        let mut tool = ChristoffelInspectorTool::default();
        tool.state.manifold = InspectorManifold::CustomRadialLapse4D;
        tool.state.scale_radius = 2.0;
        tool.state.radial_coord = 4.5;
        tool.set_custom_lapse_expression("1 - Rs / r + q^2 / r^2");
        let mut params = BTreeMap::new();
        params.insert("q".to_string(), 0.65);
        tool.sandbox.lapse_bar.set_params_map(&params);
        tool.sync_sandbox_to_state();

        let eval = tool
            .evaluate_current()
            .expect("valid Reissner-Nordstrom evaluation");
        assert_eq!(eval.dim, 4);
        assert!(
            eval.max_abs_diff < 1e-9,
            "expected max_abs_diff < 1e-9, got {:e}",
            eval.max_abs_diff
        );

        let profiles = tool.custom_lapse_profiles(2.0, 64);
        assert_eq!(profiles.len(), 2);
        assert_eq!(profiles[0].1.len(), 64);
        let opts = plot_workbench::export::ExportOptions::default();
        if let Ok(png) = plot_workbench::export::export_custom_png(&profiles, &opts) {
            let _ = std::fs::write(
                crate::test_isolation::unique_temp_artifact_path(
                    "reissner_nordstrom_christoffel_profiles.png",
                ),
                png,
            );
        }
    }

    #[test]
    fn custom_wormhole_inspector_matches_symbolic_christoffel_within_1e_9() {
        let mut tool = ChristoffelInspectorTool::default();
        tool.state.manifold = InspectorManifold::CustomWormhole3D;
        tool.state.scale_radius = 1.5;
        tool.state.radial_coord = 2.0;
        tool.sandbox
            .wormhole_bar
            .set_expression("sqrt(b0^2 + l^2 + a * l^4)");
        let mut params = BTreeMap::new();
        params.insert("a".to_string(), 0.05);
        tool.sandbox.wormhole_bar.set_params_map(&params);
        tool.sync_sandbox_to_state();

        let eval = tool
            .evaluate_current()
            .expect("valid custom wormhole evaluation");
        assert_eq!(eval.dim, 3);
        assert!(
            eval.max_abs_diff < 1e-9,
            "expected max_abs_diff < 1e-9, got {:e}",
            eval.max_abs_diff
        );
    }
}
