//! Regression fixtures for small-cost 1D LQR and nonlinear `CubicDyn` iLQR convergence.

use engine_opt::ilqr::{
    ControlModel, IlqrConfig, QuadraticBoxCost, ilqr_workspace_len, solve_ilqr,
};
use engine_opt::{OptError, ScalarWorkspace};
use verified_engine::engine::VerifiedEngine;

struct ScalarLinearModel {
    a: f64,
    b: f64,
}

impl ControlModel for ScalarLinearModel {
    fn state_dim(&self) -> usize {
        1
    }
    fn control_dim(&self) -> usize {
        1
    }
    fn step_and_linearize(
        &self,
        _step: usize,
        x: &[f64],
        u: &[f64],
        x_next: &mut [f64],
        fx: &mut [f64],
        fu: &mut [f64],
    ) -> Result<(), OptError> {
        x_next[0] = self.a * x[0] + self.b * u[0];
        fx[0] = self.a;
        fu[0] = self.b;
        Ok(())
    }
}

struct CubicDyn {
    dt: f64,
}

impl ControlModel for CubicDyn {
    fn state_dim(&self) -> usize {
        1
    }
    fn control_dim(&self) -> usize {
        1
    }
    fn step_and_linearize(
        &self,
        _step: usize,
        x: &[f64],
        u: &[f64],
        x_next: &mut [f64],
        fx: &mut [f64],
        fu: &mut [f64],
    ) -> Result<(), OptError> {
        let dt = self.dt;
        x_next[0] = x[0] + dt * (u[0] - 0.2 * x[0] * x[0] * x[0]);
        fx[0] = 1.0 - 0.6 * dt * x[0] * x[0];
        fu[0] = dt;
        Ok(())
    }
}

fn exact_1d_lqr_cost(a: f64, b: f64, q: f64, r: f64, qf: f64, h: usize, x0: f64) -> f64 {
    let mut p = qf;
    for _ in 0..h {
        let denom = r + b * b * p;
        p = q + a * a * p - (a * b * p) * (a * b * p) / denom;
    }
    0.5 * p * x0 * x0
}

pub(crate) fn verify_small_cost_lqr_and_cubic_dyn() {
    verify_small_cost_1d_lqr();
    verify_small_cost_cubic_dyn();
}

fn verify_small_cost_1d_lqr() {
    const H: usize = 12;
    let model = ScalarLinearModel { a: 1.05, b: 0.5 };
    let (q, r, qf) = (1.0e-8, 1.0e-10, 1.0e-8);
    let cost = QuadraticBoxCost {
        q_diag: &[q],
        r_diag: &[r],
        qf_diag: &[qf],
        x_ref: &[0.0],
        u_ref: &[0.0],
        x_min: None,
        x_max: None,
        bound_weight: 0.0,
    };
    let cfg = IlqrConfig {
        horizon: H,
        max_iterations: 60,
        tolerance: 1.0e-8,
        reg_init: 1.0e-6,
        ..Default::default()
    };
    let mut x_traj = [0.0; H + 1];
    let mut u_traj = [0.0; H];
    let mut ws_buf = [0.0; ilqr_workspace_len(H, 1, 1)];
    let (stats, _) = VerifiedEngine::run_verified(|| {
        let mut ws = ScalarWorkspace::new(&mut ws_buf);
        solve_ilqr(
            &model,
            &cost,
            &cfg,
            &[2.0],
            None,
            None,
            &mut x_traj,
            &mut u_traj,
            &mut ws,
        )
        .expect("small-cost 1D LQR must succeed")
    });
    let expected = exact_1d_lqr_cost(model.a, model.b, q, r, qf, H, 2.0);
    assert!(stats.converged, "1D LQR must converge");
    assert!(
        stats.max_feedforward <= cfg.tolerance,
        "max_feedforward {} exceeded tolerance {}",
        stats.max_feedforward,
        cfg.tolerance
    );
    let rel_err = (stats.total_cost - expected).abs() / expected;
    assert!(
        rel_err < 1.0e-9,
        "1D LQR cost {} diverged from exact Riccati cost {} (rel_err={rel_err:e})",
        stats.total_cost,
        expected
    );
}

const CUBIC_H: usize = 12;

fn solve_cubic_case(
    model: &CubicDyn,
    q: f64,
    r: f64,
    qf: f64,
    cfg: &IlqrConfig,
) -> engine_opt::ilqr::IlqrStats {
    let cost = QuadraticBoxCost {
        q_diag: &[q],
        r_diag: &[r],
        qf_diag: &[qf],
        x_ref: &[0.0],
        u_ref: &[0.0],
        x_min: None,
        x_max: None,
        bound_weight: 0.0,
    };
    let (mut x_traj, mut u_traj) = ([0.0; CUBIC_H + 1], [0.0; CUBIC_H]);
    let mut ws_buf = [0.0; ilqr_workspace_len(CUBIC_H, 1, 1)];
    let (stats, _) = VerifiedEngine::run_verified(|| {
        let mut ws = ScalarWorkspace::new(&mut ws_buf);
        solve_ilqr(
            model,
            &cost,
            cfg,
            &[1.5],
            None,
            None,
            &mut x_traj,
            &mut u_traj,
            &mut ws,
        )
        .expect("CubicDyn iLQR must succeed")
    });
    stats
}

fn verify_small_cost_cubic_dyn() {
    let model = CubicDyn { dt: 0.2 };
    let cfg = IlqrConfig {
        horizon: CUBIC_H,
        max_iterations: 80,
        tolerance: 1.0e-8,
        reg_init: 1.0e-6,
        ..Default::default()
    };
    let s_small = solve_cubic_case(&model, 1.0e-6, 1.0e-8, 1.0e-6, &cfg);
    let s_unit = solve_cubic_case(&model, 1.0, 1.0e-2, 1.0, &cfg);
    assert!(s_small.converged && s_unit.converged);
    assert!(s_small.max_feedforward <= cfg.tolerance);
    assert!(s_unit.max_feedforward <= cfg.tolerance);
    let rel_err = (s_small.total_cost * 1.0e6 - s_unit.total_cost).abs() / s_unit.total_cost;
    assert!(
        rel_err < 1.0e-7,
        "small-cost CubicDyn scaled cost {} vs unit cost {} (rel_err={rel_err:e})",
        s_small.total_cost * 1.0e6,
        s_unit.total_cost
    );
}
