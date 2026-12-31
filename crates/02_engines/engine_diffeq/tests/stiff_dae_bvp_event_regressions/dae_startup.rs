// [cite:engine_diffeq]
//! Regression tests verifying deferred Nordsieck order promotion in `DaeSolver` on step 1:
//! linear DAE exactness (lazy and `try_init_history`), variable initial step sizes, zero
//! step-1 `error_norm`, transactional step-1 rollback, `reset()`, serde round-trip, and
//! order-2+ global convergence with zero heap allocations.

use super::BlowupDae;
use engine_diffeq::{DaeJacobian, DaeSolver, DaeSystem, DiffeqError, OwnedByteArena};
use math_scalars::mat_idx;
use verified_engine::engine::VerifiedEngine;

/// Linear index-1 DAE: y0' = 1, 0 = y1 - 2*y0 - 1 => y0(t) = y0(0) + t, y1(t) = 2*y0(t) + 1.
struct LinearExactDae;

impl DaeSystem<f64> for LinearExactDae {
    fn state_dim(&self) -> usize {
        2
    }
    fn mass_matrix(&self, out_mass: &mut [f64]) {
        out_mass.fill(0.0);
        out_mass[mat_idx(0, 0, 2)] = 1.0;
    }
    fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = 1.0;
        out[1] = y[1] - 2.0 * y[0] - 1.0;
    }
}

impl DaeJacobian<f64> for LinearExactDae {
    fn jacobian(&self, _t: f64, _y: &[f64], out_jac: &mut [f64]) {
        out_jac[mat_idx(0, 0, 2)] = 0.0;
        out_jac[mat_idx(0, 1, 2)] = 0.0;
        out_jac[mat_idx(1, 0, 2)] = -2.0;
        out_jac[mat_idx(1, 1, 2)] = 1.0;
    }
}

/// Exponential decay index-1 DAE: y0' = -y0, 0 = y1 - y0 => y0(t) = y1(t) = exp(-t).
struct ExpDecayDae;

impl DaeSystem<f64> for ExpDecayDae {
    fn state_dim(&self) -> usize {
        2
    }
    fn mass_matrix(&self, out_mass: &mut [f64]) {
        out_mass.fill(0.0);
        out_mass[mat_idx(0, 0, 2)] = 1.0;
    }
    fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -y[0];
        out[1] = y[1] - y[0];
    }
}

impl DaeJacobian<f64> for ExpDecayDae {
    fn jacobian(&self, _t: f64, _y: &[f64], out_jac: &mut [f64]) {
        out_jac[mat_idx(0, 0, 2)] = -1.0;
        out_jac[mat_idx(0, 1, 2)] = 0.0;
        out_jac[mat_idx(1, 0, 2)] = -1.0;
        out_jac[mat_idx(1, 1, 2)] = 1.0;
    }
}

fn run_linear_dae_path(use_init_history: bool, arena: &mut OwnedByteArena) {
    let dt = 0.1_f64;
    let mut solver = DaeSolver::try_new(3, 1e-12_f64, 12).unwrap();
    let mut y = [0.0_f64, 1.0];
    let mut hist = [0.0_f64; DaeSolver::<f64>::history_len(2, 3)];
    if use_init_history {
        solver
            .try_init_history(&LinearExactDae, dt, &y, &mut hist)
            .unwrap();
    }

    for step in 0..10 {
        let mut ws = arena.as_arena();
        let out = solver
            .try_step_with_jacobian(
                &LinearExactDae,
                (step as f64) * dt,
                dt,
                &mut y,
                &mut hist,
                &mut ws,
            )
            .unwrap();
        if step == 0 {
            assert_eq!(solver.order(), 1);
            assert_eq!(out.error_norm, 0.0);
            assert_eq!(&hist[4..6], &[0.0, 0.0]);
        } else if step == 1 {
            assert_eq!(solver.order(), 2);
            assert!(
                out.error_norm < 1e-10,
                "step 2 error_norm={}",
                out.error_norm
            );
        }
    }
    assert!((y[0] - 1.0).abs() < 1e-12, "y0={}", y[0]);
    assert!((y[1] - 3.0).abs() < 1e-12, "y1={}", y[1]);

    solver.reset();
    y = [0.0, 1.0];
    let mut ws = arena.as_arena();
    let out_reset = solver
        .try_step_with_jacobian(&LinearExactDae, 0.0, dt, &mut y, &mut hist, &mut ws)
        .unwrap();
    assert_eq!(solver.order(), 1);
    assert_eq!(out_reset.error_norm, 0.0);
}

#[test]
fn test_dae_linear_exactness_lazy_and_init_history_zero_alloc() {
    let mut arena = OwnedByteArena::with_capacity(4096);
    let (_, metrics) = VerifiedEngine::run_verified(|| {
        run_linear_dae_path(false, &mut arena);
        run_linear_dae_path(true, &mut arena);
    });
    assert_eq!(metrics.heap_allocations, 0);
}

#[test]
fn test_dae_variable_dt_step1_to_step2_linear_exactness_zero_alloc() {
    let mut solver = DaeSolver::try_new(3, 1e-12_f64, 12).unwrap();
    let mut y = [0.0_f64, 1.0];
    let mut hist = [0.0_f64; DaeSolver::<f64>::history_len(2, 3)];
    let mut arena = OwnedByteArena::with_capacity(4096);
    let dts = [0.05_f64, 0.15, 0.1, 0.2, 0.25, 0.25];

    let (_, metrics) = VerifiedEngine::run_verified(|| {
        let mut t = 0.0_f64;
        for (idx, &dt) in dts.iter().enumerate() {
            let mut ws = arena.as_arena();
            let out = solver
                .try_step_with_jacobian(&LinearExactDae, t, dt, &mut y, &mut hist, &mut ws)
                .unwrap();
            t += dt;
            if idx == 0 {
                assert_eq!(solver.order(), 1);
                assert_eq!(out.error_norm, 0.0);
            } else if idx == 1 {
                assert_eq!(solver.order(), 2);
                assert!(
                    out.error_norm < 1e-8,
                    "step 2 error_norm={}",
                    out.error_norm
                );
            }
            assert!((y[0] - t).abs() < 1e-12, "t={t}, y0={}", y[0]);
            assert!((y[1] - (2.0 * t + 1.0)).abs() < 1e-12, "t={t}, y1={}", y[1]);
        }
    });
    assert_eq!(metrics.heap_allocations, 0);
}

fn integrate_exp_dae(max_order: usize, steps: usize, arena: &mut OwnedByteArena) -> f64 {
    let dt = 1.0_f64 / (steps as f64);
    let mut solver = DaeSolver::try_new(max_order, 1e-13_f64, 12).unwrap();
    let mut y = [1.0_f64, 1.0];
    let mut hist = [0.0_f64; DaeSolver::<f64>::history_len(2, 5)];
    let hist_slice = &mut hist[..DaeSolver::<f64>::history_len(2, max_order)];
    for step in 0..steps {
        let mut ws = arena.as_arena();
        let out = solver
            .try_step_with_jacobian(
                &ExpDecayDae,
                (step as f64) * dt,
                dt,
                &mut y,
                hist_slice,
                &mut ws,
            )
            .unwrap();
        if step == 0 {
            assert_eq!(solver.order(), 1);
            assert_eq!(out.error_norm, 0.0);
        }
    }
    let exact = (-1.0_f64).exp();
    (y[0] - exact).abs().max((y[1] - exact).abs())
}

#[test]
fn test_dae_higher_order_convergence_zero_alloc() {
    let mut arena = OwnedByteArena::with_capacity(4096);
    let ((e1_80, e2_20, e2_40, e2_80, e3_20, e3_40, e3_80), metrics) =
        VerifiedEngine::run_verified(|| {
            let e1_80 = integrate_exp_dae(1, 80, &mut arena);
            let e2_20 = integrate_exp_dae(2, 20, &mut arena);
            let e2_40 = integrate_exp_dae(2, 40, &mut arena);
            let e2_80 = integrate_exp_dae(2, 80, &mut arena);
            let e3_20 = integrate_exp_dae(3, 20, &mut arena);
            let e3_40 = integrate_exp_dae(3, 40, &mut arena);
            let e3_80 = integrate_exp_dae(3, 80, &mut arena);
            (e1_80, e2_20, e2_40, e2_80, e3_20, e3_40, e3_80)
        });
    assert_eq!(metrics.heap_allocations, 0);

    let p2_a = (e2_20 / e2_40).log2();
    let p2_b = (e2_40 / e2_80).log2();
    assert!(p2_a > 1.85 && p2_b > 1.9, "BDF2 orders: {p2_a}, {p2_b}");

    let p3_a = (e3_20 / e3_40).log2();
    let p3_b = (e3_40 / e3_80).log2();
    assert!(p3_a > 1.9 && p3_b > 1.9, "BDF3 orders: {p3_a}, {p3_b}");
    assert!(
        e2_80 < e1_80 / 20.0 && e3_80 < e1_80 / 20.0,
        "expected BDF2 ({e2_80}) and BDF3 ({e3_80}) << BDF1 ({e1_80})"
    );
}

#[test]
fn test_dae_step1_newton_failure_preserves_deferred_promotion_zero_alloc() {
    let mut solver = DaeSolver::try_new(3, 1e-10_f64, 8).unwrap();
    let mut y = [1.0_f64, 1.0];
    let mut hist = [0.0_f64; DaeSolver::<f64>::history_len(2, 3)];
    let mut arena = OwnedByteArena::with_capacity(4096);

    let (_, metrics) = VerifiedEngine::run_verified(|| {
        let mut ws_fail = arena.as_arena();
        let err =
            solver.try_step_with_jacobian(&BlowupDae, 0.0, 2.0, &mut y, &mut hist, &mut ws_fail);
        assert!(matches!(err, Err(DiffeqError::ConvergenceFailed { .. })));
        assert_eq!(solver.order(), 1);
        assert_eq!(y, [1.0, 1.0]);

        let mut ws_ok = arena.as_arena();
        let out = solver
            .try_step_with_jacobian(&BlowupDae, 0.0, 0.05, &mut y, &mut hist, &mut ws_ok)
            .unwrap();
        assert_eq!(solver.order(), 1);
        assert_eq!(out.error_norm, 0.0);
    });
    assert_eq!(metrics.heap_allocations, 0);
}

#[cfg(feature = "serde")]
#[test]
fn test_dae_serde_roundtrip_after_step_and_legacy_default() {
    let mut solver = DaeSolver::try_new(3, 1e-12_f64, 12).unwrap();
    let mut y = [0.0_f64, 1.0];
    let mut hist = [0.0_f64; DaeSolver::<f64>::history_len(2, 3)];
    let mut arena = OwnedByteArena::with_capacity(4096);
    {
        let mut ws = arena.as_arena();
        solver
            .try_step_with_jacobian(&LinearExactDae, 0.0, 0.1, &mut y, &mut hist, &mut ws)
            .unwrap();
    }
    let json = serde_json::to_string(&solver).unwrap();
    let mut restored: DaeSolver<f64> = serde_json::from_str(&json).unwrap();
    assert_eq!(restored, solver);
    let mut ws = arena.as_arena();
    let out = restored
        .try_step_with_jacobian(&LinearExactDae, 0.1, 0.1, &mut y, &mut hist, &mut ws)
        .unwrap();
    assert_eq!(restored.order(), 2);
    assert!(out.error_norm < 1e-10);
}
