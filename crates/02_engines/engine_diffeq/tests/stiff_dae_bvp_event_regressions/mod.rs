// [cite:engine_diffeq]
//! Regression tests for transactional BDF/DAE step retries, unscaled algebraic rows,
//! small-`dt` DAE motion and nonlinear constraint accuracy, `f32` DAE stepping, and
//! permuted/coupled mass matrix consistent initialization.

use engine_diffeq::{
    BdfStepper, DaeJacobian, DaeSolver, DaeSystem, DiffeqError, OdeJacobian, OdeSystem,
    OwnedByteArena, ScalarWorkspace,
};
use math_scalars::mat_idx;
use verified_engine::engine::VerifiedEngine;

mod dae_startup;

/// Finite-time blowup ODE: y' = y^2, y(0) = 1 => y(t) = 1 / (1 - t).
struct BlowupOde;

impl OdeSystem<f64> for BlowupOde {
    fn state_dim(&self) -> usize {
        1
    }
    fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0] * y[0];
    }
}

impl OdeJacobian<f64> for BlowupOde {
    fn jacobian(&self, _t: f64, y: &[f64], out_jac: &mut [f64]) {
        out_jac[0] = 2.0 * y[0];
    }
}

/// Blowup DAE: y0' = y0^2, 0 = y1 - y0^2.
struct BlowupDae;

impl DaeSystem<f64> for BlowupDae {
    fn state_dim(&self) -> usize {
        2
    }
    fn mass_matrix(&self, out_mass: &mut [f64]) {
        out_mass.fill(0.0);
        out_mass[mat_idx(0, 0, 2)] = 1.0;
    }
    fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0] * y[0];
        out[1] = y[1] - y[0] * y[0];
    }
}

impl DaeJacobian<f64> for BlowupDae {
    fn jacobian(&self, _t: f64, y: &[f64], out_jac: &mut [f64]) {
        out_jac[mat_idx(0, 0, 2)] = 2.0 * y[0];
        out_jac[mat_idx(0, 1, 2)] = 0.0;
        out_jac[mat_idx(1, 0, 2)] = -2.0 * y[0];
        out_jac[mat_idx(1, 1, 2)] = 1.0;
    }
}

/// Unit-slope DAE with nonlinear algebraic constraint: y0' = 1, 0 = y1^2 - (y0 + 1).
struct NonlinearConstraintDae;

impl DaeSystem<f64> for NonlinearConstraintDae {
    fn state_dim(&self) -> usize {
        2
    }
    fn mass_matrix(&self, out_mass: &mut [f64]) {
        out_mass.fill(0.0);
        out_mass[mat_idx(0, 0, 2)] = 1.0;
    }
    fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = 1.0;
        out[1] = y[1] * y[1] - (y[0] + 1.0);
    }
}

impl DaeJacobian<f64> for NonlinearConstraintDae {
    fn jacobian(&self, _t: f64, y: &[f64], out_jac: &mut [f64]) {
        out_jac[mat_idx(0, 0, 2)] = 0.0;
        out_jac[mat_idx(0, 1, 2)] = 0.0;
        out_jac[mat_idx(1, 0, 2)] = -1.0;
        out_jac[mat_idx(1, 1, 2)] = 2.0 * y[1];
    }
}

/// `f32` linear-drift DAE: y0' = 1, 0 = y1 - y0 - 1.
struct LinearDriftDaeF32;

impl DaeSystem<f32> for LinearDriftDaeF32 {
    fn state_dim(&self) -> usize {
        2
    }
    fn mass_matrix(&self, out_mass: &mut [f32]) {
        out_mass.fill(0.0);
        out_mass[mat_idx(0, 0, 2)] = 1.0;
    }
    fn rhs(&self, _t: f32, y: &[f32], out: &mut [f32]) {
        out[0] = 1.0;
        out[1] = y[1] - y[0] - 1.0;
    }
}

impl DaeJacobian<f32> for LinearDriftDaeF32 {
    fn jacobian(&self, _t: f32, _y: &[f32], out_jac: &mut [f32]) {
        out_jac[mat_idx(0, 0, 2)] = 0.0;
        out_jac[mat_idx(0, 1, 2)] = 0.0;
        out_jac[mat_idx(1, 0, 2)] = -1.0;
        out_jac[mat_idx(1, 1, 2)] = 1.0;
    }
}

/// Permuted mass-matrix DAE: M = [[0, 1], [0, 0]], y1 is differential, y0 is algebraic.
struct PermutedMassDae;

impl DaeSystem<f64> for PermutedMassDae {
    fn state_dim(&self) -> usize {
        2
    }
    fn mass_matrix(&self, out_mass: &mut [f64]) {
        out_mass.fill(0.0);
        out_mass[mat_idx(0, 1, 2)] = 1.0;
    }
    fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -y[1];
        out[1] = y[0] - 2.0 * y[1] - 1.0;
    }
}

impl DaeJacobian<f64> for PermutedMassDae {
    fn jacobian(&self, _t: f64, _y: &[f64], out_jac: &mut [f64]) {
        out_jac[mat_idx(0, 0, 2)] = 0.0;
        out_jac[mat_idx(0, 1, 2)] = -1.0;
        out_jac[mat_idx(1, 0, 2)] = 1.0;
        out_jac[mat_idx(1, 1, 2)] = -2.0;
    }
}

/// Scaled coupled mass-matrix DAE: M = [[1e-10, 1e-10], [0, 0]], 0 = y0 - 3*y1 - 4.
struct ScaledCoupledMassDae;

impl DaeSystem<f64> for ScaledCoupledMassDae {
    fn state_dim(&self) -> usize {
        2
    }
    fn mass_matrix(&self, out_mass: &mut [f64]) {
        out_mass.fill(0.0);
        out_mass[mat_idx(0, 0, 2)] = 1.0e-10;
        out_mass[mat_idx(0, 1, 2)] = 1.0e-10;
    }
    fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = 0.0;
        out[1] = y[0] - 3.0 * y[1] - 4.0;
    }
}

#[test]
fn test_bdf_rejected_step_and_buffer_too_small_retries_zero_alloc() {
    let mut bdf = BdfStepper::try_new(3, 1e-10_f64, 8).unwrap();
    let mut y = [1.0_f64];
    let mut hist = [0.0_f64; BdfStepper::<f64>::history_len(1, 3)];
    let mut tiny = [0.0_f64; 2];
    let mut arena = OwnedByteArena::with_capacity(2048);

    // Rejected uninitialized step must not mutate history or state.
    let mut ws = arena.as_arena();
    let err0 = bdf.try_step_with_jacobian(&BlowupOde, 0.0, 2.0, &mut y, &mut hist, &mut ws);
    assert!(matches!(err0, Err(DiffeqError::ConvergenceFailed { .. })));
    assert_eq!(y, [1.0]);
    assert_eq!(hist, [0.0; 4]);

    // Advance one valid step at dt = 0.05 to reach BDF2 with populated Nordsieck history.
    {
        let mut ws = arena.as_arena();
        bdf.try_step_with_jacobian(&BlowupOde, 0.0, 0.05, &mut y, &mut hist, &mut ws)
            .unwrap();
    }
    let (y_saved, hist_saved, order_saved) = (y, hist, bdf.order());

    let (_, metrics) = VerifiedEngine::run_verified(|| {
        let mut small_ws = ScalarWorkspace::new(&mut tiny);
        let err_buf =
            bdf.try_step_with_jacobian(&BlowupOde, 0.05, 0.05, &mut y, &mut hist, &mut small_ws);
        assert!(matches!(err_buf, Err(DiffeqError::Math(_))));
        assert_eq!((y, hist, bdf.order()), (y_saved, hist_saved, order_saved));

        let mut ws = arena.as_arena();
        let err_conv =
            bdf.try_step_with_jacobian(&BlowupOde, 0.05, 0.5, &mut y, &mut hist, &mut ws);
        assert!(matches!(
            err_conv,
            Err(DiffeqError::ConvergenceFailed { .. })
        ));
        assert_eq!((y, hist, bdf.order()), (y_saved, hist_saved, order_saved));

        let mut ws_ok = arena.as_arena();
        bdf.try_step_with_jacobian(&BlowupOde, 0.05, 0.05, &mut y, &mut hist, &mut ws_ok)
            .unwrap();
    });
    assert_eq!(metrics.heap_allocations, 0);
    let exact = 1.0 / (1.0 - 0.10);
    assert!(
        (y[0] - exact).abs() < 2e-2,
        "expected ~{exact}, got {}",
        y[0]
    );
}

#[test]
fn test_dae_rejected_step_and_buffer_too_small_retries_zero_alloc() {
    let mut solver = DaeSolver::try_new(3, 1e-10_f64, 8).unwrap();
    let mut y = [1.0_f64, 1.0];
    let mut hist = [0.0_f64; DaeSolver::<f64>::history_len(2, 3)];
    let mut tiny = [0.0_f64; 4];
    let mut arena = OwnedByteArena::with_capacity(4096);

    for step in 0..2 {
        let mut ws = arena.as_arena();
        solver
            .try_step_with_jacobian(
                &BlowupDae,
                (step as f64) * 0.05,
                0.05,
                &mut y,
                &mut hist,
                &mut ws,
            )
            .unwrap();
    }
    let (y_saved, hist_saved, order_saved) = (y, hist, solver.order());

    let (_, metrics) = VerifiedEngine::run_verified(|| {
        let mut small_ws = ScalarWorkspace::new(&mut tiny);
        let err_buf =
            solver.try_step_with_jacobian(&BlowupDae, 0.1, 0.05, &mut y, &mut hist, &mut small_ws);
        assert!(matches!(err_buf, Err(DiffeqError::Math(_))));
        assert_eq!(
            (y, hist, solver.order()),
            (y_saved, hist_saved, order_saved)
        );

        let mut ws = arena.as_arena();
        let err_conv =
            solver.try_step_with_jacobian(&BlowupDae, 0.1, 2.0, &mut y, &mut hist, &mut ws);
        assert!(matches!(
            err_conv,
            Err(DiffeqError::ConvergenceFailed { .. })
        ));
        assert_eq!(
            (y, hist, solver.order()),
            (y_saved, hist_saved, order_saved)
        );

        let mut ws_ok = arena.as_arena();
        solver
            .try_step_with_jacobian(&BlowupDae, 0.1, 0.05, &mut y, &mut hist, &mut ws_ok)
            .unwrap();
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!((y[1] - y[0] * y[0]).abs() < 1e-9);
}

#[test]
fn test_dae_small_dt_motion_and_nonlinear_algebraic_accuracy_zero_alloc() {
    let tol = 1.0e-6_f64;
    let dt = 1.0e-6_f64;
    let mut solver = DaeSolver::try_new(2, tol, 12).unwrap();
    // Deliberately inconsistent initial algebraic variable (0.5 drift from sqrt(1) = 1.0).
    let mut y = [0.0_f64, 1.5];
    let mut hist = [0.0_f64; DaeSolver::<f64>::history_len(2, 2)];
    let mut arena = OwnedByteArena::with_capacity(4096);

    let (_, metrics) = VerifiedEngine::run_verified(|| {
        for step in 0..1000 {
            let mut ws = arena.as_arena();
            solver
                .try_step_with_jacobian(
                    &NonlinearConstraintDae,
                    (step as f64) * dt,
                    dt,
                    &mut y,
                    &mut hist,
                    &mut ws,
                )
                .unwrap();
            let alg_res = (y[1] * y[1] - (y[0] + 1.0)).abs();
            assert!(
                alg_res <= tol * (1.0 + y[1].abs()),
                "step {step} algebraic residual {alg_res} exceeded unscaled tol"
            );
        }
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!(
        (y[0] - 1.0e-3).abs() < 1.0e-6,
        "expected y[0] ~= 1e-3, got {}",
        y[0]
    );
    assert!((y[1] - (1.001_f64).sqrt()).abs() < 1.0e-6);
}

#[test]
fn test_dae_f32_small_dt_steps_and_zero_alloc() {
    let tol = 1.0e-5_f32;
    let dt = 1.0e-6_f32;
    let mut solver = DaeSolver::try_new(2, tol, 12).unwrap();
    let mut y = [0.0_f32, 1.5_f32];
    let mut hist = [0.0_f32; DaeSolver::<f32>::history_len(2, 2)];
    let mut arena = OwnedByteArena::with_capacity(4096);

    let (_, metrics) = VerifiedEngine::run_verified(|| {
        for step in 0..100 {
            let mut ws = arena.as_arena();
            solver
                .try_step_with_jacobian(
                    &LinearDriftDaeF32,
                    (step as f32) * dt,
                    dt,
                    &mut y,
                    &mut hist,
                    &mut ws,
                )
                .unwrap();
            let alg_res = (y[1] - y[0] - 1.0_f32).abs();
            assert!(alg_res <= tol * (1.0_f32 + y[1].abs()));
        }
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!(
        (y[0] - 1.0e-4_f32).abs() < 1.0e-5_f32,
        "got y[0] = {}",
        y[0]
    );
}

#[test]
fn test_dae_permuted_and_scaled_coupled_mass_consistent_init_zero_alloc() {
    let solver = DaeSolver::try_new(2, 1e-12_f64, 10).unwrap();
    let mut y_perm_fd = [0.0_f64, 3.0];
    let mut y_perm_jac = [0.0_f64, 3.0];
    let mut y_coupled = [2.0_f64, 2.0];
    let mut arena = OwnedByteArena::with_capacity(4096);

    let (_, metrics) = VerifiedEngine::run_verified(|| {
        let mut ws1 = arena.as_arena();
        solver
            .try_initialize_consistent(&PermutedMassDae, 0.0, &mut y_perm_fd, &mut ws1)
            .unwrap();
        let mut ws2 = arena.as_arena();
        solver
            .try_initialize_consistent_with_jacobian(
                &PermutedMassDae,
                0.0,
                &mut y_perm_jac,
                &mut ws2,
            )
            .unwrap();
        let mut ws3 = arena.as_arena();
        solver
            .try_initialize_consistent(&ScaledCoupledMassDae, 0.0, &mut y_coupled, &mut ws3)
            .unwrap();
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!((y_perm_fd[1] - 3.0).abs() < 1e-12 && (y_perm_fd[0] - 7.0).abs() < 1e-12);
    assert!((y_perm_jac[1] - 3.0).abs() < 1e-12 && (y_perm_jac[0] - 7.0).abs() < 1e-12);
    assert!((y_coupled[0] - 4.0).abs() < 1e-12 && y_coupled[1].abs() < 1e-12);
}
