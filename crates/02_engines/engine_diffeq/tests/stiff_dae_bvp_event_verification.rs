// [cite:engine_diffeq]
//! Convergence, stability, and zero-allocation (`VerifiedAllocator`) verification tests for
//! `BdfStepper`, `RosenbrockW2Stepper`, `DaeSolver`, `BvpSolver`, and `EventDetector`.

use engine_diffeq::{
    BdfStepper, BvpSolver, BvpSystem, DaeJacobian, DaeSolver, DaeSystem, EventDetector,
    EventDirection, EventFunction, OdeJacobian, OdeSystem, OwnedByteArena, Rk4Stepper,
    RosenbrockW2Stepper, ScalarWorkspace,
};
use math_scalars::mat_idx;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

mod stiff_dae_bvp_event_regressions;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

struct LinearDecay(f64);

impl OdeSystem<f64> for LinearDecay {
    fn state_dim(&self) -> usize {
        1
    }
    fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -self.0 * y[0];
    }
}

impl OdeJacobian<f64> for LinearDecay {
    fn jacobian(&self, _t: f64, _y: &[f64], out_jac: &mut [f64]) {
        out_jac[0] = -self.0;
    }
}

/// Stiff Van der Pol oscillator: y0' = y1, y1' = mu * ((1 - y0^2) * y1 - y0).
struct VanDerPol {
    mu: f64,
}

impl OdeSystem<f64> for VanDerPol {
    fn state_dim(&self) -> usize {
        2
    }
    fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[1];
        out[1] = self.mu * ((1.0 - y[0] * y[0]) * y[1] - y[0]);
    }
}

impl OdeJacobian<f64> for VanDerPol {
    fn jacobian(&self, _t: f64, y: &[f64], out_jac: &mut [f64]) {
        out_jac[mat_idx(0, 0, 2)] = 0.0;
        out_jac[mat_idx(0, 1, 2)] = 1.0;
        out_jac[mat_idx(1, 0, 2)] = self.mu * (-2.0 * y[0] * y[1] - 1.0);
        out_jac[mat_idx(1, 1, 2)] = self.mu * (1.0 - y[0] * y[0]);
    }
}

/// Stiff index-1 Robertson chemical kinetics DAE:
/// y0' = -0.04 y0 + 1e4 y1 y2
/// y1' =  0.04 y0 - 1e4 y1 y2 - 3e7 y1^2
/// 0   =  y0 + y1 + y2 - 1
struct RobertsonDae;

impl DaeSystem<f64> for RobertsonDae {
    fn state_dim(&self) -> usize {
        3
    }
    fn mass_matrix(&self, out_mass: &mut [f64]) {
        out_mass.fill(0.0);
        out_mass[mat_idx(0, 0, 3)] = 1.0;
        out_mass[mat_idx(1, 1, 3)] = 1.0;
    }
    fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -0.04 * y[0] + 1.0e4 * y[1] * y[2];
        out[1] = 0.04 * y[0] - 1.0e4 * y[1] * y[2] - 3.0e7 * y[1] * y[1];
        out[2] = y[0] + y[1] + y[2] - 1.0;
    }
}

impl DaeJacobian<f64> for RobertsonDae {
    fn jacobian(&self, _t: f64, y: &[f64], out_jac: &mut [f64]) {
        out_jac[mat_idx(0, 0, 3)] = -0.04;
        out_jac[mat_idx(0, 1, 3)] = 1.0e4 * y[2];
        out_jac[mat_idx(0, 2, 3)] = 1.0e4 * y[1];
        out_jac[mat_idx(1, 0, 3)] = 0.04;
        out_jac[mat_idx(1, 1, 3)] = -1.0e4 * y[2] - 6.0e7 * y[1];
        out_jac[mat_idx(1, 2, 3)] = -1.0e4 * y[1];
        out_jac[mat_idx(2, 0, 3)] = 1.0;
        out_jac[mat_idx(2, 1, 3)] = 1.0;
        out_jac[mat_idx(2, 2, 3)] = 1.0;
    }
}

/// Bratu BVP: u'' + lambda * exp(u) = 0, u(0) = 0, u(1) = 0.
struct BratuBvp {
    lambda: f64,
}

impl OdeSystem<f64> for BratuBvp {
    fn state_dim(&self) -> usize {
        2
    }
    fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[1];
        out[1] = -self.lambda * y[0].exp();
    }
}

impl BvpSystem<f64> for BratuBvp {
    fn boundary_residual(&self, ya: &[f64], yb: &[f64], out_res: &mut [f64]) {
        out_res[0] = ya[0];
        out_res[1] = yb[0];
    }
}

struct HarmonicOscillator;

impl OdeSystem<f64> for HarmonicOscillator {
    fn state_dim(&self) -> usize {
        2
    }
    fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[1];
        out[1] = -y[0];
    }
}

struct PositionZeroEvent;

impl EventFunction<f64> for PositionZeroEvent {
    fn eval(&self, _t: f64, y: &[f64]) -> f64 {
        y[0]
    }
}

struct NonAutonomousLinear;

impl OdeSystem<f64> for NonAutonomousLinear {
    fn state_dim(&self) -> usize {
        1
    }
    fn rhs(&self, t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -y[0] + t + 1.0;
    }
}

impl OdeJacobian<f64> for NonAutonomousLinear {
    fn jacobian(&self, _t: f64, _y: &[f64], out_jac: &mut [f64]) {
        out_jac[0] = -1.0;
    }
}

#[test]
fn test_bdf_orders_1_to_5_convergence_and_van_der_pol_stiff() {
    let sys = LinearDecay(1.0);
    let exact = (-1.0_f64).exp();
    let mut scratch = [0.0_f64; 128];

    for order in 1..=5 {
        let mut errs = [0.0_f64; 2];
        for (idx, &n) in [20_usize, 40].iter().enumerate() {
            let dt = 1.0 / (n as f64);
            let mut bdf = BdfStepper::try_new(order, 1e-14, 12).unwrap();
            let mut y = [1.0_f64];
            let mut hist = [0.0_f64; 8];
            // Exact Nordsieck Taylor vector for y(t) = exp(-t) at t=0: (-dt)^j / j!
            let mut term = 1.0_f64;
            hist[0] = 1.0;
            for (j, slot) in hist.iter_mut().enumerate().take(order + 1).skip(1) {
                term *= -dt / (j as f64);
                *slot = term;
            }
            bdf.try_set_initialized(order, dt).unwrap();
            for step in 0..n {
                let mut ws = ScalarWorkspace::new(&mut scratch);
                bdf.try_step_with_jacobian(
                    &sys,
                    (step as f64) * dt,
                    dt,
                    &mut y,
                    &mut hist,
                    &mut ws,
                )
                .unwrap();
            }
            assert_eq!(bdf.order(), order);
            errs[idx] = (y[0] - exact).abs();
        }
        let observed = (errs[0] / errs[1]).log2();
        assert!(
            observed > (order as f64) - 0.25,
            "BDF{order} observed order {observed} (errs: {:?})",
            errs
        );
    }

    // Stiff Van der Pol (mu = 100) with BDF2 and zero heap allocations
    let vdp = VanDerPol { mu: 100.0 };
    let mut bdf = BdfStepper::try_new(2, 1e-10, 15).unwrap();
    let mut y = [2.0_f64, 0.0];
    let mut hist = [0.0_f64; 16];
    let mut arena = OwnedByteArena::with_capacity(4096);
    let (_, metrics) = VerifiedEngine::run_verified(|| {
        for step in 0..200 {
            let mut ws = arena.as_arena();
            bdf.try_step_with_jacobian(
                &vdp,
                (step as f64) * 0.01,
                0.01,
                &mut y,
                &mut hist,
                &mut ws,
            )
            .unwrap();
        }
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!(y[0].is_finite() && y[1].is_finite() && y[0].abs() < 3.0);
}

#[test]
fn test_rosenbrock_w2_convergence_l_stability_and_zero_alloc() {
    let sys = LinearDecay(1.0);
    let exact = (-1.0_f64).exp();
    let solver = RosenbrockW2Stepper::try_new(1e-6_f64, 1e-9).unwrap();
    let mut scratch = [0.0_f64; 128];
    let mut errs = [0.0_f64; 2];

    for (idx, &n) in [20_usize, 40].iter().enumerate() {
        let dt = 1.0 / (n as f64);
        let mut y = [1.0_f64];
        for step in 0..n {
            let mut ws = ScalarWorkspace::new(&mut scratch);
            solver
                .try_step_with_jacobian(&sys, (step as f64) * dt, dt, &mut y, &mut ws)
                .unwrap();
        }
        errs[idx] = (y[0] - exact).abs();
    }
    let order = (errs[0] / errs[1]).log2();
    assert!(order > 1.9, "ROS2 order should be ~2, got {order}");

    // Non-autonomous ODE: y' = -y + t + 1, y(0) = 1 => exact y(t) = t + exp(-t)
    let mut y_na = [1.0_f64];
    for step in 0..40 {
        let mut ws = ScalarWorkspace::new(&mut scratch);
        solver
            .try_step(
                &NonAutonomousLinear,
                (step as f64) * 0.025,
                0.025,
                &mut y_na,
                &mut ws,
            )
            .unwrap();
    }
    let exact_na = 1.0 + (-1.0_f64).exp();
    assert!((y_na[0] - exact_na).abs() < 1e-3);

    // L-stability on ultra-stiff decay lambda = 1e6 + zero heap allocation
    let stiff = LinearDecay(1.0e6);
    let mut y_stiff = [1.0_f64];
    let mut arena = OwnedByteArena::with_capacity(2048);
    let (_, metrics) = VerifiedEngine::run_verified(|| {
        let mut ws = arena.as_arena();
        solver
            .try_step_with_jacobian(&stiff, 0.0, 0.05, &mut y_stiff, &mut ws)
            .unwrap();
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!(y_stiff[0].abs() < 1e-4);
}

#[test]
fn test_robertson_dae_consistent_init_integration_and_zero_alloc() {
    let sys = RobertsonDae;
    let mut solver = DaeSolver::try_new(2, 1e-11, 15).unwrap();
    // Deliberately inconsistent initial algebraic variable y[2] = 0.5 (should become 0.0)
    let mut y = [1.0_f64, 0.0, 0.5];
    let mut hist = [0.0_f64; DaeSolver::<f64>::history_len(3, 2)];
    let mut arena = OwnedByteArena::with_capacity(4096);

    let (_, metrics) = VerifiedEngine::run_verified(|| {
        let mut ws = arena.as_arena();
        solver
            .try_initialize_consistent_with_jacobian(&sys, 0.0, &mut y, &mut ws)
            .unwrap();
        assert!((y[0] + y[1] + y[2] - 1.0).abs() < 1e-12);
        assert!(y[2].abs() < 1e-12);

        let mut t = 0.0;
        let mut dt = 1.0e-4;
        for _ in 0..80 {
            let mut ws = arena.as_arena();
            solver
                .try_step_with_jacobian(&sys, t, dt, &mut y, &mut hist, &mut ws)
                .unwrap();
            t += dt;
            dt = (dt * 1.12).min(0.05);
        }
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!((y[0] + y[1] + y[2] - 1.0).abs() < 1e-10);
    assert!(y[0] < 1.0 && y[0] > 0.85);
    assert!(y[1] > 0.0 && y[2] > 0.0);
}

#[test]
fn test_bratu_bvp_shooting_collocation_and_zero_alloc() {
    // Bratu BVP for lambda = 1.0 has lower-branch solution with u(0.5) ~= 0.140439
    let bvp = BratuBvp { lambda: 1.0 };
    let solver = BvpSolver::try_new(1e-10, 20).unwrap();
    let mut ya = [0.0_f64, 0.5];
    let mut yb = [0.0_f64; 2];

    const NODES: usize = 17;
    let mut t_mesh = [0.0_f64; NODES];
    let mut y_mesh = [0.0_f64; NODES * 2];
    for (i, t_slot) in t_mesh.iter_mut().enumerate() {
        *t_slot = (i as f64) / ((NODES - 1) as f64);
    }

    let mut arena = OwnedByteArena::with_capacity(65_536);
    let (_, metrics) = VerifiedEngine::run_verified(|| {
        let mut ws = arena.as_arena();
        let rep_shoot = solver
            .try_solve_shooting(&bvp, 0.0, 1.0, 40, &mut ya, &mut yb, &mut ws)
            .unwrap();
        assert!(rep_shoot.converged && rep_shoot.residual_norm < 1e-10);

        let mut ws2 = arena.as_arena();
        let rep_coll = solver
            .try_solve_collocation(&bvp, &t_mesh, &mut y_mesh, &mut ws2)
            .unwrap();
        assert!(rep_coll.converged && rep_coll.residual_norm < 1e-10);
    });
    assert_eq!(metrics.heap_allocations, 0);

    // Midpoint u(0.5) from collocation (node 8) and shooting initial slope u'(0)
    let u_mid = y_mesh[8 * 2];
    let slope_coll = y_mesh[1];
    assert!(
        (u_mid - 0.140_439).abs() < 2e-3,
        "Bratu u(0.5) expected ~0.140439, got {u_mid}"
    );
    assert!(
        (ya[1] - slope_coll).abs() < 5e-3,
        "Shooting slope {} and collocation slope {} should agree",
        ya[1],
        slope_coll
    );
}

#[test]
fn test_event_detector_harmonic_zero_crossing_and_zero_alloc() {
    let sys = HarmonicOscillator;
    let rk4 = Rk4Stepper::new();
    let detector_falling = EventDetector::try_new(1e-12_f64, 64, EventDirection::Falling).unwrap();
    let detector_rising = EventDetector::try_new(1e-12_f64, 64, EventDirection::Rising).unwrap();
    let mut arena = OwnedByteArena::with_capacity(2048);

    // Integrate cos(t) from t=1.5 to t=1.7 across pi/2 ~= 1.5707963267948966 (falling zero)
    let t0 = 1.5_f64;
    let dt = 0.2_f64;
    let y0 = [t0.cos(), -t0.sin()];
    let mut f0 = [0.0_f64; 2];
    sys.rhs(t0, &y0, &mut f0);
    let mut y1 = y0;
    let mut f1 = [0.0_f64; 2];
    let mut y_ev = [0.0_f64; 2];

    let (found, metrics) = VerifiedEngine::run_verified(|| {
        let mut ws = arena.as_arena();
        rk4.try_step(&sys, t0, dt, &mut y1, &mut ws).unwrap();
        sys.rhs(t0 + dt, &y1, &mut f1);

        // Rising filter must ignore the falling zero crossing
        let missed = detector_rising
            .try_detect_event(
                &PositionZeroEvent,
                t0,
                dt,
                &y0,
                &f0,
                &y1,
                &f1,
                &mut y_ev,
                &mut ws,
            )
            .unwrap();
        assert!(missed.is_none());

        detector_falling
            .try_detect_event(
                &PositionZeroEvent,
                t0,
                dt,
                &y0,
                &f0,
                &y1,
                &f1,
                &mut y_ev,
                &mut ws,
            )
            .unwrap()
    });
    assert_eq!(metrics.heap_allocations, 0);
    let loc = found.expect("must locate falling crossing at pi/2");
    assert!((loc.t - core::f64::consts::FRAC_PI_2).abs() < 1e-4);
    assert!(y_ev[0].abs() < 1e-11);
    assert!((y_ev[1] + 1.0).abs() < 1e-4);
}
