// [cite:engine_diffeq]
//! Convergence-order, L-stability, Hermite interpolation, and zero-allocation verification for ODE engines.

use engine_diffeq::{
    DiffeqError, Dopri5Stepper, EulerStepper, GaussLegendre4Stepper, HeunStepper,
    ImplicitMidpointStepper, OdeJacobian, OdeSystem, OwnedByteArena, Rk4Stepper, ScalarWorkspace,
    Sdirk2Stepper, try_hermite_interpolate,
};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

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

#[test]
fn test_dopri5_fifth_order_global_convergence_and_hermite() {
    let sys = LinearDecay(1.0);
    let exact = (-1.0_f64).exp();
    let stepper = Dopri5Stepper::try_new(1e-9, 1e-12).unwrap();
    let mut scratch = [0.0_f64; 64];
    let mut errs = [0.0_f64; 3];
    for (idx, &n) in [4_usize, 8, 16].iter().enumerate() {
        let dt = 1.0 / (n as f64);
        let mut y = [1.0_f64];
        for step in 0..n {
            let mut ws = ScalarWorkspace::new(&mut scratch);
            stepper
                .try_step_fixed(&sys, (step as f64) * dt, dt, &mut y, &mut ws)
                .unwrap();
        }
        errs[idx] = (y[0] - exact).abs();
    }
    let order = (errs[0] / errs[1]).log2();
    assert!(order > 4.8, "Dopri5 global order should be ~5, got {order}");

    // Hermite interpolation check on exp(-t) over [0, 0.2]: exact bound h^4/384 ~ 4.17e-6
    let (y0, f0) = ([1.0], [-1.0]);
    let y1 = [(-0.2_f64).exp()];
    let f1 = [-y1[0]];
    let mut mid = [0.0_f64; 1];
    try_hermite_interpolate(&y0, &f0, &y1, &f1, 0.2, 0.5, &mut mid).unwrap();
    assert!((mid[0] - (-0.1_f64).exp()).abs() < 5e-6);
}

#[test]
fn test_sdirk2_second_order_and_l_stability() {
    let smooth = LinearDecay(1.0);
    let exact = (-1.0_f64).exp();
    let solver = Sdirk2Stepper::try_new(1e-12, 12).unwrap();
    let mut scratch = [0.0_f64; 64];
    let mut errs = [0.0_f64; 3];
    for (idx, &n) in [10_usize, 20, 40].iter().enumerate() {
        let dt = 1.0 / (n as f64);
        let mut y = [1.0_f64];
        for step in 0..n {
            let mut ws = ScalarWorkspace::new(&mut scratch);
            solver
                .try_step_with_jacobian(&smooth, (step as f64) * dt, dt, &mut y, &mut ws)
                .unwrap();
        }
        errs[idx] = (y[0] - exact).abs();
    }
    let order = (errs[1] / errs[2]).log2();
    assert!(order > 1.95, "SDIRK2 order should be ~2, got {order}");

    // L-stability on very stiff decay lambda = 1e6, dt = 0.05 -> |R(-5e4)| -> 0
    let stiff = LinearDecay(1.0e6);
    let mut y_stiff = [1.0_f64];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    solver
        .try_step_with_jacobian(&stiff, 0.0, 0.05, &mut y_stiff, &mut ws)
        .unwrap();
    assert!(
        y_stiff[0].abs() < 1e-4,
        "SDIRK2 must damp ultra-stiff modes: {}",
        y_stiff[0]
    );
}

#[test]
fn test_explicit_and_symplectic_steppers_accuracy() {
    let sys = HarmonicOscillator;
    let mut scratch = [0.0_f64; 256];
    let mut y_eu = [1.0, 0.0];
    let mut y_he = [1.0, 0.0];
    let mut y_rk = [1.0, 0.0];
    let mut y_im = [1.0, 0.0];
    let mut y_gl = [1.0, 0.0];
    let im = ImplicitMidpointStepper::try_new(1e-13, 12).unwrap();
    let gl = GaussLegendre4Stepper::try_new(1e-13, 12).unwrap();

    for step in 0..20 {
        let t = (step as f64) * 0.05;
        let mut ws = ScalarWorkspace::new(&mut scratch);
        EulerStepper::new()
            .try_step(&sys, t, 0.05, &mut y_eu, &mut ws)
            .unwrap();
        HeunStepper::new()
            .try_step(&sys, t, 0.05, &mut y_he, &mut ws)
            .unwrap();
        Rk4Stepper::new()
            .try_step(&sys, t, 0.05, &mut y_rk, &mut ws)
            .unwrap();
        im.try_step(&sys, t, 0.05, &mut y_im, &mut ws).unwrap();
        gl.try_step(&sys, t, 0.05, &mut y_gl, &mut ws).unwrap();
    }
    let exact_q = 1.0_f64.cos();
    assert!((y_rk[0] - exact_q).abs() < 1e-6);
    assert!((y_im[0] * y_im[0] + y_im[1] * y_im[1] - 1.0).abs() < 1e-12);
    assert!((y_gl[0] * y_gl[0] + y_gl[1] * y_gl[1] - 1.0).abs() < 1e-12);
    assert!((y_gl[0] - exact_q).abs() < 1e-7);
}

#[test]
fn test_ode_engines_zero_heap_allocations_under_verified_allocator() {
    let sys = HarmonicOscillator;
    let mut dopri = Dopri5Stepper::try_new(1e-8, 1e-10).unwrap();
    let sdirk = Sdirk2Stepper::try_new(1e-11, 12).unwrap();
    let im = ImplicitMidpointStepper::try_new(1e-12, 12).unwrap();
    let gl = GaussLegendre4Stepper::try_new(1e-12, 12).unwrap();
    let mut arena = OwnedByteArena::with_capacity(4096);
    let mut y1 = [1.0_f64, 0.0];
    let mut y2 = [1.0_f64, 0.0];
    let mut y3 = [1.0_f64, 0.0];
    let mut y4 = [1.0_f64, 0.0];

    let (_, metrics) = VerifiedEngine::run_verified(|| {
        let mut ws = arena.as_arena();
        dopri.try_step(&sys, 0.0, 0.05, &mut y1, &mut ws).unwrap();
        sdirk.try_step(&sys, 0.0, 0.05, &mut y2, &mut ws).unwrap();
        im.try_step(&sys, 0.0, 0.05, &mut y3, &mut ws).unwrap();
        gl.try_step(&sys, 0.0, 0.05, &mut y4, &mut ws).unwrap();
    });
    assert_eq!(
        metrics.heap_allocations, 0,
        "ODE engines must perform zero heap allocations"
    );
}

struct ConstantRhs;

impl OdeSystem<f64> for ConstantRhs {
    fn state_dim(&self) -> usize {
        1
    }
    fn rhs(&self, _t: f64, _y: &[f64], out: &mut [f64]) {
        out[0] = 1.0;
    }
}

impl OdeJacobian<f64> for ConstantRhs {
    fn jacobian(&self, _t: f64, _y: &[f64], out_jac: &mut [f64]) {
        out_jac[0] = 0.0;
    }
}

struct NonFiniteRhs(f64);

impl OdeSystem<f64> for NonFiniteRhs {
    fn state_dim(&self) -> usize {
        1
    }
    fn rhs(&self, _t: f64, _y: &[f64], out: &mut [f64]) {
        out[0] = self.0;
    }
}

impl OdeJacobian<f64> for NonFiniteRhs {
    fn jacobian(&self, _t: f64, _y: &[f64], out_jac: &mut [f64]) {
        out_jac[0] = 0.0;
    }
}

struct DecoupledDecayF32 {
    dim: usize,
}

impl OdeSystem<f32> for DecoupledDecayF32 {
    fn state_dim(&self) -> usize {
        self.dim
    }
    fn rhs(&self, _t: f32, y: &[f32], out: &mut [f32]) {
        for i in 0..self.dim {
            out[i] = -((i + 1) as f32) * y[i];
        }
    }
}

impl OdeJacobian<f32> for DecoupledDecayF32 {
    fn jacobian(&self, _t: f32, _y: &[f32], out_jac: &mut [f32]) {
        out_jac.fill(0.0);
        for i in 0..self.dim {
            let idx = i * (self.dim + 1);
            out_jac[idx] = -((i + 1) as f32);
        }
    }
}

#[test]
fn test_implicit_steppers_reject_non_finite_newton_states() {
    let sdirk = Sdirk2Stepper::try_new(1e-10_f64, 8).unwrap();
    let im = ImplicitMidpointStepper::try_new(1e-10_f64, 8).unwrap();
    let gl = GaussLegendre4Stepper::try_new(1e-10_f64, 8).unwrap();
    let mut scratch = [0.0_f64; 128];

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for use_const in [false, true] {
            let mut y = [bad];
            let orig_bits = y[0].to_bits();
            let mut ws = ScalarWorkspace::new(&mut scratch);
            let res_sdirk = if use_const {
                sdirk.try_step_with_jacobian(&ConstantRhs, 0.0, 0.05, &mut y, &mut ws)
            } else {
                sdirk.try_step(&LinearDecay(1.0), 0.0, 0.05, &mut y, &mut ws)
            };
            assert!(matches!(
                res_sdirk,
                Err(DiffeqError::ConvergenceFailed { .. })
            ));
            assert_eq!(y[0].to_bits(), orig_bits);

            let res_im = if use_const {
                im.try_step_with_jacobian(&ConstantRhs, 0.0, 0.05, &mut y, &mut ws)
            } else {
                im.try_step(&LinearDecay(1.0), 0.0, 0.05, &mut y, &mut ws)
            };
            assert!(matches!(res_im, Err(DiffeqError::ConvergenceFailed { .. })));
            assert_eq!(y[0].to_bits(), orig_bits);

            let res_gl = if use_const {
                gl.try_step(&ConstantRhs, 0.0, 0.05, &mut y, &mut ws)
            } else {
                gl.try_step(&LinearDecay(1.0), 0.0, 0.05, &mut y, &mut ws)
            };
            assert!(matches!(res_gl, Err(DiffeqError::ConvergenceFailed { .. })));
            assert_eq!(y[0].to_bits(), orig_bits);
        }

        let rhs_sys = NonFiniteRhs(bad);
        let mut y = [1.0_f64];
        let mut ws = ScalarWorkspace::new(&mut scratch);
        assert!(matches!(
            sdirk.try_step_with_jacobian(&rhs_sys, 0.0, 0.05, &mut y, &mut ws),
            Err(DiffeqError::ConvergenceFailed { .. })
        ));
        assert_eq!(y[0].to_bits(), 1.0_f64.to_bits());
        assert!(matches!(
            im.try_step_with_jacobian(&rhs_sys, 0.0, 0.05, &mut y, &mut ws),
            Err(DiffeqError::ConvergenceFailed { .. })
        ));
        assert_eq!(y[0].to_bits(), 1.0_f64.to_bits());
        assert!(matches!(
            gl.try_step(&rhs_sys, 0.0, 0.05, &mut y, &mut ws),
            Err(DiffeqError::ConvergenceFailed { .. })
        ));
        assert_eq!(y[0].to_bits(), 1.0_f64.to_bits());
    }
}

#[test]
fn test_implicit_steppers_f32_exact_scratch_len_dimensions_1_to_5() {
    let sdirk = Sdirk2Stepper::try_new(1e-5_f32, 12).unwrap();
    let im = ImplicitMidpointStepper::try_new(1e-5_f32, 12).unwrap();
    let gl = GaussLegendre4Stepper::try_new(1e-5_f32, 12).unwrap();
    let dt = 0.02_f32;

    for d in 1..=5 {
        let sys = DecoupledDecayF32 { dim: d };
        let sdirk_len = Sdirk2Stepper::<f32>::scratch_len(d);
        let im_len = ImplicitMidpointStepper::<f32>::scratch_len(d);
        let gl_len = GaussLegendre4Stepper::<f32>::scratch_len(d);

        for offset in [0_usize, 1] {
            let mut sdirk_buf = vec![0.0_f32; sdirk_len + offset];
            let mut im_buf = vec![0.0_f32; im_len + offset];
            let mut gl_buf = vec![0.0_f32; gl_len + offset];

            let mut y_sdirk = vec![1.0_f32; d];
            let mut y_im = vec![1.0_f32; d];
            let mut y_gl = vec![1.0_f32; d];

            let mut ws_sdirk = ScalarWorkspace::new(&mut sdirk_buf[offset..offset + sdirk_len]);
            sdirk
                .try_step(&sys, 0.0, dt, &mut y_sdirk, &mut ws_sdirk)
                .unwrap();
            let mut ws_im = ScalarWorkspace::new(&mut im_buf[offset..offset + im_len]);
            im.try_step(&sys, 0.0, dt, &mut y_im, &mut ws_im).unwrap();
            let mut ws_gl = ScalarWorkspace::new(&mut gl_buf[offset..offset + gl_len]);
            gl.try_step(&sys, 0.0, dt, &mut y_gl, &mut ws_gl).unwrap();

            for i in 0..d {
                let exact = (-((i + 1) as f32) * dt).exp();
                assert!((y_sdirk[i] - exact).abs() < 1e-3);
                assert!((y_im[i] - exact).abs() < 1e-3);
                assert!((y_gl[i] - exact).abs() < 1e-4);
            }
        }
    }
}
