//! Verifies `#![no_std]`-compatible `BaoabLangevinSolver::try_new` and `Sriw1Solver` bounds under `VerifiedAllocator`.

use engine_diffeq::{
    BaoabLangevinSolver, BaoabParams, OxidizeRng, ScalarWorkspace, SdeSystem, Sriw1Solver,
    StochasticCalculus,
};
use math_commons::error::MathError;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn baoab_try_new_rejects_invalid_mass_and_dt_without_allocating() {
    let base = BaoabParams {
        mass: 1.0_f64,
        friction: 0.5,
        temperature: 1.0,
        dt: 0.01,
    };

    let (ok, _) = VerifiedEngine::run_verified(|| {
        assert_eq!(
            BaoabLangevinSolver::try_new(BaoabParams { mass: 0.0, ..base }),
            Err(MathError::StrictlyOutOfBounds {
                value: 0.0,
                min: 0.0,
                max: f64::INFINITY,
            })
        );
        assert!(matches!(
            BaoabLangevinSolver::try_new(BaoabParams {
                mass: f64::INFINITY,
                ..base
            }),
            Err(MathError::StrictlyOutOfBounds { .. })
        ));
        assert_eq!(
            BaoabLangevinSolver::try_new(BaoabParams { dt: 0.0, ..base }),
            Err(MathError::StrictlyOutOfBounds {
                value: 0.0,
                min: 0.0,
                max: f64::INFINITY,
            })
        );
        assert!(matches!(
            BaoabLangevinSolver::try_new(BaoabParams {
                dt: f64::NAN,
                ..base
            }),
            Err(MathError::StrictlyOutOfBounds { .. })
        ));
        let checked = BaoabLangevinSolver::try_new(base).expect("valid BAOAB params");
        checked == BaoabLangevinSolver::new(base)
    });
    assert!(ok);
}

#[test]
fn baoab_try_new_rejects_negative_bath_parameters_without_allocating() {
    let base = BaoabParams {
        mass: 1.0_f64,
        friction: 0.5,
        temperature: 1.0,
        dt: 0.01,
    };

    let (ok, _) = VerifiedEngine::run_verified(|| {
        assert_eq!(
            BaoabLangevinSolver::try_new(BaoabParams {
                friction: -0.1,
                ..base
            }),
            Err(MathError::OutOfBounds {
                value: -0.1,
                min: 0.0,
                max: f64::INFINITY,
            })
        );
        assert_eq!(
            BaoabLangevinSolver::try_new(BaoabParams {
                temperature: -1.0,
                ..base
            }),
            Err(MathError::OutOfBounds {
                value: -1.0,
                min: 0.0,
                max: f64::INFINITY,
            })
        );
        BaoabLangevinSolver::try_new(BaoabParams {
            friction: 0.0,
            temperature: 0.0,
            ..base
        })
        .is_ok()
    });
    assert!(ok);
}

struct MultiChannelF32Sde;

impl SdeSystem<f32> for MultiChannelF32Sde {
    fn state_dim(&self) -> usize {
        2
    }
    fn wiener_dim(&self) -> usize {
        2
    }
    fn drift(&self, _t: f32, x: &[f32], out: &mut [f32]) {
        out[0] = -0.4 * x[0];
        out[1] = -0.3 * x[1];
    }
    fn diffusion(&self, _t: f32, x: &[f32], out: &mut [f32]) {
        let (c0, c1) = ((1.0 + x[0] * x[0]).sqrt(), (1.0 + x[1] * x[1]).sqrt());
        out[0] = 0.2 * c0;
        out[1] = 0.1 * c0;
        out[2] = -0.1 * c1;
        out[3] = 0.25 * c1;
    }
}

struct ZeroWienerOde;

impl SdeSystem<f64> for ZeroWienerOde {
    fn state_dim(&self) -> usize {
        1
    }
    fn wiener_dim(&self) -> usize {
        0
    }
    fn drift(&self, _t: f64, x: &[f64], out: &mut [f64]) {
        out[0] = -x[0];
    }
    fn diffusion(&self, _t: f64, _x: &[f64], _out: &mut [f64]) {}
}

#[test]
fn sriw1_f32_zero_dw_zero_wiener_and_scratch_bounds_zero_alloc() {
    let solver = Sriw1Solver::new(StochasticCalculus::Stratonovich);
    let exact_len = solver.scratch_len(2, 2);
    let mut exact_buf = vec![0.0_f32; exact_len];
    let mut short_buf = vec![0.0_f32; exact_len - 1];
    let mut state_f32 = [0.5_f32, -0.4_f32];
    let mut rng = OxidizeRng::new(0xF320_5210_0001);

    let (ok, _) = VerifiedEngine::run_verified(|| {
        assert!(
            solver
                .try_step(
                    &MultiChannelF32Sde,
                    0.0,
                    0.02,
                    &mut state_f32,
                    &mut ScalarWorkspace::new(&mut short_buf),
                    &mut rng,
                )
                .is_err()
        );
        let mut ws = ScalarWorkspace::new(&mut exact_buf);
        solver
            .try_step(
                &MultiChannelF32Sde,
                0.0,
                0.02,
                &mut state_f32,
                &mut ws,
                &mut rng,
            )
            .unwrap();
        solver
            .try_step_with_correlated_increments(
                &MultiChannelF32Sde,
                0.02,
                0.02,
                &[0.0; 2],
                &[0.0; 2],
                &mut state_f32,
                &mut ws,
            )
            .unwrap();
        let (mut ode_state, mut ode_buf) = ([1.0_f64], [0.0_f64; 16]);
        solver
            .try_step(
                &ZeroWienerOde,
                0.0,
                0.1,
                &mut ode_state,
                &mut ScalarWorkspace::new(&mut ode_buf),
                &mut rng,
            )
            .unwrap();
        (ode_state[0] - (-0.1_f64).exp()).abs() < 1.0e-3
    });
    assert!(ok && state_f32[0].is_finite() && state_f32[1].is_finite());
}
