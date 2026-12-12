//! Tier 5 numerical boundary and zero-allocation security suite for `engine_diffeq`.

use engine_diffeq::{BaoabLangevinSolver, BaoabParams};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_baoab_rejects_nan_inf_and_nonpositive_params_zero_alloc() {
    let base = BaoabParams {
        mass: 1.0_f64,
        friction: 0.5,
        temperature: 1.0,
        dt: 0.01,
    };

    let (all_rejected, _) = VerifiedEngine::run_verified(|| {
        let r1 = BaoabLangevinSolver::try_new(BaoabParams {
            mass: f64::NAN,
            ..base
        })
        .is_err();
        let r2 = BaoabLangevinSolver::try_new(BaoabParams {
            mass: f64::INFINITY,
            ..base
        })
        .is_err();
        let r3 = BaoabLangevinSolver::try_new(BaoabParams { dt: 0.0, ..base }).is_err();
        let r4 = BaoabLangevinSolver::try_new(BaoabParams {
            dt: f64::NAN,
            ..base
        })
        .is_err();
        let r5 = BaoabLangevinSolver::try_new(BaoabParams {
            friction: -0.1,
            ..base
        })
        .is_err();
        r1 && r2 && r3 && r4 && r5
    });

    assert!(all_rejected);
}

#[test]
#[verified_engine::verified]
fn security_baoab_subnormal_temperature_zero_alloc() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());
    let params = BaoabParams {
        mass: 1.0_f64,
        friction: 0.25,
        temperature: sub,
        dt: 0.01,
    };

    let (solver_ok, _) =
        VerifiedEngine::run_verified(|| BaoabLangevinSolver::try_new(params).is_ok());

    assert!(solver_ok);
}
