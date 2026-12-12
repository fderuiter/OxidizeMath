//! Tier 5 optimization workspace bounds, NaN rejection, and zero-allocation security suite for `engine_opt`.

use engine_opt::fit::{FitModel, fit_model};
use engine_opt::{dp_finite_workspace_len, ilqr_workspace_len};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_fit_model_rejects_empty_nan_and_inf_samples() {
    let empty: [(f64, f64); 0] = [];
    assert!(fit_model(&empty[..], FitModel::Linear, false).is_err());

    let nan_pts = [(f64::NAN, 1.0), (1.0, 2.0)];
    assert!(fit_model(&nan_pts[..], FitModel::Linear, false).is_err());

    let inf_pts = [(0.0, f64::INFINITY), (1.0, 2.0)];
    assert!(fit_model(&inf_pts[..], FitModel::Linear, false).is_err());
}

#[test]
#[verified_engine::verified]
fn security_fit_and_workspace_len_zero_alloc_subnormal() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());
    let pts = [(0.0, 1.0 + sub), (1.0, 3.0 + sub), (2.0, 5.0 + sub)];

    let ((dp_len, ilqr_len, eval_at_one), _) = VerifiedEngine::run_verified(|| {
        let fitted = fit_model(&pts[..], FitModel::Linear, false).expect("linear fit");
        (
            dp_finite_workspace_len(4, 2),
            ilqr_workspace_len(2, 1, 4),
            fitted.eval(1.0),
        )
    });

    assert!(dp_len > 0);
    assert!(ilqr_len > 0);
    assert!(eval_at_one.is_finite() && (eval_at_one - 3.0).abs() < 1e-9);
}
