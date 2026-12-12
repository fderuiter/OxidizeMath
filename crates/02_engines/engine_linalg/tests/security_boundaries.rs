//! Tier 5 linear algebra dimension, singularity, and zero-allocation security suite for `engine_linalg`.

use engine_linalg::lu::{lu_determinant, lu_factor_in_place, lu_solve_factored};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_lu_handles_empty_and_rejects_mismatch_singular_and_nan() {
    let mut empty = [];
    let mut piv_empty = [];
    assert!(lu_factor_in_place::<f64>(&mut empty, 0, &mut piv_empty, 1e-12).is_ok());

    let mut short = [1.0_f64, 2.0];
    let mut piv = [0_usize; 2];
    assert!(lu_factor_in_place(&mut short, 2, &mut piv, 1e-12).is_err());

    let mut singular = [1.0_f64, 2.0, 2.0, 4.0];
    assert!(lu_factor_in_place(&mut singular, 2, &mut piv, 1e-12).is_err());

    let mut nan_mat = [f64::NAN, 0.0, 0.0, 1.0];
    assert!(lu_factor_in_place(&mut nan_mat, 2, &mut piv, 1e-12).is_err());
}

#[test]
#[verified_engine::verified]
fn security_lu_solve_subnormal_rhs_zero_alloc() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());
    let mut a = [2.0_f64, 0.0, 0.0, 4.0];
    let b = [2.0 * sub, 4.0 * sub];
    let mut x = [0.0_f64; 2];
    let mut piv = [0_usize; 2];

    let (det, _) = VerifiedEngine::run_verified(|| {
        let parity = lu_factor_in_place(&mut a, 2, &mut piv, 1e-12).expect("well-conditioned 2x2");
        let d = lu_determinant(&a, 2, parity).expect("determinant");
        lu_solve_factored(&a, 2, &piv, &b, &mut x).expect("solve 2x2");
        d
    });

    assert!((det - 8.0).abs() < 1e-12);
    assert!(x.iter().all(|v| v.is_finite()));
    assert!((x[0] - sub).abs() <= f64::MIN_POSITIVE);
    assert!((x[1] - sub).abs() <= f64::MIN_POSITIVE);
}
