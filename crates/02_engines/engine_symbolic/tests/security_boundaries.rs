//! Tier 5 numerical boundary and zero-allocation security suite for `engine_symbolic`.

use engine_symbolic::{
    TapeCapacity, poly_degree, poly_derivative_into, poly_div_rem_into, poly_eval_horner,
    tape_workspace_bytes,
};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_poly_ops_reject_zero_divisor_and_undersized_outputs_zero_alloc() {
    let p = [1.0_f64, 2.0, 3.0];
    let zero_poly = [0.0_f64; 2];
    let mut small_deriv = [0.0_f64; 1];
    let mut q = [0.0_f64; 3];
    let mut r = [0.0_f64; 3];

    let ((all_rejected, empty_eval), _) = VerifiedEngine::run_verified(|| {
        let r1 = poly_div_rem_into(&p, &zero_poly, &mut q, &mut r, 1e-12).is_err();
        let r2 = poly_derivative_into(&p, &mut small_deriv, 1e-12).is_err();
        let r3 = poly_degree(&zero_poly, 1e-12).is_none();
        let empty_eval = poly_eval_horner(&[], 2.0);
        (r1 && r2 && r3, empty_eval)
    });

    assert!(all_rejected);
    assert_eq!(empty_eval, 0.0);
}

#[test]
#[verified_engine::verified]
fn security_poly_horner_subnormal_and_tape_capacity_zero_alloc() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());
    let coeffs = [sub, 2.0 * sub, sub];
    let cap = TapeCapacity {
        vars: 32,
        ops: 16,
        meta_indices: 16,
        meta_scalars: 16,
    };

    let ((val, bytes), _) = VerifiedEngine::run_verified(|| {
        let val = poly_eval_horner(&coeffs, 1.0);
        let bytes = tape_workspace_bytes::<f64>(cap);
        (val, bytes)
    });

    assert!(val.is_finite() && val > 0.0);
    assert!(bytes > 0);
}
