//! Tier 5 numerical boundary and zero-allocation security suite for `domain_or`.

use domain_or::or::inventory::solve_eoq;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_eoq_rejects_nan_inf_and_nonpositive_params_zero_alloc() {
    let (all_rejected, _) = VerifiedEngine::run_verified(|| {
        let r1 = solve_eoq(f64::NAN, 50.0, 2.0).is_err();
        let r2 = solve_eoq(1000.0, f64::INFINITY, 2.0).is_err();
        let r3 = solve_eoq(1000.0, 50.0, f64::NAN).is_err();
        let r4 = solve_eoq(0.0, 50.0, 2.0).is_err();
        let r5 = solve_eoq(1000.0, -10.0, 2.0).is_err();
        let r6 = solve_eoq(1000.0, 50.0, 0.0).is_err();
        r1 && r2 && r3 && r4 && r5 && r6
    });

    assert!(all_rejected);
}

#[test]
#[verified_engine::verified]
fn security_eoq_subnormal_adjacent_inputs_zero_alloc() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());

    let ((qty, cost), _) = VerifiedEngine::run_verified(|| {
        let res = solve_eoq(1.0 + sub, 1.0 + sub, 2.0 + sub).expect("valid EOQ");
        (res.order_quantity, res.total_cost)
    });

    assert!(qty.is_finite() && qty > 0.0);
    assert!(cost.is_finite() && cost > 0.0);
}
