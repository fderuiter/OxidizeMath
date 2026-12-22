//! Tier 5 numerical boundary and zero-allocation security suite for `domain_economics`.

use domain_economics::economics::game_theory::mechanism_design::distribution::Uniform;
use domain_economics::economics::game_theory::mechanism_design::optimal_reserve_price;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_uniform_valuation_rejects_nan_inf_and_inverted_bounds_zero_alloc() {
    let (all_rejected, _) = VerifiedEngine::run_verified(|| {
        let r1 = Uniform::new(f64::NAN, 1.0).is_err();
        let r2 = Uniform::new(0.0, f64::NAN).is_err();
        let r3 = Uniform::new(0.0, f64::INFINITY).is_err();
        let r4 = Uniform::new(f64::NEG_INFINITY, 1.0).is_err();
        let r5 = Uniform::new(1.0, 1.0).is_err();
        let r6 = Uniform::new(2.0, 1.0).is_err();
        r1 && r2 && r3 && r4 && r5 && r6
    });

    assert!(all_rejected);
}

#[test]
#[verified_engine::verified]
fn security_myerson_reserve_price_subnormal_offset_zero_alloc() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());

    let (reserve, _) = VerifiedEngine::run_verified(|| {
        let dist = Uniform::new(sub, 1.0 + sub).expect("valid uniform bounds");
        optimal_reserve_price(&dist, sub, 1.0 + sub)
    });

    assert!(reserve.is_finite());
    assert!((reserve - 0.5).abs() < 1e-6);
}
