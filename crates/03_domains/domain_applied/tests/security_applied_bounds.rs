//! Tier 5 numerical security boundary suite for `domain_applied`: verifies sorting edge cases,
//! UPO actuation clamping, and Kalman plant division-by-zero guards without panicking.

use domain_applied::applied::algorithms::kalman::{pk_rhs_and_jac, seir_rhs_and_jac};
use domain_applied::applied::algorithms::sorting::{
    bubble_sort, heap_sort, information_theoretic_bound, insertion_sort, merge_sort, quick_sort,
    radix_sort,
};
use domain_applied::applied::engineering::{
    LORENZ_UPO_STEPS, compute_ogy_rayleigh_thrust, precompute_viswanath_upo, upo_features_and_bin,
};
use verified_engine::allocator::VerifiedAllocator;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_sorting_handles_empty_singleton_and_extremes() {
    let empty: [i32; 0] = [];
    assert!(bubble_sort(&empty).sorted_data.is_empty());
    assert!(insertion_sort(&empty).sorted_data.is_empty());
    assert!(merge_sort(&empty).sorted_data.is_empty());
    assert!(quick_sort(&empty).sorted_data.is_empty());
    assert!(heap_sort(&empty).sorted_data.is_empty());
    assert!(radix_sort(&[]).sorted_data.is_empty());

    let extremes = [i32::MAX, i32::MIN, 0, i32::MIN, i32::MAX];
    let expected = [i32::MIN, i32::MIN, 0, i32::MAX, i32::MAX];
    assert_eq!(merge_sort(&extremes).sorted_data, expected);
    assert_eq!(quick_sort(&extremes).sorted_data, expected);
    assert_eq!(heap_sort(&extremes).sorted_data, expected);

    assert!(information_theoretic_bound(0).is_finite());
    assert!(information_theoretic_bound(1).is_finite());
}

#[test]
#[verified_engine::verified]
fn security_upo_control_clamps_actuation_and_bins() {
    for (raw_action, budget) in [
        (-1.0e9, 1.0),
        (1.0e9, 2.0),
        (0.5, -3.0),
        (0.5, 0.0),
        (f64::INFINITY, 1.0),
        (f64::NEG_INFINITY, 1.0),
    ] {
        let (delta_rho, u_max) = compute_ogy_rayleigh_thrust(raw_action, budget);
        assert!(delta_rho.is_finite() && u_max.is_finite());
        assert!(u_max >= 0.0 && delta_rho.abs() <= u_max + 1.0e-12);
    }

    let dt = 1.558_652_210_716_2 / (LORENZ_UPO_STEPS as f64);
    let (pts, vel) = precompute_viswanath_upo(dt);
    let (phi, bin) = upo_features_and_bin(&[1.0e6, -1.0e6, 1.0e6], &pts, &vel);
    assert!(phi.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    assert!(bin < 64);
}

#[test]
#[verified_engine::verified]
fn security_kalman_plants_guard_zero_and_negative_denominators() {
    for bad_pop in [0.0, -100.0] {
        let (rhs, jac) = seir_rhs_and_jac(&[500.0, 10.0, 5.0, 0.0], bad_pop, 0.4, 0.2, 0.1);
        assert!(rhs.iter().all(|v| v.is_finite()));
        assert!(jac.iter().flatten().all(|v| v.is_finite()));
    }

    for bad_vol in [0.0, -5.0, 1.0e-12] {
        let (rhs, jac) = pk_rhs_and_jac(&[100.0, 2.0, 0.25], 1.2, bad_vol);
        assert!(rhs.iter().all(|v| v.is_finite()));
        assert!(jac.iter().flatten().all(|v| v.is_finite()));
    }
}
