//! Tier 5 numerical security suite for `domain_physics`: `checked_mul` overflow, zero/unit
//! dimensions, `NaN`/`±Inf` rejection, and IEEE-754 subnormal stability under `VerifiedEngine::run_verified`.

use domain_physics::physics::fluid_dynamics::lattice_boltzmann::LatticeBoltzmannD2Q9;
use domain_physics::physics::quantum::spin::set_spin_bloch_angles_in_place;
use domain_physics::physics::quantum::types::QuantumState;
use domain_physics::physics::stat_mech::cahn_hilliard::CahnHilliard2D;
use engine_pde::BoundaryCondition;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_checked_mul_overflow_rejected() {
    let ch_overflow = CahnHilliard2D::try_new(
        usize::MAX,
        8,
        1.0,
        1.0,
        1.0,
        0.5,
        0.0,
        BoundaryCondition::Periodic,
    );
    assert!(ch_overflow.is_err());
}

#[test]
#[verified_engine::verified]
fn security_zero_and_unit_dimensions_rejected() {
    for dim in [0_usize, 1_usize] {
        let ch_small =
            CahnHilliard2D::try_new(dim, 8, 1.0, 1.0, 1.0, 0.5, 0.0, BoundaryCondition::Periodic);
        assert!(ch_small.is_err());
    }
}

#[test]
#[verified_engine::verified]
fn security_nan_and_infinity_rejected_or_sanitized() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        assert!(
            CahnHilliard2D::try_new(8, 8, 1.0, 1.0, bad, 0.5, 0.0, BoundaryCondition::Periodic)
                .is_err()
        );
        assert!(
            CahnHilliard2D::try_new(8, 8, bad, 1.0, 1.0, 0.5, 0.0, BoundaryCondition::Periodic)
                .is_err()
        );
    }

    let mut spin = QuantumState::spin_zero();
    set_spin_bloch_angles_in_place(&mut spin, f64::NAN, f64::INFINITY);
    assert!(
        spin.vector
            .iter()
            .all(|c| c.re.is_finite() && c.im.is_finite())
    );
}

#[test]
#[verified_engine::verified]
fn security_subnormal_stability_and_zero_heap_allocations() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());

    let mut lbm = LatticeBoltzmannD2Q9::new(4, 4, 0.8);
    let mut spin = QuantumState::spin_zero();

    let (spin_norm_sq, metrics) = VerifiedEngine::run_verified(|| {
        set_spin_bloch_angles_in_place(&mut spin, sub, -sub);
        lbm.step();
        spin.vector.norm_squared()
    });

    assert!((spin_norm_sq - 1.0).abs() < 1e-12);
    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(metrics.allocated_bytes, 0);
}
