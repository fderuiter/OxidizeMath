//! Tier 5 numerical security suite for `domain_quantum`: `NaN`/`±Inf` sanitization,
//! invalid quantum number rejection, and IEEE-754 subnormal stability under `VerifiedEngine::run_verified`.

use domain_quantum::error::QuantumError;
use domain_quantum::quantum::quantum::OrbitalQuantumNumbers;
use domain_quantum::quantum::quantum::spin::set_spin_bloch_angles_in_place;
use domain_quantum::quantum::quantum::types::QuantumState;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_nan_and_infinity_sanitized_in_spin_bloch_angles() {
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
fn security_invalid_quantum_numbers_rejected() {
    assert_eq!(
        OrbitalQuantumNumbers::new(0, 0, 0),
        Err(QuantumError::InvalidPrincipalQuantumNumber {
            n: 0,
            min: 1,
            max: 6,
        })
    );
    assert_eq!(
        OrbitalQuantumNumbers::new(2, 2, 0),
        Err(QuantumError::InvalidOrbitalQuantumNumber { l: 2, n: 2 })
    );
}

#[test]
#[verified_engine::verified]
fn security_subnormal_stability_and_zero_heap_allocations() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());

    let mut spin = QuantumState::spin_zero();
    let (spin_norm_sq, metrics) = VerifiedEngine::run_verified(|| {
        set_spin_bloch_angles_in_place(&mut spin, sub, -sub);
        spin.vector.norm_squared()
    });

    assert!((spin_norm_sq - 1.0).abs() < 1e-12);
    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(metrics.allocated_bytes, 0);
}
