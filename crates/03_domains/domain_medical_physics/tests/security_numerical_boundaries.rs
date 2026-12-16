//! Tier 5 numerical security suite for `domain_medical_physics`: invalid calibration inputs,
//! `NaN`/`±Inf` rejection, and IEEE-754 subnormal stability under `VerifiedEngine::run_verified`.

use domain_medical_physics::error::{DoseFluenceError, MriError};
use domain_medical_physics::medical_physics::medical::calibration::hu_to_density;
use domain_medical_physics::medical_physics::medical::optical_motion::calibration::LinearCalibrator;
use domain_medical_physics::medical_physics::mri::bloch::BlochSimulator;
use domain_medical_physics::medical_physics::mri::proton::boltzmann_ratio;
use engine_linalg::nalgebra::Vector3;
use pure_math::pure_math::analysis::ode::TimeStepper;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_invalid_clinical_inputs_rejected() {
    assert!(matches!(
        hu_to_density(-1500.0),
        Err(DoseFluenceError::Math(_))
    ));
    assert!(matches!(
        hu_to_density(f64::NAN),
        Err(DoseFluenceError::Math(_))
    ));
    assert_eq!(
        LinearCalibrator::fit(&[1.0], &[2.0]).unwrap_err(),
        DoseFluenceError::InsufficientCalibrationPoints {
            minimum: 2,
            actual: 1,
        }
    );
    assert_eq!(
        boltzmann_ratio(0.0, 3.0),
        Err(MriError::InvalidTemperature(0.0))
    );
}

#[test]
#[verified_engine::verified]
fn security_subnormal_bloch_stepping_zero_heap_allocations() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());

    let mut bloch = BlochSimulator::new(Vector3::new(1.0, 0.0, 0.0), 1.0);
    bloch.set_b_field(Vector3::new(0.0, sub, 1.5));
    bloch.set_relaxation(0.8, 0.1);

    let (finite, metrics) = VerifiedEngine::run_verified(|| {
        bloch.step(1e-4);
        bloch.magnetization.iter().all(|v| v.is_finite())
    });

    assert!(finite);
    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(metrics.allocated_bytes, 0);
}
