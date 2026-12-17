//! Integration tests for checked constructors and typed error enums across `domain_medical_physics`.

use domain_medical_physics::error::{DoseFluenceError, MriError};
use domain_medical_physics::medical_physics::medical::calibration::hu_to_density;
use domain_medical_physics::medical_physics::medical::optical_motion::calibration::LinearCalibrator;
use domain_medical_physics::medical_physics::mri::proton::boltzmann_ratio;
use verified_engine::allocator::VerifiedAllocator;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn medical_and_mri_return_typed_domain_errors() {
    assert!(matches!(
        hu_to_density(-1500.0),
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
        LinearCalibrator::fit(&[2.0, 2.0, 2.0], &[1.0, 2.0, 3.0]).unwrap_err(),
        DoseFluenceError::ZeroCalibrationVariance
    );
    assert_eq!(
        boltzmann_ratio(0.0, 3.0),
        Err(MriError::InvalidTemperature(0.0))
    );
}
