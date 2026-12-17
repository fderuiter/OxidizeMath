//! Integration tests for checked constructors and typed error enums across `domain_quantum`.

use domain_quantum::error::{QuantumError, SolidStateError, StandardModelError};
use domain_quantum::quantum::quantum::OrbitalQuantumNumbers;
use domain_quantum::quantum::solid_state::bcs::coherence_factors_strong;
use domain_quantum::quantum::solid_state::second_quantization::{Boson, Fermion, FockState};
use domain_quantum::quantum::solid_state::types::ElectronVolts;
use domain_quantum::quantum::standard_model::higgs::HiggsPotential;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn solid_state_and_higgs_return_typed_domain_errors() {
    assert!(matches!(
        coherence_factors_strong(ElectronVolts::new(f64::NAN), ElectronVolts::new(0.2)),
        Err(SolidStateError::Math(_))
    ));

    let mut fock = FockState::new(2);
    assert_eq!(
        fock.set_occupation::<Fermion>(5, 1),
        Err(SolidStateError::FockIndexOutOfBounds { index: 5, len: 2 })
    );
    assert_eq!(
        fock.set_occupation::<Fermion>(0, 2),
        Err(SolidStateError::PauliExclusionViolation { requested: 2 })
    );
    fock.set_occupation::<Boson>(1, u8::MAX).unwrap();
    assert_eq!(
        fock.create_particle::<Boson>(1),
        Err(SolidStateError::BosonOccupationOverflow { max: u8::MAX })
    );

    let unbroken = HiggsPotential {
        mu2: 1.0,
        lambda: 0.5,
    };
    assert_eq!(
        unbroken.vev(),
        Err(StandardModelError::UnbrokenSymmetry { mu2: 1.0 })
    );
    let unstable = HiggsPotential {
        mu2: -1.0,
        lambda: 0.0,
    };
    assert_eq!(
        unstable.vev(),
        Err(StandardModelError::UnstableHiggsPotential { lambda: 0.0 })
    );
}

#[test]
fn orbital_quantum_numbers_new_returns_typed_quantum_errors_without_allocating() {
    let (ok, _) = VerifiedEngine::run_verified(|| {
        assert_eq!(
            OrbitalQuantumNumbers::new(0, 0, 0),
            Err(QuantumError::InvalidPrincipalQuantumNumber {
                n: 0,
                min: 1,
                max: 6,
            })
        );
        assert_eq!(
            OrbitalQuantumNumbers::new(7, 0, 0),
            Err(QuantumError::InvalidPrincipalQuantumNumber {
                n: 7,
                min: 1,
                max: 6,
            })
        );
        assert_eq!(
            OrbitalQuantumNumbers::new(2, 2, 0),
            Err(QuantumError::InvalidOrbitalQuantumNumber { l: 2, n: 2 })
        );
        assert_eq!(
            OrbitalQuantumNumbers::new(3, 1, -2),
            Err(QuantumError::InvalidMagneticQuantumNumber { m: -2, l: 1 })
        );
        OrbitalQuantumNumbers::new(3, 2, -1).is_ok()
    });
    assert!(ok);
}
