use super::*;
use diagnostics::{Diagnostic, DiagnosticBus, Severity};
use math_commons::error::MathError;
use math_commons::math_kernel::types::Dimension;
use std::error::Error as StdError;

fn sample_math_err() -> MathError {
    MathError::DimensionMismatch {
        expected: Dimension(2),
        actual: Dimension(3),
    }
}

#[test]
#[verified_engine::verified]
fn test_medical_physics_leaf_wrappers_preserve_source_chain() {
    let dose = DoseFluenceError::from(sample_math_err());
    assert!(dose.source().is_some());
}

#[test]
#[verified_engine::verified]
fn test_medical_physics_umbrella_variants_preserve_source_and_diagnostics() {
    let cases: Vec<MedicalPhysicsError> = vec![
        DoseFluenceError::Singularity.into(),
        GatingError::InterlockLatched.into(),
        sample_math_err().into(),
        engine_spectral::SpectralError::EmptyInput.into(),
    ];

    let bus = DiagnosticBus::new();
    for err in &cases {
        assert!(err.source().is_some());
        assert_eq!(err.severity(), Severity::Error);
        assert_eq!(
            err.metadata().get("umbrella_type").map(String::as_str),
            Some("MedicalPhysicsError")
        );
        bus.emit_diagnostic(err);
    }
}
