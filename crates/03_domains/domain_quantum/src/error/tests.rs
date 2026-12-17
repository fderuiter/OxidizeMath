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
fn test_quantum_leaf_wrappers_preserve_source_chain() {
    let he = HighEnergyError::from(sample_math_err());
    assert!(he.source().is_some());

    let qm = QuantumError::from(sample_math_err());
    assert!(qm.source().is_some());

    let ss = SolidStateError::from(sample_math_err());
    assert!(ss.source().is_some());

    let sm = StandardModelError::from(sample_math_err());
    assert!(sm.source().is_some());
}

#[test]
#[verified_engine::verified]
fn test_quantum_umbrella_variants_preserve_source_and_diagnostics() {
    let cases: Vec<QuantumDomainError> = vec![
        HighEnergyError::InvalidMomentum.into(),
        NuclearError::InvalidHalfLife.into(),
        QuantumError::InvalidPrincipalQuantumNumber {
            n: 0,
            min: 1,
            max: 6,
        }
        .into(),
        SolidStateError::InvalidParameter("band".to_string()).into(),
        StandardModelError::LandauPole { scale: 100.0 }.into(),
        sample_math_err().into(),
        engine_spectral::SpectralError::EmptyInput.into(),
    ];

    let bus = DiagnosticBus::new();
    for err in &cases {
        assert!(err.source().is_some());
        assert_eq!(err.severity(), Severity::Error);
        assert_eq!(
            err.metadata().get("umbrella_type").map(String::as_str),
            Some("QuantumDomainError")
        );
        bus.emit_diagnostic(err);
    }
}
