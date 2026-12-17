use super::*;
use diagnostics::{Diagnostic, DiagnosticBus, Severity};
use engine_diffeq::KalmanError;
use math_commons::error::MathError;
use math_commons::math_kernel::types::Dimension;
use pure_math::error::GameTheoryError;
use std::error::Error as StdError;

fn sample_math_err() -> MathError {
    MathError::DimensionMismatch {
        expected: Dimension(2),
        actual: Dimension(3),
    }
}

#[test]
#[verified_engine::verified]
fn test_physics_leaf_wrappers_preserve_source_chain() {
    let chaos = ChaosError::from(sample_math_err());
    assert!(chaos.source().is_some());

    let fluid = FluidError::from(sample_math_err());
    assert!(fluid.source().is_some());

    let sm = StatMechError::from(sample_math_err());
    assert!(sm.source().is_some());
}

#[test]
#[verified_engine::verified]
fn test_physics_umbrella_variants_preserve_source_and_diagnostics() {
    let cases: Vec<PhysicsError> = vec![
        ChaosError::from(sample_math_err()).into(),
        FluidError::InvalidDensity { value: -1.0 }.into(),
        StatMechError::InvalidTemperature(-5.0).into(),
        sample_math_err().into(),
        GameTheoryError::NonSquarePayoffMatrix { rows: 2, cols: 3 }.into(),
        KalmanError::MatrixInversionError.into(),
    ];

    let bus = DiagnosticBus::new();
    for err in &cases {
        assert!(err.source().is_some());
        assert_eq!(err.severity(), Severity::Error);
        assert_eq!(
            err.metadata().get("umbrella_type").map(String::as_str),
            Some("PhysicsError")
        );
        bus.emit_diagnostic(err);
    }
}
