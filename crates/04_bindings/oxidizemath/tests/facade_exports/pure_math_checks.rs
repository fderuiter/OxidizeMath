//! Pure-math facade error and compatibility-shim assertions extracted from `facade_exports.rs`.

use oxidizemath::diagnostics::{Diagnostic, Severity};
use oxidizemath::error as e;
use oxidizemath::prelude::PureMathError as PreludePureMathError;
use oxidizemath::pure_math::error as inner_error;

pub fn assert_pure_math_twenty_one_errors() {
    let umbrella: PreludePureMathError = e::AmbsError::ModuloError.into();
    let _facade: e::Error = e::PureMathError::from(e::LinearAlgebraError::DimensionMismatch).into();
    let severities = [
        e::NumberTheoryError::ModuloError.severity(),
        e::KellyError::InvalidOdds { value: 0.5 }.severity(),
        e::MarkovError::InvalidProbability { value: -0.1 }.severity(),
        e::MonteCarloError::ZeroReplicates.severity(),
        e::OuError::InvalidTimeStep { value: 0.0 }.severity(),
        e::PoissonError::InvalidRate { rate: 0.0 }.severity(),
        e::QueueingError::InvalidServerCount { servers: 0 }.severity(),
        e::RiskError::EmptySeries.severity(),
        e::ZipError::InvalidCount { value: -1.0 }.severity(),
        e::TdaError::EmptyPointCloud.severity(),
        e::GraphTheoryError::UnknownEndpoint { node: 7 }.severity(),
        #[cfg(feature = "analytics")]
        e::MatchModelError::InvalidGoalRate { value: 0.0 }.severity(),
        e::AnalysisError::ConvergenceError(0.0).severity(),
        e::BraidError::InvalidStrandCount { strands: 0 }.severity(),
        e::EllipticCurveError::InvalidDegree.severity(),
        e::KnotError::EmptyCurve.severity(),
        e::EvolutionError::InvalidState.severity(),
        e::FractranError::InvalidFractionSyntax.severity(),
        e::HyperbolicError::NonHyperbolicSchlafli { p: 4, q: 4 }.severity(),
        e::Su11HyperbolicError::NonHyperbolicSchlafli { p: 4, q: 4 }.severity(),
        e::OptimizationError::ConversionError.severity(),
        e::StochasticError::InvalidReactionIndex(1).severity(),
        e::TensorError::IndexOutOfBounds.severity(),
        e::TransformError::InvalidDimension.severity(),
        inner_error::NumberTheoryError::ModuloError.severity(),
        umbrella.severity(),
    ];
    assert!(severities.iter().all(|s| *s == Severity::Error));
}
