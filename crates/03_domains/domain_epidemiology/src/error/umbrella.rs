use super::{EpidemiologyError, NetworkModelError};
use engine_linalg::LinalgError;
use math_commons::error::{
    ArenaError, EvalError, GlslError, LexError, ParseError, ShaderEmitError,
};
use math_diagnostics::Diagnostic;
use pure_math::error::{LinearAlgebraError, MonteCarloError, OptimizationError, TensorError};
use thiserror::Error;

/// Extensible crate-level umbrella error for `domain_epidemiology` models and upstream math errors.
#[non_exhaustive]
#[derive(Debug, Error, Diagnostic)]
#[diagnostic(
    umbrella,
    forward(
        PureMath => [
            pure_math::error::StochasticError,
            pure_math::error::AnalysisError,
            pure_math::error::EvolutionError,
            LinearAlgebraError,
            OptimizationError,
            MonteCarloError,
            TensorError,
        ],
        MathCommons => [
            ArenaError,
            EvalError,
            GlslError,
            LexError,
            ParseError,
            ShaderEmitError,
        ],
        Math => [&'static str],
    )
)]
pub enum EpidemiologyDomainError {
    /// Deterministic compartmental or matrix dynamics epidemiology error.
    #[error("{0}")]
    Epidemiology(#[from] EpidemiologyError),
    /// Network epidemic model error.
    #[error("{0}")]
    NetworkModel(#[from] NetworkModelError),
    /// Foundational mathematical kernel error.
    #[error("{0}")]
    Math(#[from] math_commons::error::MathError),
    /// Foundational `math_commons` umbrella error.
    #[error("{0}")]
    MathCommons(#[from] math_commons::error::MathCommonsError),
    /// Foundational `#![no_std]` linear algebra engine error.
    #[error("{0}")]
    Linalg(#[from] LinalgError),
    /// Upstream `pure_math` umbrella error (including stochastic Gillespie solvers).
    #[error("{0}")]
    PureMath(#[from] pure_math::error::PureMathError),
}
