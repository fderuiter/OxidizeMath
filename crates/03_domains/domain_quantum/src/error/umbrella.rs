use super::{HighEnergyError, NuclearError, QuantumError, SolidStateError, StandardModelError};
use engine_linalg::LinalgError;
use engine_spectral::SpectralError;
use math_commons::error::{
    ArenaError, EvalError, GlslError, LexError, MathCommonsError, MathError, ParseError,
    ShaderEmitError,
};
use math_diagnostics::Diagnostic;
use pure_math::error::{
    AnalysisError, LinearAlgebraError, OptimizationError, PureMathError, TensorError,
    TransformError,
};
use thiserror::Error;

/// Extensible crate-level umbrella error for `domain_quantum` models and upstream math errors.
#[non_exhaustive]
#[derive(Debug, Error, Diagnostic)]
#[diagnostic(
    umbrella,
    forward(
        PureMath => [
            AnalysisError,
            LinearAlgebraError,
            TransformError,
            TensorError,
            OptimizationError,
        ],
        MathCommons => [
            ArenaError,
            ShaderEmitError,
            EvalError,
            GlslError,
            LexError,
            ParseError,
        ],
        Math => [&'static str],
    )
)]
pub enum QuantumDomainError {
    /// High-energy astrophysics and relativistic error.
    #[error("{0}")]
    HighEnergy(#[from] HighEnergyError),
    /// Nuclear structure and reaction error.
    #[error("{0}")]
    Nuclear(#[from] NuclearError),
    /// Hydrogenic orbital and quantum mechanics error.
    #[error("{0}")]
    Quantum(#[from] QuantumError),
    /// Solid-state physics solver error.
    #[error("{0}")]
    SolidState(#[from] SolidStateError),
    /// Particle physics Standard Model error.
    #[error("{0}")]
    StandardModel(#[from] StandardModelError),
    /// Foundational mathematical kernel error.
    #[error("{0}")]
    Math(#[from] MathError),
    /// Foundational `math_commons` umbrella error.
    #[error("{0}")]
    MathCommons(#[from] MathCommonsError),
    /// Foundational `#![no_std]` linear algebra engine error.
    #[error("{0}")]
    Linalg(#[from] LinalgError),
    /// Foundational `#![no_std]` spectral FFT, CZT, STFT, and wavelet engine error.
    #[error("{0}")]
    Spectral(#[from] SpectralError),
    /// Foundational `#![no_std]` symbolic DAG, polynomial, and reverse-AD tape error.
    #[error("{0}")]
    Symbolic(#[from] engine_symbolic::SymbolicError),
    /// Upstream `pure_math` umbrella error.
    #[error("{0}")]
    PureMath(#[from] PureMathError),
}
