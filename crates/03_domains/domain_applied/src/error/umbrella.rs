use super::{GameTheoryError, KalmanError};
use engine_linalg::LinalgError;
use engine_opt::error::{FitError, OptError};
use math_commons::error::{
    ArenaError, EvalError, GlslError, LexError, MathCommonsError, MathError, ParseError,
    ShaderEmitError,
};
use math_diagnostics::Diagnostic;
use pure_math::error::{
    AnalysisError, EvolutionError, LinearAlgebraError, MonteCarloError, OptimizationError,
    PureMathError, RiskError, StochasticError, TensorError, WardropError,
};
use thiserror::Error;

/// Extensible crate-level umbrella error for `domain_applied` modules and upstream math errors.
#[non_exhaustive]
#[derive(Debug, Error, Diagnostic)]
#[diagnostic(
    umbrella,
    forward(
        PureMath => [
            GameTheoryError,
            AnalysisError,
            EvolutionError,
            OptimizationError,
            LinearAlgebraError,
            StochasticError,
            RiskError,
            MonteCarloError,
            TensorError,
            WardropError,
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
pub enum AppliedError {
    /// Foundational mathematical kernel error.
    #[error("{0}")]
    Math(#[from] MathError),
    /// Foundational `math_commons` umbrella error.
    #[error("{0}")]
    MathCommons(#[from] MathCommonsError),
    /// Foundational `#![no_std]` curve-fitting solver error.
    #[error("{0}")]
    Fit(#[from] FitError),
    /// Foundational `#![no_std]` optimization, control, DP, MFG, and Nash engine error.
    #[error("{0}")]
    Opt(#[from] OptError),
    /// Foundational `#![no_std]` differential-equation solver error.
    #[error("{0}")]
    Diffeq(#[from] engine_diffeq::DiffeqError),
    /// Foundational `#![no_std]` Kalman filter state-estimation error.
    #[error("{0}")]
    Kalman(#[from] KalmanError),
    /// Foundational `#![no_std]` linear algebra engine error.
    #[error("{0}")]
    Linalg(#[from] LinalgError),
    /// Foundational `#![no_std]` partial-differential-equation solver error.
    #[error("{0}")]
    Pde(#[from] engine_pde::PdeError),
    /// Foundational `#![no_std]` spectral and wavelet transform engine error.
    #[error("{0}")]
    Spectral(#[from] engine_pde::SpectralError),
    /// Upstream `pure_math` umbrella error.
    #[error("{0}")]
    PureMath(#[from] PureMathError),
}
