use super::{BotanicalError, HodgkinHuxleyError, KineticsError, ReactionDiffusionError};
use math_commons::error::{
    ArenaError, EvalError, GlslError, LexError, ParseError, ShaderEmitError,
};
use math_diagnostics::Diagnostic;
use pure_math::error::{LinearAlgebraError, MonteCarloError, OptimizationError, TensorError};
use thiserror::Error;

/// Extensible crate-level umbrella error for `domain_biology` models and upstream math errors.
#[non_exhaustive]
#[derive(Debug, Error, Diagnostic)]
#[diagnostic(
    umbrella,
    forward(
        PureMath => [
            pure_math::error::GameTheoryError,
            pure_math::error::EvolutionError,
            pure_math::error::AnalysisError,
            pure_math::error::StochasticError,
            LinearAlgebraError,
            pure_math::error::LinalgError,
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
pub enum BiologyError {
    /// Botanical morphogenesis (L-system or phyllotaxis) error.
    #[error("{0}")]
    Botanical(#[from] BotanicalError),
    /// Hodgkin-Huxley cellular neuroscience error.
    #[error("{0}")]
    HodgkinHuxley(#[from] HodgkinHuxleyError),
    /// Enzyme kinetics error.
    #[error("{0}")]
    Kinetics(#[from] KineticsError),
    /// Generic reaction-diffusion system error.
    #[error("{0}")]
    ReactionDiffusion(#[from] ReactionDiffusionError),
    /// Foundational mathematical kernel error.
    #[error("{0}")]
    Math(#[from] math_commons::error::MathError),
    /// Foundational `math_commons` umbrella error.
    #[error("{0}")]
    MathCommons(#[from] math_commons::error::MathCommonsError),
    /// Foundational `#![no_std]` partial-differential-equation solver error.
    #[error("{0}")]
    Pde(#[from] engine_pde::PdeError),
    /// Foundational `#![no_std]` spectral and wavelet transform engine error.
    #[error("{0}")]
    Spectral(#[from] engine_spectral::SpectralError),
    /// Upstream `pure_math` umbrella error.
    #[error("{0}")]
    PureMath(#[from] pure_math::error::PureMathError),
}
