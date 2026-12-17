use super::{DoseFluenceError, GatingError, MriError};
use engine_linalg::LinalgError;
use engine_opt::error::{FitError, OptError};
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

/// Extensible crate-level umbrella error for `domain_medical_physics` models and upstream math errors.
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
pub enum MedicalPhysicsError {
    /// Radiation dose-fluence modeling error.
    #[error("{0}")]
    DoseFluence(#[from] DoseFluenceError),
    /// Respiratory beam gating state-machine error.
    #[error("{0}")]
    Gating(#[from] GatingError),
    /// Magnetic resonance imaging (MRI) spin dynamics and polarization error.
    #[error("{0}")]
    Mri(#[from] MriError),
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
    /// Foundational `#![no_std]` linear algebra engine error.
    #[error("{0}")]
    Linalg(#[from] LinalgError),
    /// Foundational `#![no_std]` spectral FFT, CZT, STFT, and wavelet engine error.
    #[error("{0}")]
    Spectral(#[from] SpectralError),
    /// Upstream `pure_math` umbrella error.
    #[error("{0}")]
    PureMath(#[from] PureMathError),
}
