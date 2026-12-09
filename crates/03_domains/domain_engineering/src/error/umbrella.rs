use super::{BatteryError, HardwareError, RadarError};
use engine_diffeq::KalmanError;
use engine_linalg::LinalgError;
use engine_opt::error::{FitError, OptError};
use engine_spectral::SpectralError;
use math_commons::error::{
    ArenaError, EvalError, GlslError, LexError, MathCommonsError, MathError, ParseError,
    ShaderEmitError,
};
use math_diagnostics::Diagnostic;
use pure_math::error::{
    AnalysisError, LinearAlgebraError, OptimizationError, PureMathError, TransformError,
};
use thiserror::Error;

/// Extensible crate-level umbrella error for `domain_engineering` solvers and upstream math engines.
#[non_exhaustive]
#[derive(Debug, Error, Diagnostic)]
#[diagnostic(
    umbrella,
    forward(
        PureMath => [AnalysisError, LinearAlgebraError, OptimizationError, TransformError],
        MathCommons => [ArenaError, ShaderEmitError, EvalError, GlslError, LexError, ParseError],
        Math => [&'static str],
    )
)]
pub enum EngineeringDomainError {
    /// Battery state-of-health and aging calibration error.
    #[error("{0}")]
    Battery(#[from] BatteryError),
    /// CNC machining and UART hardware calculation error.
    #[error("{0}")]
    Hardware(#[from] HardwareError),
    /// Radar array, MUSIC estimation, and tracking error.
    #[error("{0}")]
    Radar(#[from] RadarError),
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
    /// Foundational `#![no_std]` Kalman filter tracking error.
    #[error("{0}")]
    Kalman(#[from] KalmanError),
    /// Foundational `#![no_std]` linear algebra engine error.
    #[error("{0}")]
    Linalg(#[from] LinalgError),
    /// Foundational `#![no_std]` spectral and wavelet transform engine error.
    #[error("{0}")]
    Spectral(#[from] SpectralError),
    /// Upstream `pure_math` umbrella error.
    #[error("{0}")]
    PureMath(#[from] PureMathError),
}
