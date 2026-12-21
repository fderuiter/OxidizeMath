use super::{
    ChaosError, FluidError, SandpileError, StatMechError, VolumetricMeshError, VolumetricWgslError,
};
use engine_diffeq::KalmanError;
use engine_linalg::LinalgError;
use engine_opt::error::{FitError, OptError};
use math_commons::error::{
    ArenaError, EvalError, GlslError, LexError, MathCommonsError, MathError, ParseError,
    ShaderEmitError,
};
use math_diagnostics::Diagnostic;
use pure_math::error::{
    AnalysisError, EvolutionError, GameTheoryError, LinearAlgebraError, OptimizationError,
    PureMathError, TensorError, TransformError,
};
use thiserror::Error;

/// Extensible crate-level umbrella error for `domain_physics` models and upstream math errors.
#[non_exhaustive]
#[derive(Debug, Error, Diagnostic)]
#[diagnostic(
    umbrella,
    forward(
        PureMath => [
            GameTheoryError,
            EvolutionError,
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
pub enum PhysicsError {
    /// Nonlinear dynamics and chaos simulation error.
    #[error("{0}")]
    Chaos(#[from] ChaosError),
    /// Fluid dynamics modeling error.
    #[error("{0}")]
    Fluid(#[from] FluidError),
    /// Abelian sandpile lattice and Kirchhoff Bareiss error.
    #[error("{0}")]
    Sandpile(#[from] SandpileError),
    /// Statistical mechanics error.
    #[error("{0}")]
    StatMech(#[from] StatMechError),
    /// Volumetric solid mesh post-processing error.
    #[error("{0}")]
    VolumetricMesh(#[from] VolumetricMeshError),
    /// Volumetric WGSL compute/fragment shader emission error.
    #[error("{0}")]
    VolumetricWgsl(#[from] VolumetricWgslError),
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
    /// Foundational `#![no_std]` differential-equation solver error.
    #[error("{0}")]
    Diffeq(#[from] engine_diffeq::DiffeqError),
    /// Foundational `#![no_std]` Kalman filter tracking error.
    #[error("{0}")]
    Kalman(#[from] KalmanError),
    /// Foundational `#![no_std]` partial-differential-equation solver error.
    #[error("{0}")]
    Pde(#[from] engine_pde::PdeError),
    /// Upstream `pure_math` umbrella error.
    #[error("{0}")]
    PureMath(#[from] PureMathError),
}
