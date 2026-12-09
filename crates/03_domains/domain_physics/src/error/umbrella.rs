use super::{
    ChaosError, DoseFluenceError, FluidError, GatingError, HighEnergyError, NuclearError,
    QuantumError, SandpileError, SolidStateError, StandardModelError, StatMechError,
};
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
    AnalysisError, EvolutionError, GameTheoryError, LinearAlgebraError, MonteCarloError,
    OptimizationError, PureMathError, TensorError, TransformError,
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
            MonteCarloError,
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
    /// Radiation dose-fluence modeling error.
    #[error("{0}")]
    DoseFluence(#[from] DoseFluenceError),
    /// Fluid dynamics modeling error.
    #[error("{0}")]
    Fluid(#[from] FluidError),
    /// Respiratory beam gating state-machine error.
    #[error("{0}")]
    Gating(#[from] GatingError),
    /// High-energy astrophysics and relativistic error.
    #[error("{0}")]
    HighEnergy(#[from] HighEnergyError),
    /// Nuclear structure and reaction error.
    #[error("{0}")]
    Nuclear(#[from] NuclearError),
    /// Hydrogenic orbital and quantum mechanics error.
    #[error("{0}")]
    Quantum(#[from] QuantumError),
    /// Abelian sandpile lattice and Kirchhoff Bareiss error.
    #[error("{0}")]
    Sandpile(#[from] SandpileError),
    /// Solid-state physics solver error.
    #[error("{0}")]
    SolidState(#[from] SolidStateError),
    /// Particle physics Standard Model error.
    #[error("{0}")]
    StandardModel(#[from] StandardModelError),
    /// Statistical mechanics error.
    #[error("{0}")]
    StatMech(#[from] StatMechError),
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
