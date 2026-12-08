use super::{GameTheoryError, KalmanError};
use engine_linalg::LinalgError;
use engine_opt::error::{FitError, OptError};
use math_commons::error::{
    ArenaError, EvalError, GlslError, LexError, MathCommonsError, MathError, ParseError,
    ShaderEmitError,
};
use math_diagnostics::define_umbrella_error;
use pure_math::error::{
    AnalysisError, EvolutionError, LinearAlgebraError, MonteCarloError, OptimizationError,
    PureMathError, RiskError, StochasticError, TensorError, WardropError,
};

define_umbrella_error! {
    /// Extensible crate-level umbrella error for `domain_applied` modules and upstream math errors.
    #[derive(Debug)]
    pub enum AppliedError {
        /// Foundational mathematical kernel error.
        Math(MathError),
        /// Foundational `math_commons` umbrella error.
        MathCommons(MathCommonsError),
        /// Foundational `#![no_std]` curve-fitting solver error.
        Fit(FitError),
        /// Foundational `#![no_std]` optimization, control, DP, MFG, and Nash engine error.
        Opt(OptError),
        /// Foundational `#![no_std]` differential-equation solver error.
        Diffeq(engine_diffeq::DiffeqError),
        /// Foundational `#![no_std]` Kalman filter state-estimation error.
        Kalman(KalmanError),
        /// Foundational `#![no_std]` linear algebra engine error.
        Linalg(LinalgError),
        /// Foundational `#![no_std]` partial-differential-equation solver error.
        Pde(engine_pde::PdeError),
        /// Foundational `#![no_std]` spectral and wavelet transform engine error.
        Spectral(engine_pde::SpectralError),
        /// Upstream `pure_math` umbrella error.
        PureMath(PureMathError),
    }
    method_attrs: [#[verified_engine::verified]],
    transitive: {
        GameTheoryError => PureMath(PureMathError),
        AnalysisError => PureMath(PureMathError),
        EvolutionError => PureMath(PureMathError),
        OptimizationError => PureMath(PureMathError),
        LinearAlgebraError => PureMath(PureMathError),
        StochasticError => PureMath(PureMathError),
        RiskError => PureMath(PureMathError),
        MonteCarloError => PureMath(PureMathError),
        TensorError => PureMath(PureMathError),
        WardropError => PureMath(PureMathError),
        ArenaError => MathCommons(MathCommonsError),
        ShaderEmitError => MathCommons(MathCommonsError),
        EvalError => MathCommons(MathCommonsError),
        GlslError => MathCommons(MathCommonsError),
        LexError => MathCommons(MathCommonsError),
        ParseError => MathCommons(MathCommonsError),
        &'static str => Math(MathError),
    }
}
