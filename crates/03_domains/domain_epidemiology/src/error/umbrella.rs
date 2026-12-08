use super::{EpidemiologyError, NetworkModelError};
use engine_linalg::LinalgError;
use math_commons::error::{
    ArenaError, EvalError, GlslError, LexError, MathCommonsError, ParseError, ShaderEmitError,
};
use math_diagnostics::define_umbrella_error;
use pure_math::error::{LinearAlgebraError, MonteCarloError, OptimizationError, TensorError};

define_umbrella_error! {
    /// Extensible crate-level umbrella error for `domain_epidemiology` models and upstream math errors.
    #[derive(Debug)]
    pub enum EpidemiologyDomainError {
        /// Deterministic compartmental or matrix dynamics epidemiology error.
        Epidemiology(EpidemiologyError),
        /// Network epidemic model error.
        NetworkModel(NetworkModelError),
        /// Foundational mathematical kernel error.
        Math(math_commons::error::MathError),
        /// Foundational `math_commons` umbrella error.
        MathCommons(math_commons::error::MathCommonsError),
        /// Foundational `#![no_std]` linear algebra engine error.
        Linalg(LinalgError),
        /// Upstream `pure_math` umbrella error (including stochastic Gillespie solvers).
        PureMath(pure_math::error::PureMathError),
    }
    method_attrs: [#[verified_engine::verified]],
    transitive: {
        pure_math::error::StochasticError => PureMath(pure_math::error::PureMathError),
        pure_math::error::AnalysisError => PureMath(pure_math::error::PureMathError),
        pure_math::error::EvolutionError => PureMath(pure_math::error::PureMathError),
        LinearAlgebraError => PureMath(pure_math::error::PureMathError),
        OptimizationError => PureMath(pure_math::error::PureMathError),
        MonteCarloError => PureMath(pure_math::error::PureMathError),
        TensorError => PureMath(pure_math::error::PureMathError),
        ArenaError => MathCommons(MathCommonsError),
        EvalError => MathCommons(MathCommonsError),
        GlslError => MathCommons(MathCommonsError),
        LexError => MathCommons(MathCommonsError),
        ParseError => MathCommons(MathCommonsError),
        ShaderEmitError => MathCommons(MathCommonsError),
        &'static str => Math(math_commons::error::MathError),
    }
}
