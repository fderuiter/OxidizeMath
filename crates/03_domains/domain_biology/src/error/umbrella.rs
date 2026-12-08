use super::{BotanicalError, HodgkinHuxleyError, KineticsError, ReactionDiffusionError};
use math_commons::error::{
    ArenaError, EvalError, GlslError, LexError, MathCommonsError, ParseError, ShaderEmitError,
};
use math_diagnostics::define_umbrella_error;
use pure_math::error::{LinearAlgebraError, MonteCarloError, OptimizationError, TensorError};

define_umbrella_error! {
    /// Extensible crate-level umbrella error for `domain_biology` models and upstream math errors.
    #[derive(Debug)]
    pub enum BiologyError {
        /// Botanical morphogenesis (L-system or phyllotaxis) error.
        Botanical(BotanicalError),
        /// Hodgkin-Huxley cellular neuroscience error.
        HodgkinHuxley(HodgkinHuxleyError),
        /// Enzyme kinetics error.
        Kinetics(KineticsError),
        /// Generic reaction-diffusion system error.
        ReactionDiffusion(ReactionDiffusionError),
        /// Foundational mathematical kernel error.
        Math(math_commons::error::MathError),
        /// Foundational `math_commons` umbrella error.
        MathCommons(math_commons::error::MathCommonsError),
        /// Foundational `#![no_std]` partial-differential-equation solver error.
        Pde(engine_pde::PdeError),
        /// Foundational `#![no_std]` spectral and wavelet transform engine error.
        Spectral(engine_spectral::SpectralError),
        /// Upstream `pure_math` umbrella error.
        PureMath(pure_math::error::PureMathError),
    }
    method_attrs: [#[verified_engine::verified]],
    transitive: {
        pure_math::error::GameTheoryError => PureMath(pure_math::error::PureMathError),
        pure_math::error::EvolutionError => PureMath(pure_math::error::PureMathError),
        pure_math::error::AnalysisError => PureMath(pure_math::error::PureMathError),
        pure_math::error::StochasticError => PureMath(pure_math::error::PureMathError),
        LinearAlgebraError => PureMath(pure_math::error::PureMathError),
        pure_math::error::LinalgError => PureMath(pure_math::error::PureMathError),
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
