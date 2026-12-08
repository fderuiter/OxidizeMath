// [cite:economics]
use super::{
    EconometricsError, GameTheoryError, MacroeconomicsError, SocialChoiceError, TimeSeriesError,
};
use engine_diffeq::{DiffeqError, KalmanError};
use engine_linalg::LinalgError;
use engine_opt::error::OptError;
use engine_pde::PdeError;
use math_commons::error::{ArenaError, MathCommonsError, MathError};
use math_diagnostics::define_umbrella_error;
use pure_math::error::PureMathError;

define_umbrella_error! {
    /// Extensible crate-level umbrella error for `domain_economics` solvers and upstream math engines.
    #[derive(Debug)]
    pub enum EconomicsError {
        /// Econometrics (`OLS`, `2SLS`, `GMM`, `DiD`, `ZIP`) error.
        Econometrics(EconometricsError),
        /// Time series (`VAR`, `SVAR`, `FEVD`, `ARCH`, `GARCH`) error.
        TimeSeries(TimeSeriesError),
        /// Macroeconomics (`DSGE`, `HANK`, `Aiyagari`) error.
        Macroeconomics(MacroeconomicsError),
        /// Social choice (voting, matching, Shapley) error.
        SocialChoice(SocialChoiceError),
        /// Game theory and mechanism design error.
        GameTheory(GameTheoryError),
        /// Foundational `#![no_std]` byte-arena workspace error.
        Arena(ArenaError),
        /// Foundational mathematical kernel error.
        Math(MathError),
        /// Foundational `math_commons` umbrella error.
        MathCommons(MathCommonsError),
        /// Linear algebra engine error.
        Linalg(LinalgError),
        /// Dynamic programming and optimization engine error.
        Opt(OptError),
        /// Differential equation engine error.
        Diffeq(DiffeqError),
        /// Kalman filter tracking error.
        Kalman(KalmanError),
        /// PDE engine error.
        Pde(PdeError),
        /// Upstream `pure_math` umbrella error.
        PureMath(PureMathError),
    }
    method_attrs: [#[verified_engine::verified]],
    transitive: {
        &'static str => Math(MathError),
        pure_math::error::AnalysisError => PureMath(PureMathError),
        pure_math::error::MonteCarloError => PureMath(PureMathError),
    }
}
