// [cite:economics]
use super::{
    EconometricsError, GameTheoryError, MacroeconomicsError, MatchLogIoError, SocialChoiceError,
    TimeSeriesError,
};
use engine_diffeq::{DiffeqError, KalmanError};
use engine_linalg::LinalgError;
use engine_opt::error::OptError;
use engine_pde::PdeError;
use math_commons::error::{ArenaError, MathCommonsError, MathError};
use math_diagnostics::Diagnostic;
use pure_math::error::PureMathError;
use thiserror::Error;

/// Extensible crate-level umbrella error for `domain_economics` solvers and upstream math engines.
#[non_exhaustive]
#[derive(Debug, Error, Diagnostic)]
#[diagnostic(
    umbrella,
    forward(
        PureMath => [pure_math::error::AnalysisError, pure_math::error::MonteCarloError],
        Math => [&'static str],
    )
)]
pub enum EconomicsError {
    /// Econometrics (`OLS`, `2SLS`, `GMM`, `DiD`, `ZIP`) error.
    #[error("{0}")]
    Econometrics(#[from] EconometricsError),
    /// Time series (`VAR`, `SVAR`, `FEVD`, `ARCH`, `GARCH`) error.
    #[error("{0}")]
    TimeSeries(#[from] TimeSeriesError),
    /// Macroeconomics (`DSGE`, `HANK`, `Aiyagari`) error.
    #[error("{0}")]
    Macroeconomics(#[from] MacroeconomicsError),
    /// Social choice (voting, matching, Shapley) error.
    #[error("{0}")]
    SocialChoice(#[from] SocialChoiceError),
    /// Game theory and mechanism design error.
    #[error("{0}")]
    GameTheory(#[from] GameTheoryError),
    /// Glicko-2 tournament CSV/JSON match-log import error.
    #[error("{0}")]
    MatchLogIo(#[from] MatchLogIoError),
    /// Foundational `#![no_std]` byte-arena workspace error.
    #[error("{0}")]
    Arena(#[from] ArenaError),
    /// Foundational mathematical kernel error.
    #[error("{0}")]
    Math(#[from] MathError),
    /// Foundational `math_commons` umbrella error.
    #[error("{0}")]
    MathCommons(#[from] MathCommonsError),
    /// Linear algebra engine error.
    #[error("{0}")]
    Linalg(#[from] LinalgError),
    /// Dynamic programming and optimization engine error.
    #[error("{0}")]
    Opt(#[from] OptError),
    /// Differential equation engine error.
    #[error("{0}")]
    Diffeq(#[from] DiffeqError),
    /// Kalman filter tracking error.
    #[error("{0}")]
    Kalman(#[from] KalmanError),
    /// PDE engine error.
    #[error("{0}")]
    Pde(#[from] PdeError),
    /// Upstream `pure_math` umbrella error.
    #[error("{0}")]
    PureMath(#[from] PureMathError),
}
