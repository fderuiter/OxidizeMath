// [cite:economics]
use super::{
    EconometricsError, GameTheoryError, MacroeconomicsError, SocialChoiceError, TimeSeriesError,
};
use engine_diffeq::{DiffeqError, KalmanError};
use engine_linalg::LinalgError;
use engine_opt::error::OptError;
use engine_pde::PdeError;
use math_commons::error::{ArenaError, MathCommonsError, MathError};
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use pure_math::error::PureMathError;
use thiserror::Error;

/// Extensible crate-level umbrella error for `domain_economics` solvers and upstream math engines.
#[non_exhaustive]
#[derive(Debug, Error)]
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

impl From<&'static str> for EconomicsError {
    #[verified_engine::verified]
    fn from(reason: &'static str) -> Self {
        Self::Math(MathError::from(reason))
    }
}

impl From<pure_math::error::AnalysisError> for EconomicsError {
    #[verified_engine::verified]
    fn from(err: pure_math::error::AnalysisError) -> Self {
        Self::PureMath(PureMathError::from(err))
    }
}

impl From<pure_math::error::MonteCarloError> for EconomicsError {
    #[verified_engine::verified]
    fn from(err: pure_math::error::MonteCarloError) -> Self {
        Self::PureMath(PureMathError::from(err))
    }
}

impl EconomicsError {
    #[verified_engine::verified]
    fn as_diagnostic(&self) -> &dyn Diagnostic {
        match self {
            Self::Econometrics(e) => e,
            Self::TimeSeries(e) => e,
            Self::Macroeconomics(e) => e,
            Self::SocialChoice(e) => e,
            Self::GameTheory(e) => e,
            Self::Arena(e) => e,
            Self::Math(e) => e,
            Self::MathCommons(e) => e,
            Self::Linalg(e) => e,
            Self::Opt(e) => e,
            Self::Diffeq(e) => e,
            Self::Kalman(e) => e,
            Self::Pde(e) => e,
            Self::PureMath(e) => e,
        }
    }
}

impl Diagnostic for EconomicsError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        self.as_diagnostic().severity()
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        self.as_diagnostic().visit_fields(visitor);
        visitor.record_str("umbrella_type", "EconomicsError");
    }
}
