// [cite:economics]
//! Typed leaf errors and crate-level umbrella error for `domain_economics`.

use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use math_memory::ArenaError;
pub use pure_math::error::GameTheoryError;
use thiserror::Error;

/// Errors returned by econometrics estimators (`OLS`, `2SLS`, `GMM`, `DiD`, `ZIP`).
#[derive(Debug, Clone, PartialEq, Error)]
pub enum EconometricsError {
    /// Dimension mismatch between design matrix, instruments, and response vector.
    #[error("Econometrics dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected size.
        expected: usize,
        /// Actual size.
        actual: usize,
    },
    /// Insufficient degrees of freedom for estimation or inference.
    #[error("Insufficient observations: required at least {required}, got {actual}")]
    InsufficientObservations {
        /// Minimum required observations.
        required: usize,
        /// Actual observations supplied.
        actual: usize,
    },
    /// Singular or rank-deficient regressor/instrument matrix.
    #[error("Rank-deficient matrix in econometrics estimator: {reason}")]
    SingularMatrix {
        /// Diagnostic description.
        reason: &'static str,
    },
    /// Invalid numerical parameter (non-finite or out of domain).
    #[error("Invalid econometrics parameter `{name}`: {value}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// Linear algebra kernel error from `engine_linalg`.
    #[error("Econometrics linear algebra error: {0}")]
    Linalg(#[from] engine_linalg::LinalgError),
    /// Preallocated scratch arena is too small.
    #[error("Econometrics workspace error: {0}")]
    Arena(#[from] ArenaError),
    /// Zero-inflated Poisson count estimator error.
    #[error("ZIP count regression error: {0}")]
    Zip(#[from] pure_math::error::ZipError),
}

/// Errors returned by time-series estimators (`VAR(p)`, `SVAR`, `FEVD`, `ARCH`, `GARCH`).
#[derive(Debug, Clone, PartialEq, Error)]
pub enum TimeSeriesError {
    /// Series length is insufficient for the requested lag order or horizon.
    #[error("Insufficient time-series observations: required {required}, got {actual}")]
    InsufficientObservations {
        /// Required length.
        required: usize,
        /// Actual length.
        actual: usize,
    },
    /// Dimension mismatch across multivariate series or innovation covariance.
    #[error("Time-series dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected size.
        expected: usize,
        /// Actual size.
        actual: usize,
    },
    /// Invalid lag order, horizon, or volatility parameter.
    #[error("Invalid time-series parameter `{name}`: {value}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// Linear algebra error during VAR/Cholesky factorization.
    #[error("Time-series linear algebra error: {0}")]
    Linalg(#[from] engine_linalg::LinalgError),
}

/// Errors returned by macroeconomic DSGE, Aiyagari/HANK, and Kalman filtering solvers.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum MacroeconomicsError {
    /// Dimension mismatch across system matrices or state counts.
    #[error("Macroeconomics dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected size.
        expected: usize,
        /// Actual size.
        actual: usize,
    },
    /// Invalid structural parameter (e.g., discount factor outside `(0, 1)`).
    #[error("Invalid macroeconomic parameter `{name}`: {value}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// QZ or linear algebra solver error.
    #[error("Macroeconomics linear algebra error: {0}")]
    Linalg(#[from] engine_linalg::LinalgError),
    /// Dynamic programming solver error from `engine_opt`.
    #[error("Macroeconomics DP solver error: {0}")]
    Opt(#[from] engine_opt::error::OptError),
    /// Kalman filter error from `engine_diffeq`.
    #[error("Macroeconomics Kalman filter error: {0}")]
    Kalman(#[from] engine_diffeq::KalmanError),
    /// Equilibrium or fixed-point iteration failed to converge.
    #[error("Macroeconomic solver failed to converge: {reason}")]
    NonConvergence {
        /// Diagnostic description.
        reason: &'static str,
    },
}

/// Errors returned by social choice, voting, stable matching, and cooperative game solvers.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum SocialChoiceError {
    /// Empty voter profile, candidate set, or player set.
    #[error("Empty input profile: {reason}")]
    EmptyProfile {
        /// Diagnostic description.
        reason: &'static str,
    },
    /// Malformed ballot, preference list, or coalition table size.
    #[error("Invalid social choice profile: {reason}")]
    InvalidProfile {
        /// Diagnostic description.
        reason: &'static str,
    },
    /// Coalition count exceeds exact bitmask capacity.
    #[error("Player count {players} exceeds maximum supported {max_players}")]
    TooManyPlayers {
        /// Requested player count.
        players: usize,
        /// Maximum supported players.
        max_players: usize,
    },
}

impl Diagnostic for EconometricsError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::Arena(e) => e.severity(),
            Self::Linalg(e) => e.severity(),
            Self::Zip(e) => e.severity(),
            _ => Severity::Error,
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visitor.record_str("error_type", "EconometricsError");
        visitor.record_display("description", self);
    }
}

impl Diagnostic for TimeSeriesError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::Linalg(e) => e.severity(),
            _ => Severity::Error,
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visitor.record_str("error_type", "TimeSeriesError");
        visitor.record_display("description", self);
    }
}

impl Diagnostic for MacroeconomicsError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::Linalg(e) => e.severity(),
            Self::Opt(e) => e.severity(),
            Self::Kalman(e) => e.severity(),
            _ => Severity::Error,
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visitor.record_str("error_type", "MacroeconomicsError");
        visitor.record_display("description", self);
    }
}

impl Diagnostic for SocialChoiceError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visitor.record_str("error_type", "SocialChoiceError");
        visitor.record_display("description", self);
    }
}

mod umbrella;
pub use umbrella::EconomicsError;
