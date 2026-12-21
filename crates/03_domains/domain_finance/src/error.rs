// [cite:finance]
//! Typed leaf errors and crate-level umbrella error for `domain_finance`.

use thiserror::Error;

/// Enumeration `CopulaError` classifying CopulaError variants.
#[derive(Debug, Clone, PartialEq, Error, math_diagnostics::Diagnostic)]
pub enum CopulaError {
    /// Invalid probability (must be in [0, 1]).
    #[error("Invalid copula probability {value} (must be in [0, 1])")]
    InvalidProbability {
        /// Value for `value` (value).
        value: f64,
    },
    /// Invalid correlation (must be in [-1, 1]).
    #[error("Invalid correlation coefficient {value} (must be in [-1, 1])")]
    InvalidCorrelation {
        /// Value for `value` (value).
        value: f64,
    },
    /// Matrix is not positive definite.
    #[error("Correlation matrix is not positive definite")]
    NotPositiveDefinite,
    /// Matrix is not symmetric.
    #[error("Correlation matrix is not symmetric")]
    NotSymmetric,
    /// Variant `Math` (Math).
    #[error("Mathematical error: {0}")]
    #[diagnostic(delegate)]
    Math(#[from] math_commons::error::MathError),
}

mod umbrella;

pub use crate::finance::{
    black_scholes::OptionPricingError, implied_vol::ImpliedVolError,
    microstructure::MicrostructureError, portfolio::PortfolioError, portfolio_io::PortfolioIoError,
    rough_vol::RoughVolError, vol_surface::VolSurfaceError, yield_curves::YieldCurveError,
};
pub use pure_math::error::KellyError;
pub use umbrella::FinanceError;
