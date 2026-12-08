// [cite:finance]
//! Typed leaf errors and crate-level umbrella error for `domain_finance`.

use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use thiserror::Error;

/// Enumeration `CopulaError` classifying CopulaError variants.
#[derive(Debug, Clone, PartialEq, Error)]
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
    Math(#[from] math_commons::error::MathError),
}

#[verified_engine::verified]
fn visit_named_error<D: core::fmt::Display>(
    visitor: &mut dyn DiagnosticVisitor,
    error_type: &'static str,
    err: &D,
) {
    visitor.record_str("error_type", error_type);
    visitor.record_display("description", err);
}

impl Diagnostic for CopulaError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        if let Self::Math(math_err) = self {
            math_err.visit_fields(visitor);
        }
        visit_named_error(visitor, "CopulaError", self);
    }
}

impl Diagnostic for crate::finance::black_scholes::OptionPricingError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "OptionPricingError", self);
    }
}

impl Diagnostic for crate::finance::implied_vol::ImpliedVolError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "ImpliedVolError", self);
    }
}

impl Diagnostic for crate::finance::rough_vol::RoughVolError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "RoughVolError", self);
    }
}

impl Diagnostic for crate::finance::vol_surface::VolSurfaceError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "VolSurfaceError", self);
    }
}

impl Diagnostic for crate::finance::yield_curves::YieldCurveError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "YieldCurveError", self);
    }
}

impl Diagnostic for crate::finance::microstructure::MicrostructureError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "MicrostructureError", self);
    }
}

mod umbrella;

pub use crate::finance::{
    black_scholes::OptionPricingError, implied_vol::ImpliedVolError,
    microstructure::MicrostructureError, portfolio::PortfolioError, rough_vol::RoughVolError,
    vol_surface::VolSurfaceError, yield_curves::YieldCurveError,
};
pub use pure_math::error::KellyError;
pub use umbrella::FinanceError;
