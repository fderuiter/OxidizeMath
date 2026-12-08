use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use thiserror::Error;

/// Errors returned by Marching Cubes isosurface mesh extraction.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum IsosurfaceError {
    /// The grid dimensions are too small (must be at least 2x2x2).
    #[error("Invalid isosurface grid: {0}")]
    InvalidGrid(String),
    /// Wrapped centralized mathematical error.
    #[error("{0}")]
    Math(#[from] math_commons::error::MathError),
}

impl Diagnostic for IsosurfaceError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::Math(err) => err.severity(),
            _ => Severity::Error,
        }
    }
    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        if let Self::Math(math_err) = self {
            math_err.visit_fields(visitor);
        }
        visitor.record_str("error_type", "IsosurfaceError");
        visitor.record_display("description", self);
    }
}

mod submodule_diagnostics;
mod umbrella;

pub use crate::applied::{algorithms::kalman::KalmanError, isosurface::types::VoxelGridError};
pub use pure_math::error::GameTheoryError;
pub use umbrella::AppliedError;

#[cfg(test)]
mod tests;
