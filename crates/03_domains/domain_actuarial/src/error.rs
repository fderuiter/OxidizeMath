// [cite:actuarial_mathematics]
//! Typed `#![no_std]` error diagnostics for `domain_actuarial`.

use math_diagnostics::Diagnostic;
use thiserror::Error;

/// Errors returned by actuarial mortality, risk, reserving, credibility, and EVT solvers.
#[derive(Debug, Clone, PartialEq, Error, Diagnostic)]
#[diagnostic(extra("domain" = "actuarial"))]
#[non_exhaustive]
pub enum ActuarialError {
    /// A numeric parameter is non-finite or outside its mathematical domain.
    #[error("Invalid actuarial parameter `{name}`: {value}")]
    InvalidParameter {
        /// Name of the rejected parameter.
        name: &'static str,
        /// Rejected numeric value.
        value: f64,
    },
    /// Input array, triangle, or matrix dimensions are incompatible or insufficient.
    #[error("Actuarial dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected size or lower bound.
        expected: usize,
        /// Provided size.
        actual: usize,
    },
    /// Caller-supplied scratch or output slice has insufficient capacity.
    #[error("Insufficient scratch buffer capacity: required {required}, got {actual}")]
    InsufficientScratch {
        /// Minimum required elements.
        required: usize,
        /// Actual provided elements.
        actual: usize,
    },
    /// Age or duration index lies outside the life table range.
    #[error("Age or duration {age} out of bounds for table [{min_age}..={max_age}]")]
    AgeOutOfBounds {
        /// Requested age.
        age: usize,
        /// Minimum table age.
        min_age: usize,
        /// Maximum table age.
        max_age: usize,
    },
    /// Iterative numerical estimator did not converge or encountered a singular state.
    #[error("Actuarial solver did not converge: {reason}")]
    NumericalInstability {
        /// Diagnostic description of the failure mode.
        reason: &'static str,
    },
    /// Imported CSV or JSON payload exceeds the configured byte cap.
    #[error("Actuarial import payload exceeds {max_bytes} byte limit ({actual_bytes} bytes)")]
    PayloadTooLarge {
        /// Maximum permitted payload size in bytes.
        max_bytes: usize,
        /// Actual payload size in bytes.
        actual_bytes: usize,
    },
    /// Imported CSV or JSON payload is empty, malformed, or contains invalid numeric cells.
    #[error("Invalid actuarial payload: {reason}")]
    InvalidPayload {
        /// Static diagnostic category of the failure.
        reason: &'static str,
    },
}
