// [cite:engine_prob]
//! Structured `#![no_std]` diagnostics for probability distributions, Bayesian solvers,
//! MCMC/variational inference, and optimal transport.

use core::fmt;
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};

/// Error returned by `#![no_std]` probability, Bayesian inference, MCMC, and optimal transport routines.
///
/// Reference: `docs/math_specs/engine_prob.md`.
///
/// # Stability
/// Deterministic error propagation without panicking or allocating on the heap.
///
/// # Domain of Validity
/// Covers invalid distribution parameters, out-of-range probabilities, invalid weight vectors,
/// dimension/scratch mismatches, non-finite inputs, and numerical convergence failures.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ProbError {
    /// A distribution or solver parameter is non-finite or outside its valid mathematical domain.
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Supplied value.
        value: f64,
    },
    /// A probability argument is non-finite or outside `[0, 1]` / `(0, 1)`.
    InvalidProbability {
        /// Supplied probability value.
        value: f64,
    },
    /// A categorical or optimal-transport weight vector is empty, negative, non-finite, or sums to zero.
    InvalidWeights {
        /// Static explanation of the violation.
        reason: &'static str,
    },
    /// Slice or vector dimensions do not match the required contract.
    DimensionMismatch {
        /// Expected dimension or length.
        expected: usize,
        /// Actual dimension or length supplied.
        actual: usize,
    },
    /// Caller-provided scratch buffer is smaller than the required capacity.
    InsufficientScratch {
        /// Required buffer length.
        required: usize,
        /// Available buffer length.
        available: usize,
    },
    /// Numerical instability or non-finite intermediate value encountered during evaluation.
    NumericalInstability {
        /// Static explanation of the numerical failure.
        reason: &'static str,
    },
    /// Iterative solver failed to converge within the configured iteration budget.
    ConvergenceFailure {
        /// Maximum iterations attempted.
        max_iters: usize,
    },
}

impl ProbError {
    /// Stable diagnostic code identifying the failure class.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::InvalidParameter { .. } => "E_PROB_INVALID_PARAM",
            Self::InvalidProbability { .. } => "E_PROB_INVALID_PROB",
            Self::InvalidWeights { .. } => "E_PROB_INVALID_WEIGHTS",
            Self::DimensionMismatch { .. } => "E_PROB_DIM_MISMATCH",
            Self::InsufficientScratch { .. } => "E_PROB_SCRATCH",
            Self::NumericalInstability { .. } => "E_PROB_NUMERICAL",
            Self::ConvergenceFailure { .. } => "E_PROB_CONVERGENCE",
        }
    }
}

impl fmt::Display for ProbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { name, value } => {
                write!(f, "invalid probability parameter `{name}`: {value}")
            }
            Self::InvalidProbability { value } => {
                write!(f, "probability {value} is outside valid domain")
            }
            Self::InvalidWeights { reason } => write!(f, "invalid weights: {reason}"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch (expected {expected}, got {actual})")
            }
            Self::InsufficientScratch {
                required,
                available,
            } => write!(
                f,
                "insufficient scratch buffer (required {required}, available {available})"
            ),
            Self::NumericalInstability { reason } => {
                write!(f, "numerical instability in engine_prob: {reason}")
            }
            Self::ConvergenceFailure { max_iters } => {
                write!(
                    f,
                    "iterative solver did not converge in {max_iters} iterations"
                )
            }
        }
    }
}

impl core::error::Error for ProbError {}

impl Diagnostic for ProbError {
    fn severity(&self) -> Severity {
        Severity::Error
    }

    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visitor.record_str("code", self.code());
        visitor.record_str("error_type", "ProbError");
        visitor.record_display("description", self);
        match self {
            Self::InvalidParameter { name, value } => {
                visitor.record_str("name", name);
                visitor.record_f64("value", *value);
            }
            Self::InvalidProbability { value } => {
                visitor.record_f64("value", *value);
            }
            Self::InvalidWeights { reason } | Self::NumericalInstability { reason } => {
                visitor.record_str("reason", reason);
            }
            Self::DimensionMismatch { expected, actual } => {
                visitor.record_usize("expected", *expected);
                visitor.record_usize("actual", *actual);
            }
            Self::InsufficientScratch {
                required,
                available,
            } => {
                visitor.record_usize("required", *required);
                visitor.record_usize("available", *available);
            }
            Self::ConvergenceFailure { max_iters } => {
                visitor.record_usize("max_iters", *max_iters);
            }
        }
    }
}
