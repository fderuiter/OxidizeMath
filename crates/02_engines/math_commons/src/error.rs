// [cite:math_commons]
#[cfg(feature = "std")]
pub use crate::ast::{EvalError, GlslError, LexError, ParseError, ShaderEmitError};
use crate::math_kernel::types::Dimension;
pub use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
pub use math_memory::ArenaError;
pub use math_scalars::ScalarError;
use thiserror::Error;

#[cfg(feature = "serde")]
mod math_serde;

#[inline]
fn f64_eq_canonical(a: f64, b: f64) -> bool {
    (a == 0.0 && b == 0.0) || a.to_bits() == b.to_bits()
}

/// Centralized `#![no_std]` `Copy` stack mathematical error type.
#[derive(Debug, Clone, Copy, Error)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum MathError {
    /// Dimension mismatch between tensors/matrices or expected sizes.
    #[error("Dimension mismatch: expected {}, actual {}", expected.0, actual.0)]
    DimensionMismatch {
        /// Expected structural dimension.
        expected: Dimension,
        /// Actual encountered dimension.
        actual: Dimension,
    },

    /// Floating-point value lies outside an inclusive range `[min, max]` or is non-finite.
    #[error("Value {value} is outside the allowed inclusive range [{min}, {max}]")]
    OutOfBounds {
        /// Rejected floating-point value.
        value: f64,
        /// Inclusive lower bound.
        min: f64,
        /// Inclusive upper bound.
        max: f64,
    },

    /// Floating-point value lies outside a strictly open range `(min, max)` or is non-finite.
    #[error("Value {value} is outside the strictly allowed open range ({min}, {max})")]
    StrictlyOutOfBounds {
        /// Rejected floating-point value.
        value: f64,
        /// Exclusive lower bound.
        min: f64,
        /// Exclusive upper bound.
        max: f64,
    },

    /// Permutation mapping contains an out-of-range or duplicate target index.
    #[error("Invalid permutation element {value} at index {index} for domain size {len}")]
    InvalidPermutation {
        /// Position in the input slice where the invalid element occurred.
        index: usize,
        /// Out-of-range or duplicate target element.
        value: usize,
        /// Expected permutation domain size `n`.
        len: usize,
    },

    /// Pre-allocated solver scratch workspace had fewer elements than required.
    #[error("Solver workspace too small: required {required} elements, available {available}")]
    WorkspaceTooSmall {
        /// Number of elements requested by the caller.
        required: usize,
        /// Remaining elements available in the workspace slice.
        available: usize,
    },

    /// Numerical computation failures (e.g., singular matrix, non-positive definite).
    #[error("Numerical error: {reason}")]
    NumericalError {
        /// Static human-readable description of the numerical failure.
        reason: &'static str,
    },

    /// Conversion failures (e.g., failed to convert between numeric types).
    #[error("Conversion error: {reason}")]
    ConversionError {
        /// Static human-readable description of the conversion failure.
        reason: &'static str,
    },

    /// Foundational byte-arena alignment, bounds, or capacity error.
    #[error("{0}")]
    Arena(#[from] ArenaError),
}

#[inline]
fn bounds_key(err: MathError) -> Option<(bool, f64, f64, f64)> {
    match err {
        MathError::OutOfBounds { value, min, max } => Some((false, value, min, max)),
        MathError::StrictlyOutOfBounds { value, min, max } => Some((true, value, min, max)),
        _ => None,
    }
}

impl PartialEq for MathError {
    fn eq(&self, other: &Self) -> bool {
        if let (Some((s1, v1, mn1, mx1)), Some((s2, v2, mn2, mx2))) =
            (bounds_key(*self), bounds_key(*other))
        {
            return s1 == s2
                && f64_eq_canonical(v1, v2)
                && f64_eq_canonical(mn1, mn2)
                && f64_eq_canonical(mx1, mx2);
        }
        match (*self, *other) {
            (
                Self::DimensionMismatch {
                    expected: e1,
                    actual: a1,
                },
                Self::DimensionMismatch {
                    expected: e2,
                    actual: a2,
                },
            ) => e1 == e2 && a1 == a2,
            (
                Self::InvalidPermutation {
                    index: i1,
                    value: v1,
                    len: l1,
                },
                Self::InvalidPermutation {
                    index: i2,
                    value: v2,
                    len: l2,
                },
            ) => (i1, v1, l1) == (i2, v2, l2),
            (
                Self::WorkspaceTooSmall {
                    required: r1,
                    available: a1,
                },
                Self::WorkspaceTooSmall {
                    required: r2,
                    available: a2,
                },
            ) => (r1, a1) == (r2, a2),
            (Self::NumericalError { reason: r1 }, Self::NumericalError { reason: r2 })
            | (Self::ConversionError { reason: r1 }, Self::ConversionError { reason: r2 }) => {
                r1 == r2
            }
            (Self::Arena(a1), Self::Arena(a2)) => a1 == a2,
            _ => false,
        }
    }
}

impl Eq for MathError {}

impl MathError {
    /// Stable diagnostic code identifying this [`MathError`] variant.
    #[inline]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::DimensionMismatch { .. } => "MATH-001",
            Self::OutOfBounds { .. } => "MATH-002",
            Self::StrictlyOutOfBounds { .. } => "MATH-003",
            Self::InvalidPermutation { .. } => "MATH-004",
            Self::WorkspaceTooSmall { .. } => "MATH-005",
            Self::NumericalError { .. } => "MATH-006",
            Self::ConversionError { .. } => "MATH-007",
            Self::Arena(_) => "MATH-008",
        }
    }
}

impl Diagnostic for MathError {
    fn severity(&self) -> Severity {
        match self {
            Self::Arena(err) => err.severity(),
            _ => Severity::Error,
        }
    }

    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        if let Self::Arena(err) = self {
            err.visit_fields(visitor);
        }
        visitor.record_str("error_type", "MathError");
        visitor.record_str("code", self.code());
        visitor.record_display("description", self);
        match self {
            Self::DimensionMismatch { expected, actual } => {
                visitor.record_usize("expected_dim", expected.0);
                visitor.record_usize("actual_dim", actual.0);
            }
            Self::OutOfBounds { value, min, max }
            | Self::StrictlyOutOfBounds { value, min, max } => {
                visitor.record_f64("value", *value);
                visitor.record_f64("min", *min);
                visitor.record_f64("max", *max);
            }
            Self::InvalidPermutation { index, value, len } => {
                visitor.record_usize("index", *index);
                visitor.record_usize("value", *value);
                visitor.record_usize("len", *len);
            }
            Self::WorkspaceTooSmall {
                required,
                available,
            } => {
                visitor.record_usize("required", *required);
                visitor.record_usize("available", *available);
            }
            Self::NumericalError { reason } | Self::ConversionError { reason } => {
                visitor.record_str("reason", reason);
            }
            Self::Arena(_) => {}
        }
    }
}

/// Convenience result alias returning [`MathError`] on failure.
pub type MathResult<T> = core::result::Result<T, MathError>;

impl From<&'static str> for MathError {
    fn from(reason: &'static str) -> Self {
        Self::ConversionError { reason }
    }
}

impl From<ScalarError> for MathError {
    fn from(err: ScalarError) -> Self {
        match err {
            ScalarError::InvalidStepSize { value } => Self::StrictlyOutOfBounds {
                value,
                min: 0.0,
                max: f64::MAX,
            },
            ScalarError::WorkspaceTooSmall {
                required,
                available,
            } => Self::WorkspaceTooSmall {
                required,
                available,
            },
            ScalarError::Arena(arena_err) => Self::Arena(arena_err),
        }
    }
}

mod umbrella;
pub use umbrella::MathCommonsError;

#[cfg(test)]
mod tests;
