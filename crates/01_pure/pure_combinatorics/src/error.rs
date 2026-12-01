// [cite:pure_combinatorics]
//! Stack-allocated `#![no_std]` error types for `pure_combinatorics`.

use core::fmt;
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};

/// Result alias for `pure_combinatorics` operations.
pub type CombResult<T> = Result<T, CombinatoricsError>;

/// Typed failure modes across CSR graphs, spectral kernels, matroids, sequences, and block designs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CombinatoricsError {
    /// Input or output slice length did not match the expected problem size.
    DimensionMismatch {
        /// Expected slice length.
        expected: usize,
        /// Provided slice length.
        actual: usize,
    },
    /// Caller scratch slice had insufficient capacity.
    ScratchCapacityExceeded {
        /// Minimum required length.
        required: usize,
        /// Provided slice length.
        available: usize,
    },
    /// CSR offset or column index array violated structural invariants.
    InvalidCsrStructure,
    /// Vertex or hyperedge index exceeded graph bounds.
    IndexOutOfBounds {
        /// Out-of-range index.
        index: usize,
        /// Exclusive upper bound.
        len: usize,
    },
    /// Spectral or algebraic operation required at least 2 vertices or non-empty graph.
    InsufficientVertices {
        /// Provided vertex count.
        count: usize,
        /// Minimum required vertex count.
        min_required: usize,
    },
    /// Iterative Jacobi eigensolver failed to converge within `max_sweeps`.
    NonConvergence {
        /// Maximum sweeps attempted.
        max_sweeps: usize,
    },
    /// Exact integer sequence or power-series coefficient overflowed `u128` / `i128` or divided by zero.
    ArithmeticOverflow,
    /// Truncated OGF inversion required a non-zero constant term $a_0 \ne 0$.
    ZeroConstantTerm,
    /// Ramsey search exceeded its configured backtracking budget `max_steps`.
    StepLimitExceeded {
        /// Configured step cap.
        max_steps: usize,
    },
    /// Matroid parameters or ground set size exceeded supported bitset/slice bounds.
    InvalidMatroidParameters,
    /// Incidence system violated Steiner or BIBD $(v, b, r, k, \lambda)$ axioms.
    InvalidBlockDesign {
        /// Static description of the violated axiom.
        reason: &'static str,
    },
}

impl fmt::Display for CombinatoricsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::ScratchCapacityExceeded {
                required,
                available,
            } => write!(
                f,
                "scratch slice too small: required {required}, got {available}"
            ),
            Self::InvalidCsrStructure => f.write_str("invalid CSR row_ptr or col_ind structure"),
            Self::IndexOutOfBounds { index, len } => {
                write!(f, "index {index} out of bounds for length {len}")
            }
            Self::InsufficientVertices {
                count,
                min_required,
            } => write!(
                f,
                "insufficient vertices: got {count}, require at least {min_required}"
            ),
            Self::NonConvergence { max_sweeps } => {
                write!(
                    f,
                    "Jacobi eigensolver did not converge in {max_sweeps} sweeps"
                )
            }
            Self::ArithmeticOverflow => f.write_str("exact combinatorial integer overflow"),
            Self::ZeroConstantTerm => f.write_str("series constant term a_0 must be non-zero"),
            Self::StepLimitExceeded { max_steps } => {
                write!(f, "combinatorial search step budget ({max_steps}) exceeded")
            }
            Self::InvalidMatroidParameters => f.write_str("invalid matroid rank or ground set"),
            Self::InvalidBlockDesign { reason } => write!(f, "invalid block design: {reason}"),
        }
    }
}

impl core::error::Error for CombinatoricsError {}

impl Diagnostic for CombinatoricsError {
    fn severity(&self) -> Severity {
        Severity::Error
    }

    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visitor.record_str("error_type", "CombinatoricsError");
        visitor.record_display("description", self);
    }
}
