// [cite:engine_symbolic]
//! Structured `#![no_std]` diagnostics for symbolic DAGs, univariate polynomial algebra,
//! and flat Wengert reverse-mode automatic differentiation tapes.

use core::fmt;
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use math_memory::ArenaError;

/// Error returned by `#![no_std]` symbolic DAG, polynomial, and reverse-mode tape routines.
///
/// Mathematical invariant:
/// $$\text{used\_bytes} \le \text{capacity}, \quad \text{depth} \le \text{MAX\_EVAL\_DEPTH}$$
///
/// Reference: `docs/math_specs/engine_symbolic.md`.
///
/// # Stability
/// Deterministic error propagation without panicking or allocating on the heap.
///
/// # Domain of Validity
/// Covers arena exhaustion, capacity limits, invalid node/variable indices, zero division,
/// dimension mismatches, and unsupported symbolic constructs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SymbolicError {
    /// Underlying [`ByteArena`](math_memory::ByteArena) or workspace slice exhaustion.
    Arena(ArenaError),
    /// Symbolic DAG node table or hash table exceeded its pre-allocated slot capacity.
    CapacityExceeded {
        /// Number of slots requested.
        required: usize,
        /// Number of slots available.
        capacity: usize,
    },
    /// Iterative traversal or expression nesting exceeded the bounded stack depth.
    DepthLimitExceeded {
        /// Maximum permitted iterative stack depth.
        limit: usize,
    },
    /// Referenced DAG node or tape variable handle lies outside the active buffer.
    InvalidIndex {
        /// Requested node or variable index.
        index: usize,
        /// Current valid length.
        len: usize,
    },
    /// Referenced variable identifier is unknown or exceeds variable table bounds.
    UnknownVariable {
        /// Requested variable slot or identifier index.
        var_id: u16,
    },
    /// Exact division by an identically zero polynomial or zero scalar divisor.
    DivisionByZero,
    /// Matrix, slice, or polynomial buffer dimensions do not satisfy the operator contract.
    DimensionMismatch {
        /// Expected slice length or dimension.
        expected: usize,
        /// Actual slice length or dimension supplied.
        actual: usize,
    },
    /// Encountered a `NaN` or infinite scalar constant or primal value.
    NonFiniteValue,
    /// Encountered an AST construct or function name not supported by the target lowering pass.
    UnsupportedOperation {
        /// Static tag describing the unsupported operation.
        op: &'static str,
    },
}

impl SymbolicError {
    /// Stable diagnostic code identifying the failure class.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Arena(_) => "E_SYM_ARENA",
            Self::CapacityExceeded { .. } => "E_SYM_CAPACITY",
            Self::DepthLimitExceeded { .. } => "E_SYM_DEPTH",
            Self::InvalidIndex { .. } => "E_SYM_INDEX",
            Self::UnknownVariable { .. } => "E_SYM_UNKNOWN_VAR",
            Self::DivisionByZero => "E_SYM_DIV_ZERO",
            Self::DimensionMismatch { .. } => "E_SYM_DIM_MISMATCH",
            Self::NonFiniteValue => "E_SYM_NON_FINITE",
            Self::UnsupportedOperation { .. } => "E_SYM_UNSUPPORTED_OP",
        }
    }
}

impl From<ArenaError> for SymbolicError {
    #[inline]
    fn from(err: ArenaError) -> Self {
        Self::Arena(err)
    }
}

impl fmt::Display for SymbolicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Arena(err) => write!(f, "symbolic arena error: {err}"),
            Self::CapacityExceeded { required, capacity } => write!(
                f,
                "symbolic capacity exceeded (required {required}, capacity {capacity})"
            ),
            Self::DepthLimitExceeded { limit } => {
                write!(f, "symbolic iterative stack depth exceeded limit {limit}")
            }
            Self::InvalidIndex { index, len } => {
                write!(f, "symbolic index {index} out of bounds for length {len}")
            }
            Self::UnknownVariable { var_id } => {
                write!(f, "unknown symbolic variable slot {var_id}")
            }
            Self::DivisionByZero => f.write_str("symbolic division by zero"),
            Self::DimensionMismatch { expected, actual } => write!(
                f,
                "symbolic dimension mismatch (expected {expected}, got {actual})"
            ),
            Self::NonFiniteValue => f.write_str("non-finite scalar value in symbolic engine"),
            Self::UnsupportedOperation { op } => {
                write!(f, "unsupported symbolic operation: {op}")
            }
        }
    }
}

impl core::error::Error for SymbolicError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Arena(err) => Some(err),
            _ => None,
        }
    }
}

impl Diagnostic for SymbolicError {
    fn severity(&self) -> Severity {
        Severity::Error
    }

    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visitor.record_str("code", self.code());
        visitor.record_str("error_type", "SymbolicError");
        visitor.record_display("description", self);
        match self {
            Self::Arena(err) => err.visit_fields(visitor),
            Self::CapacityExceeded { required, capacity } => {
                visitor.record_usize("required", *required);
                visitor.record_usize("capacity", *capacity);
            }
            Self::DepthLimitExceeded { limit } => {
                visitor.record_usize("limit", *limit);
            }
            Self::InvalidIndex { index, len } => {
                visitor.record_usize("index", *index);
                visitor.record_usize("len", *len);
            }
            Self::UnknownVariable { var_id } => {
                visitor.record_u32("var_id", u32::from(*var_id));
            }
            Self::DimensionMismatch { expected, actual } => {
                visitor.record_usize("expected", *expected);
                visitor.record_usize("actual", *actual);
            }
            Self::UnsupportedOperation { op } => {
                visitor.record_str("operation", op);
            }
            Self::DivisionByZero | Self::NonFiniteValue => {}
        }
    }
}
