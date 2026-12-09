pub use crate::ai::lorahub::LoraError;
use math_diagnostics::Diagnostic;
use thiserror::Error;

/// Error variants produced by AI architectures, optimizers, and training loops.
#[derive(Error, Debug, Clone, PartialEq, Diagnostic)]
#[diagnostic(
    umbrella_type = "AIError",
    forward(LinearAlgebra => [pure_math::error::LinalgError])
)]
pub enum AIError {
    /// Invalid parameter value (e.g. negative learning rate).
    #[error("Invalid parameter {name}: {value}")]
    InvalidParameter {
        /// Parameter identifier.
        name: String,
        /// Rejected numeric value.
        value: f64,
    },

    /// Optimization failed or diverged.
    #[error("Optimization diverged")]
    OptimizationDivergence,

    /// State is uninitialized.
    #[error("Uninitialized state: {name}")]
    UninitializedState {
        /// Name of the uninitialized state buffer or parameter.
        name: String,
    },

    /// Model dimension is incompatible with the requested attention head count.
    #[error(
        "Model dimension d_model ({d_model}) must be divisible by positive head count h ({heads})"
    )]
    InvalidHeadConfiguration {
        /// Embedding dimension `d_model`.
        d_model: usize,
        /// Requested number of attention heads `h`.
        heads: usize,
    },

    /// Number of per-head weight matrices did not match head count `h`.
    #[error(
        "Expected {expected} weight matrices per projection type, got w_q: {got_q}, w_k: {got_k}, w_v: {got_v}"
    )]
    HeadCountMismatch {
        /// Expected number of heads `h`.
        expected: usize,
        /// Supplied query projection count.
        got_q: usize,
        /// Supplied key projection count.
        got_k: usize,
        /// Supplied value projection count.
        got_v: usize,
    },

    /// Output projection weight matrix had incompatible dimensions.
    #[error(
        "{projection} dimension mismatch: expected ({}, {}), got ({}, {})",
        expected.0,
        expected.1,
        actual.0,
        actual.1
    )]
    ProjectionShapeMismatch {
        /// Name of the projection matrix (`w_o`).
        projection: &'static str,
        /// Expected `(nrows, ncols)` shape.
        expected: (usize, usize),
        /// Actual `(nrows, ncols)` shape.
        actual: (usize, usize),
    },

    /// Per-head projection weight matrix had incompatible dimensions.
    #[error(
        "Head {head} {projection} dimension mismatch: expected ({}, {}), got ({}, {})",
        expected.0,
        expected.1,
        actual.0,
        actual.1
    )]
    HeadProjectionShapeMismatch {
        /// Zero-based attention head index.
        head: usize,
        /// Name of the head projection matrix (`w_q`, `w_k`, or `w_v`).
        projection: &'static str,
        /// Expected `(nrows, ncols)` shape.
        expected: (usize, usize),
        /// Actual `(nrows, ncols)` shape.
        actual: (usize, usize),
    },

    /// Row-major cell mask slice length did not match `width * height`.
    #[error("Cell mask length {actual} does not match expected grid size {expected}")]
    CellMaskLengthMismatch {
        /// Expected cell count (`width * height`).
        #[diagnostic(record)]
        expected: usize,
        /// Actual slice length supplied.
        #[diagnostic(record)]
        actual: usize,
    },

    /// Byte tag in a serialized grid mask did not map to a valid `GridCellRole`.
    #[error("Invalid GridCellRole tag {code} at cell index {index}")]
    InvalidCellRoleTag {
        /// Zero-based cell index where the invalid tag occurred.
        #[diagnostic(record)]
        index: usize,
        /// Rejected raw byte tag.
        #[diagnostic(record)]
        code: u8,
    },

    /// Numerical precondition or scalar conversion failed during AI loss or optimizer execution.
    #[error("{0}")]
    NumericalInvalid(&'static str),

    /// Wrapped foundational error from `math_commons`.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Math(#[from] math_commons::error::MathError),

    /// Foundational `#![no_std]` byte-arena error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Arena(#[from] math_commons::error::ArenaError),

    /// Foundational `#![no_std]` ODE/SDE solver error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Diffeq(#[from] engine_diffeq::DiffeqError),

    /// Foundational `#![no_std]` optimization, control, DP, MFG, and Nash engine error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Opt(#[from] engine_opt::error::OptError),

    /// Foundational `#![no_std]` symbolic DAG, polynomial, and reverse-AD tape error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Symbolic(#[from] engine_symbolic::SymbolicError),

    /// Upstream numerical optimization error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Optimization(#[from] pure_math::error::OptimizationError),

    /// LoRA adapter ensemble error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Lora(#[from] LoraError),

    /// Upstream numerical linear algebra error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    LinearAlgebra(#[from] pure_math::error::LinearAlgebraError),
}

/// Standard result alias used across `domain_ai` computations.
pub type Result<T> = math_commons::error::MathResult<T>;

#[cfg(test)]
mod tests {
    use super::*;
    use math_diagnostics::Severity;
    use std::error::Error as StdError;

    #[test]
    #[verified_engine::verified]
    fn test_ai_error_math_preserves_source() {
        let err = AIError::from(math_commons::error::MathError::DimensionMismatch {
            expected: math_commons::math_kernel::types::Dimension(2),
            actual: math_commons::math_kernel::types::Dimension(3),
        });
        assert!(err.source().is_some());
        assert_eq!(err.severity(), Severity::Error);
    }
}
