use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use thiserror::Error;

/// Errors returned by LoRA adapter ensemble combination routines.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LoraError {
    /// No LoRA adapter modules were supplied to combine.
    #[error("Ensemble is empty; cannot combine.")]
    EmptyEnsemble,
    /// Empty weight slice supplied for LoRA adapter combination.
    #[error("Weights cannot be empty.")]
    EmptyWeights,
    /// Weight count differed from the number of LoRA modules in the ensemble.
    #[error("The number of weights must match the number of modules in the ensemble.")]
    WeightModuleMismatch,
    /// Corresponding parameter matrices across LoRA modules had incompatible dimensions.
    #[error("Mismatched tensor shapes for the same key.")]
    TensorShapeMismatch,
    /// LoRA modules did not expose identical parameter key sets.
    #[error("Mismatched keys between LoRA modules.")]
    KeyMismatch,
    /// Invalid optimization bound, regularization weight, or solver tolerance.
    #[error("Invalid LoRA optimization parameter: {0}")]
    InvalidParameter(&'static str),
    /// Numerical solver failed while optimizing LoRA ensemble weights.
    #[error("LoRA weight optimization failed: {0}")]
    OptimizationFailed(String),
}

impl Diagnostic for LoraError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }
    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visitor.record_str("error_type", "LoraError");
        visitor.record_display("description", self);
    }
}

/// Error variants produced by AI architectures, optimizers, and training loops.
#[derive(Error, Debug, Clone, PartialEq)]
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
        expected: usize,
        /// Actual slice length supplied.
        actual: usize,
    },

    /// Byte tag in a serialized grid mask did not map to a valid `GridCellRole`.
    #[error("Invalid GridCellRole tag {code} at cell index {index}")]
    InvalidCellRoleTag {
        /// Zero-based cell index where the invalid tag occurred.
        index: usize,
        /// Rejected raw byte tag.
        code: u8,
    },

    /// Wrapped foundational error from `math_commons`.
    #[error("{0}")]
    Math(#[from] math_commons::error::MathError),

    /// Foundational `#![no_std]` byte-arena error.
    #[error("{0}")]
    Arena(#[from] math_commons::error::ArenaError),

    /// Foundational `#![no_std]` differential-equation solver error.
    #[error("{0}")]
    Diffeq(#[from] engine_diffeq::DiffeqError),

    /// Foundational `#![no_std]` Kalman filter tracking error.
    #[error("{0}")]
    Kalman(#[from] engine_diffeq::KalmanError),

    /// Foundational `#![no_std]` curve-fitting solver error.
    #[error("{0}")]
    Fit(#[from] engine_opt::error::FitError),

    /// Foundational `#![no_std]` optimization, control, DP, MFG, and Nash engine error.
    #[error("{0}")]
    Opt(#[from] engine_opt::error::OptError),

    /// Foundational `#![no_std]` partial-differential-equation solver error.
    #[error("{0}")]
    Pde(#[from] engine_opt::PdeError),

    /// Foundational `#![no_std]` spectral and wavelet transform engine error.
    #[error("{0}")]
    Spectral(#[from] engine_opt::error::SpectralError),

    /// Foundational `#![no_std]` symbolic DAG, polynomial, and reverse-AD tape error.
    #[error("{0}")]
    Symbolic(#[from] engine_symbolic::SymbolicError),

    /// Upstream numerical optimization error.
    #[error("{0}")]
    Optimization(#[from] pure_math::error::OptimizationError),

    /// LoRA adapter ensemble error.
    #[error("{0}")]
    Lora(#[from] LoraError),

    /// Upstream numerical linear algebra error.
    #[error("{0}")]
    LinearAlgebra(#[from] pure_math::error::LinearAlgebraError),
}

/// Standard result alias used across `domain_ai` computations.
pub type Result<T> = math_commons::error::MathResult<T>;

impl From<pure_math::error::LinalgError> for AIError {
    #[verified_engine::verified]
    fn from(err: pure_math::error::LinalgError) -> Self {
        Self::LinearAlgebra(pure_math::error::LinearAlgebraError::from(err))
    }
}

impl Diagnostic for AIError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::Math(err) => err.severity(),
            Self::Arena(err) => err.severity(),
            Self::Diffeq(err) => err.severity(),
            Self::Kalman(err) => err.severity(),
            Self::Fit(err) => err.severity(),
            Self::Opt(err) => err.severity(),
            Self::Pde(err) => err.severity(),
            Self::Spectral(err) => err.severity(),
            Self::Symbolic(err) => err.severity(),
            Self::Optimization(err) => err.severity(),
            Self::Lora(err) => err.severity(),
            Self::LinearAlgebra(err) => err.severity(),
            _ => Severity::Error,
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        match self {
            Self::Math(err) => err.visit_fields(visitor),
            Self::Arena(err) => err.visit_fields(visitor),
            Self::Diffeq(err) => err.visit_fields(visitor),
            Self::Kalman(err) => err.visit_fields(visitor),
            Self::Fit(err) => err.visit_fields(visitor),
            Self::Opt(err) => err.visit_fields(visitor),
            Self::Pde(err) => err.visit_fields(visitor),
            Self::Spectral(err) => err.visit_fields(visitor),
            Self::Symbolic(err) => err.visit_fields(visitor),
            Self::Optimization(err) => err.visit_fields(visitor),
            Self::Lora(err) => err.visit_fields(visitor),
            Self::LinearAlgebra(err) => err.visit_fields(visitor),
            Self::CellMaskLengthMismatch { expected, actual } => {
                visitor.record_str("error_type", "AIError");
                visitor.record_display("description", self);
                visitor.record_usize("expected", *expected);
                visitor.record_usize("actual", *actual);
            }
            Self::InvalidCellRoleTag { index, code } => {
                visitor.record_str("error_type", "AIError");
                visitor.record_display("description", self);
                visitor.record_usize("index", *index);
                visitor.record_u64("code", u64::from(*code));
            }
            _ => {
                visitor.record_str("error_type", "AIError");
                visitor.record_display("description", self);
            }
        }
        visitor.record_str("umbrella_type", "AIError");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
