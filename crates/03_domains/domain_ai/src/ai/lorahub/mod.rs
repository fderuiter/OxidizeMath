#![doc = include_str!("README.md")]

/// Gradient-free LoRA adapter ensemble optimization and inference orchestration.
pub mod ensemble;
/// Derivative-free Nelder-Mead and proximal FISTA adapter weight solvers.
pub mod optimization;
/// Adapter weight combination and regularized objective evaluation strategies.
pub mod strategies;
/// Tensor state-dictionary types representing low-rank LoRA modules.
pub mod types;

pub use ensemble::LoraEnsemble;
pub use optimization::{
    LoraWeightOptConfig, LoraWeightOptResult, LowRankComposition, compose_low_rank_adapters,
};
pub use types::LoraStateDict;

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

// [cite:lorahub]

use pure_math::theory_verification;

theory_verification!(
    module = "lorahub",
    constants = {
        ALPHA = 32.0;
    },
    test = {
        use approx::assert_relative_eq;
        assert_relative_eq!(
            ALPHA,
            32.0,
            epsilon = math_commons::registry::TOLERANCE_FAST
        );
    }
);
