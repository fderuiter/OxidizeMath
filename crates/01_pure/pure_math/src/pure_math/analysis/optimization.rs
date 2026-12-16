//! Modular mathematical optimization suite for `pure_math`.
//!
//! Provides zero-allocation workspace-backed solvers across six optimization families:
//! - [`first_order`]: Stochastic and adaptive gradient steppers ([`SGD`], [`Adam`], [`Optimizer`]).
//! - [`proximal`]: Proximal splitting (`ISTA`, `FISTA`) and [`soft_threshold`] for [`L1RegularizedLeastSquares`].
//! - [`lp`]: Two-phase [`SimplexSolver`] with Bland's anti-cycling rule and dual shadow prices.
//! - [`qp`]: Primal active-set convex [`QuadraticProgram`] solver with KKT multipliers.
//! - [`constrained`]: Box-constrained [`ProjectedGradientSolver`], [`LbfgsBSolver`], and [`AugmentedLagrangianSolver`].
//! - [`direct_search`]: Derivative-free n-D [`NelderMeadSolver`] and 1D [`BrentMinimizer`].
//! - [`pareto`]: Multi-objective weighted-sum sweeps, $\varepsilon$-constraint solving, and non-dominated frontier extraction.

use super::evolution::EvolutionError;
use thiserror::Error;

/// Box-constrained (`ProjectedGradient`, `L-BFGS-B`) and nonlinear [`AugmentedLagrangianSolver`] solvers.
pub mod constrained;
/// Derivative-free n-D [`NelderMeadSolver`] simplex minimization.
pub mod direct_search;
/// First-order gradient optimizers ([`SGD`], [`Adam`], [`Optimizer`], [`ModelOptimizer`], [`Trainable`]).
pub mod first_order;
/// Two-phase [`SimplexSolver`] linear programming with Bland's rule and dual shadow prices.
pub mod lp;
/// Multi-objective Pareto frontier extraction, weighted-sum sweeps, and $\varepsilon$-constraint utilities.
pub mod pareto;
/// Proximal gradient (`ISTA` and `FISTA`) solvers for [`L1RegularizedLeastSquares`].
pub mod proximal;
/// Primal active-set convex [`QuadraticProgram`] solver.
pub mod qp;

/// Errors that can occur during optimization.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum OptimizationError {
    /// Variant `ConversionError` (ConversionError).
    #[error("Failed to convert numerical value")]
    ConversionError,
    /// Dimension mismatch between prediction and target tensors during optimization.
    #[error("Dimension mismatch during optimization: expected {expected}, actual {actual}")]
    DimensionMismatch {
        /// Expected vector/matrix dimension.
        expected: usize,
        /// Actual vector/matrix dimension encountered.
        actual: usize,
    },
    /// Non-finite or out-of-domain input encountered during optimization or loss evaluation.
    #[error("Invalid optimization input: {reason}")]
    InvalidInput {
        /// Description of the violated input invariant.
        reason: String,
    },
    /// Wrapped evolution engine error preserving causal source.
    #[error("Evolution solver error: {0}")]
    Evolution(#[from] EvolutionError),
}

pub use super::roots::{BrentMinimizer, MinimizationResult1D, Minimizer1D};
pub use constrained::{
    AugmentedLagrangianConfig, AugmentedLagrangianSolution, AugmentedLagrangianSolver,
    AugmentedLagrangianStats, AugmentedLagrangianWorkspace, BoxBounds, ConstrainedSolution,
    ConstrainedStats, LbfgsBConfig, LbfgsBSolver, LbfgsBWorkspace, ProjectedGradientConfig,
    ProjectedGradientSolver, ProjectedGradientWorkspace, project_box_in_place, project_box_slice,
};
pub use direct_search::{
    NelderMeadConfig, NelderMeadSolution, NelderMeadSolver, NelderMeadStats, NelderMeadWorkspace,
};
pub use first_order::{
    Adam, AdamState, AdamState2D, ModelOptimizer, Optimizer, ParamType, SGD, Trainable,
};
pub use lp::{
    LinearProgram, LpConstraintSense, LpPivotStep, LpSolution, LpStats, LpStatus, SimplexConfig,
    SimplexSolver, SimplexWorkspace,
};
pub use pareto::{
    ParetoPoint, ParetoWorkspace, dominates, extract_pareto_frontier,
    extract_pareto_frontier_indices_into, sweep_epsilon_constraint_2d, sweep_weighted_sum,
};
pub use proximal::{
    L1RegularizedLeastSquares, ProximalConfig, ProximalSolution, ProximalStats, ProximalWorkspace,
    soft_threshold,
};
pub use qp::{QpConfig, QpSolution, QpStats, QpStatus, QpWorkspace, QuadraticProgram};

impl From<engine_opt::OptError> for OptimizationError {
    fn from(err: engine_opt::OptError) -> Self {
        match err {
            engine_opt::OptError::InvalidDimension => Self::DimensionMismatch {
                expected: 0,
                actual: 0,
            },
            other => Self::InvalidInput {
                reason: other.to_string(),
            },
        }
    }
}

pub(crate) fn map_opt_error(err: engine_opt::OptError) -> OptimizationError {
    OptimizationError::from(err)
}

#[cfg(test)]
mod tests;

// [cite:pure_math]
// [cite:engine_opt]
