// [cite:or]
use super::{InventoryError, NetworkFlowError, RoutingError, SchedulingError};
use engine_opt::error::{FitError, OptError};
use math_commons::error::{ArenaError, MathCommonsError, MathError};
use math_diagnostics::Diagnostic;
use pure_math::error::PureMathError;
use thiserror::Error;

/// Extensible crate-level umbrella error for `domain_or` solvers and upstream math engines.
#[non_exhaustive]
#[derive(Debug, Error, Diagnostic)]
#[diagnostic(umbrella, forward(Math => [&'static str]))]
pub enum OrDomainError {
    /// Vehicle routing (TSP, CVRP, VRPTW) solver error.
    #[error("{0}")]
    Routing(#[from] RoutingError),
    /// Network flow, assignment, knapsack, or facility location solver error.
    #[error("{0}")]
    NetworkFlow(#[from] NetworkFlowError),
    /// Flow-shop, CPM, job-shop, or RCPSP scheduling solver error.
    #[error("{0}")]
    Scheduling(#[from] SchedulingError),
    /// Inventory control, dynamic lot-sizing, MDP, newsvendor, or bullwhip error.
    #[error("{0}")]
    Inventory(#[from] InventoryError),
    /// Foundational `#![no_std]` byte-arena workspace error.
    #[error("{0}")]
    Arena(#[from] ArenaError),
    /// Foundational mathematical kernel error.
    #[error("{0}")]
    Math(#[from] MathError),
    /// Foundational `math_commons` umbrella error.
    #[error("{0}")]
    MathCommons(#[from] MathCommonsError),
    /// Foundational `#![no_std]` curve-fitting solver error.
    #[error("{0}")]
    Fit(#[from] FitError),
    /// Foundational `#![no_std]` dynamic programming and optimization engine error.
    #[error("{0}")]
    Opt(#[from] OptError),
    /// Upstream `pure_math` umbrella error.
    #[error("{0}")]
    PureMath(#[from] PureMathError),
}
