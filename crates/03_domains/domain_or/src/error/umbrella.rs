// [cite:or]
use super::{InventoryError, NetworkFlowError, RoutingError, SchedulingError};
use engine_opt::error::{FitError, OptError, PdeError, SpectralError};
use math_commons::error::{ArenaError, MathCommonsError, MathError};
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use pure_math::error::PureMathError;
use thiserror::Error;

/// Extensible crate-level umbrella error for `domain_or` solvers and upstream math engines.
#[non_exhaustive]
#[derive(Debug, Error)]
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
    /// Foundational `#![no_std]` partial-differential-equation solver error.
    #[error("{0}")]
    Pde(#[from] PdeError),
    /// Foundational `#![no_std]` spectral and wavelet transform engine error.
    #[error("{0}")]
    Spectral(#[from] SpectralError),
    /// Upstream `pure_math` umbrella error.
    #[error("{0}")]
    PureMath(#[from] PureMathError),
}

impl From<&'static str> for OrDomainError {
    #[verified_engine::verified]
    fn from(reason: &'static str) -> Self {
        Self::Math(MathError::from(reason))
    }
}

impl OrDomainError {
    #[verified_engine::verified]
    fn as_diagnostic(&self) -> &dyn Diagnostic {
        match self {
            Self::Routing(err) => err,
            Self::NetworkFlow(err) => err,
            Self::Scheduling(err) => err,
            Self::Inventory(err) => err,
            Self::Arena(err) => err,
            Self::Math(err) => err,
            Self::MathCommons(err) => err,
            Self::Fit(err) => err,
            Self::Opt(err) => err,
            Self::Pde(err) => err,
            Self::Spectral(err) => err,
            Self::PureMath(err) => err,
        }
    }
}

impl Diagnostic for OrDomainError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        self.as_diagnostic().severity()
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        self.as_diagnostic().visit_fields(visitor);
        visitor.record_str("umbrella_type", "OrDomainError");
    }
}
