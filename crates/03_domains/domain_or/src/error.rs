// [cite:or]
//! Typed leaf errors and crate-level umbrella error for `domain_or`.

use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use math_memory::ArenaError;
use thiserror::Error;

/// Errors returned by TSP, CVRP, and VRPTW vehicle routing solvers.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum RoutingError {
    /// Node count is zero or exceeds solver bitmask / capacity bounds.
    #[error("Invalid node count {count} (allowed range: {min}..={max})")]
    InvalidNodeCount {
        /// Provided node count.
        count: usize,
        /// Minimum allowed nodes.
        min: usize,
        /// Maximum allowed nodes.
        max: usize,
    },
    /// Flattened distance/cost matrix length does not equal `n * n`.
    #[error("Distance matrix length {actual} does not match expected {expected}")]
    DimensionMismatch {
        /// Expected slice length.
        expected: usize,
        /// Actual slice length.
        actual: usize,
    },
    /// Distance, demand, capacity, or time-window parameter is non-finite or out of bounds.
    #[error("Invalid routing parameter `{name}`: {value}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Rejected numeric value.
        value: f64,
    },
    /// Customer demand exceeds vehicle capacity or time-window constraints are infeasible.
    #[error("Infeasible routing instance: {reason}")]
    Infeasible {
        /// Diagnostic infeasibility description.
        reason: &'static str,
    },
    /// Preallocated scratch arena or output slice is too small.
    #[error("Routing workspace error: {0}")]
    Arena(#[from] ArenaError),
}

/// Errors returned by assignment, minimum-cost flow, knapsack, and facility location solvers.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum NetworkFlowError {
    /// Dimension or slice length mismatch.
    #[error("Network dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected dimension.
        expected: usize,
        /// Actual dimension.
        actual: usize,
    },
    /// Invalid node index, arc weight, capacity, or demand parameter.
    #[error("Invalid network parameter `{name}`: {value}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Rejected numeric value.
        value: f64,
    },
    /// Vertex index out of bounds.
    #[error("Vertex index {vertex} out of bounds for graph with {num_nodes} nodes")]
    InvalidVertex {
        /// Out-of-bounds vertex index.
        vertex: usize,
        /// Total vertex count.
        num_nodes: usize,
    },
    /// Requested flow or assignment is infeasible (e.g., negative cost cycle or insufficient capacity).
    #[error("Infeasible network flow problem: {reason}")]
    Infeasible {
        /// Diagnostic infeasibility description.
        reason: &'static str,
    },
    /// Preallocated scratch arena or output slice is too small.
    #[error("Network workspace error: {0}")]
    Arena(#[from] ArenaError),
}

/// Errors returned by flow-shop, CPM, job-shop, and RCPSP scheduling solvers.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum SchedulingError {
    /// Empty job/activity list or slice length mismatch.
    #[error("Scheduling dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// Invalid duration, machine index, or resource requirement.
    #[error("Invalid scheduling parameter `{name}`: {value}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Rejected numeric value.
        value: f64,
    },
    /// Precedence graph contains a directed cycle.
    #[error("Precedence graph contains a cycle; topological schedule does not exist")]
    CyclicPrecedence,
    /// Invalid activity or machine index in precedence/routing data.
    #[error("Index {index} out of bounds (limit {limit})")]
    IndexOutOfBounds {
        /// Out-of-bounds index.
        index: usize,
        /// Exclusive upper bound.
        limit: usize,
    },
    /// Resource demand exceeds available renewable resource capacity.
    #[error("Infeasible schedule: {reason}")]
    Infeasible {
        /// Diagnostic infeasibility description.
        reason: &'static str,
    },
    /// Preallocated scratch arena or output slice is too small.
    #[error("Scheduling workspace error: {0}")]
    Arena(#[from] ArenaError),
}

/// Errors returned by EOQ, `(Q, R)`, Wagner-Whitin, `(s, S)` MDP, newsvendor, and bullwhip solvers.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum InventoryError {
    /// Empty demand horizon or mismatched output slice length.
    #[error("Inventory dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// Non-finite or out-of-domain inventory parameter (e.g. non-positive holding cost or probability).
    #[error("Invalid inventory parameter `{name}`: {value}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Rejected numeric value.
        value: f64,
    },
    /// Wrapped dynamic programming solver error from `engine_opt`.
    #[error("Inventory MDP solver error: {0}")]
    Opt(#[from] engine_opt::error::OptError),
    /// Preallocated scratch arena or output slice is too small.
    #[error("Inventory workspace error: {0}")]
    Arena(#[from] ArenaError),
}

impl Diagnostic for RoutingError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::Arena(err) => err.severity(),
            _ => Severity::Error,
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        if let Self::Arena(err) = self {
            err.visit_fields(visitor);
        }
        visitor.record_str("error_type", "RoutingError");
        visitor.record_display("description", self);
    }
}

impl Diagnostic for NetworkFlowError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::Arena(err) => err.severity(),
            _ => Severity::Error,
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        if let Self::Arena(err) = self {
            err.visit_fields(visitor);
        }
        visitor.record_str("error_type", "NetworkFlowError");
        visitor.record_display("description", self);
    }
}

impl Diagnostic for SchedulingError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::Arena(err) => err.severity(),
            _ => Severity::Error,
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        if let Self::Arena(err) = self {
            err.visit_fields(visitor);
        }
        visitor.record_str("error_type", "SchedulingError");
        visitor.record_display("description", self);
    }
}

impl Diagnostic for InventoryError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::Opt(err) => err.severity(),
            Self::Arena(err) => err.severity(),
            _ => Severity::Error,
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        match self {
            Self::Opt(err) => err.visit_fields(visitor),
            Self::Arena(err) => err.visit_fields(visitor),
            _ => {}
        }
        visitor.record_str("error_type", "InventoryError");
        visitor.record_display("description", self);
    }
}

mod umbrella;
pub use umbrella::OrDomainError;
