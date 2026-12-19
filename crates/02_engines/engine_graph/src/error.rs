// [cite:engine_graph]
//! Structured `#![no_std]` diagnostics for CSR graph traversals, shortest paths, network flows,
//! structural decompositions, planarity testing, centrality metrics, and Laplacian spectral solvers.

use core::fmt;
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use math_memory::ArenaError;
use math_scalars::CsrError;

/// Error returned by `#![no_std]` CSR graph solvers in `engine_graph`.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Deterministic, stack-allocated error propagation with zero heap allocations and no panics.
///
/// # Domain of Validity
/// Covers non-square or malformed CSR inputs, out-of-range vertex indices, negative edge weights
/// or negative-weight cycles, cyclic DAG inputs, insufficient caller output or workspace buffers,
/// invalid solver parameters, and numerical or eigensolver failures.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GraphError {
    /// CSR structure or weight validation failed.
    InvalidCsr(CsrError),
    /// Caller-supplied `SolverWorkspace` ran out of aligned scratch bytes.
    InsufficientWorkspace(ArenaError),
    /// A graph matrix was not square or slice lengths did not match the graph dimensions.
    DimensionMismatch {
        /// Expected dimension or length.
        expected: usize,
        /// Actual dimension or length supplied.
        actual: usize,
    },
    /// A caller-supplied output slice was smaller than required.
    InsufficientOutput {
        /// Minimum required slice length.
        required: usize,
        /// Available slice length.
        available: usize,
    },
    /// A vertex index was outside `0..num_nodes`.
    InvalidVertex {
        /// Offending vertex index.
        vertex: usize,
        /// Total vertex count.
        num_nodes: usize,
    },
    /// A solver requiring non-negative weights or capacities encountered a negative or non-finite value.
    NegativeWeight {
        /// Offending edge weight or capacity.
        weight: f64,
    },
    /// A reachable negative-weight cycle prevented finite shortest paths or min-cost flow potentials.
    NegativeCycle,
    /// A directed cycle was detected where a DAG was required (e.g. topological sort).
    CycleDetected,
    /// A numeric solver parameter (damping, tolerance, iteration budget, heuristic) was invalid.
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Supplied numeric value.
        value: f64,
    },
    /// Numerical instability or non-finite intermediate value encountered during evaluation.
    NumericalInstability {
        /// Static explanation of the failure.
        reason: &'static str,
    },
    /// Iterative solver (e.g. PageRank or Jacobi eigensolver) did not converge within `max_iters`.
    ConvergenceFailure {
        /// Maximum iterations attempted.
        max_iters: usize,
    },
}

impl GraphError {
    /// Stable diagnostic code identifying the failure class.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::InvalidCsr(_) => "E_GRAPH_INVALID_CSR",
            Self::InsufficientWorkspace(_) => "E_GRAPH_WORKSPACE",
            Self::DimensionMismatch { .. } => "E_GRAPH_DIM_MISMATCH",
            Self::InsufficientOutput { .. } => "E_GRAPH_OUTPUT_LEN",
            Self::InvalidVertex { .. } => "E_GRAPH_INVALID_VERTEX",
            Self::NegativeWeight { .. } => "E_GRAPH_NEGATIVE_WEIGHT",
            Self::NegativeCycle => "E_GRAPH_NEGATIVE_CYCLE",
            Self::CycleDetected => "E_GRAPH_CYCLE_DETECTED",
            Self::InvalidParameter { .. } => "E_GRAPH_INVALID_PARAM",
            Self::NumericalInstability { .. } => "E_GRAPH_NUMERICAL",
            Self::ConvergenceFailure { .. } => "E_GRAPH_CONVERGENCE",
        }
    }
}

impl From<CsrError> for GraphError {
    #[inline]
    fn from(err: CsrError) -> Self {
        Self::InvalidCsr(err)
    }
}

impl From<ArenaError> for GraphError {
    #[inline]
    fn from(err: ArenaError) -> Self {
        Self::InsufficientWorkspace(err)
    }
}

#[cfg(feature = "linalg")]
impl From<engine_linalg::LinalgError> for GraphError {
    #[inline]
    fn from(err: engine_linalg::LinalgError) -> Self {
        match err {
            engine_linalg::LinalgError::DimensionMismatch => Self::DimensionMismatch {
                expected: 0,
                actual: 0,
            },
            engine_linalg::LinalgError::NonConvergence => Self::ConvergenceFailure { max_iters: 0 },
            engine_linalg::LinalgError::WorkspaceTooSmall {
                required,
                available,
            } => Self::InsufficientWorkspace(ArenaError::InsufficientBytes {
                required,
                available,
                align: core::mem::align_of::<f64>(),
            }),
            _ => Self::NumericalInstability {
                reason: "engine_linalg failure during graph spectral solve",
            },
        }
    }
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCsr(err) => write!(f, "invalid CSR graph: {err}"),
            Self::InsufficientWorkspace(err) => write!(f, "insufficient graph workspace: {err}"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch (expected {expected}, got {actual})")
            }
            Self::InsufficientOutput {
                required,
                available,
            } => write!(
                f,
                "insufficient output buffer (required {required}, available {available})"
            ),
            Self::InvalidVertex { vertex, num_nodes } => {
                write!(
                    f,
                    "vertex index {vertex} out of bounds for graph with {num_nodes} nodes"
                )
            }
            Self::NegativeWeight { weight } => {
                write!(f, "negative or non-finite edge weight/capacity: {weight}")
            }
            Self::NegativeCycle => write!(f, "reachable negative-weight cycle detected"),
            Self::CycleDetected => write!(f, "directed cycle detected in topological sort"),
            Self::InvalidParameter { name, value } => {
                write!(f, "invalid graph solver parameter `{name}`: {value}")
            }
            Self::NumericalInstability { reason } => {
                write!(f, "numerical instability in engine_graph: {reason}")
            }
            Self::ConvergenceFailure { max_iters } => {
                write!(
                    f,
                    "iterative graph solver did not converge in {max_iters} iterations"
                )
            }
        }
    }
}

impl core::error::Error for GraphError {}

impl Diagnostic for GraphError {
    fn severity(&self) -> Severity {
        Severity::Error
    }

    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visitor.record_str("code", self.code());
        visitor.record_str("error_type", "GraphError");
        visitor.record_display("description", self);
        match self {
            Self::InvalidCsr(err) => err.visit_fields(visitor),
            Self::InsufficientWorkspace(err) => err.visit_fields(visitor),
            Self::DimensionMismatch { expected, actual } => {
                visitor.record_usize("expected", *expected);
                visitor.record_usize("actual", *actual);
            }
            Self::InsufficientOutput {
                required,
                available,
            } => {
                visitor.record_usize("required", *required);
                visitor.record_usize("available", *available);
            }
            Self::InvalidVertex { vertex, num_nodes } => {
                visitor.record_usize("vertex", *vertex);
                visitor.record_usize("num_nodes", *num_nodes);
            }
            Self::NegativeWeight { weight } => visitor.record_f64("weight", *weight),
            Self::InvalidParameter { name, value } => {
                visitor.record_str("name", name);
                visitor.record_f64("value", *value);
            }
            Self::NumericalInstability { reason } => visitor.record_str("reason", reason),
            Self::ConvergenceFailure { max_iters } => visitor.record_usize("max_iters", *max_iters),
            Self::NegativeCycle | Self::CycleDetected => {}
        }
    }
}
