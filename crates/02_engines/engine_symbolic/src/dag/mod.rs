// [cite:engine_symbolic]
//! Hash-consed symbolic DAG engine over [`math_memory::SolverWorkspace`].

pub mod arena_dag;
#[cfg(feature = "alloc")]
pub mod bridge;
#[cfg(feature = "alloc")]
mod bridge_helpers;
pub mod diff;
mod domain;
pub mod node;
pub mod simplify;
mod simplify_mul;

pub use arena_dag::{ArenaDag, dag_workspace_bytes};
#[cfg(feature = "alloc")]
pub use bridge::{
    compile_derivative_with_vars, compile_simplified, compile_simplified_with_vars,
    differentiate_expr, simplify_expr,
};
pub use node::{DagFunc1, DagFunc2, DagOp, MAX_DAG_DEPTH, NodeId};
