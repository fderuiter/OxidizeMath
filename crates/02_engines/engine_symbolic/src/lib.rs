// [cite:engine_symbolic]
#![no_std]
#![forbid(unsafe_code)]
#![doc = include_str!("../README.md")]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(any(test, feature = "std"))]
extern crate std;

pub mod dag;
pub mod error;
pub mod poly;
pub mod tape;

pub use dag::{ArenaDag, DagFunc1, DagFunc2, DagOp, MAX_DAG_DEPTH, NodeId, dag_workspace_bytes};
#[cfg(feature = "alloc")]
pub use dag::{
    compile_derivative_with_vars, compile_simplified, compile_simplified_with_vars,
    differentiate_expr, simplify_expr,
};
pub use error::SymbolicError;
#[cfg(feature = "alloc")]
pub use math_memory::OwnedByteArena;
pub use math_memory::{ArenaCheckpoint, ArenaError, ByteArena, ByteCursor, SolverWorkspace};
pub use math_scalars::{ComplexField, RealField, Scalar};
pub use poly::{
    RootInterval, SquareFreeFactor, isolate_real_roots_into, poly_degree, poly_derivative_into,
    poly_discriminant, poly_div_rem_into, poly_effective_len, poly_eval_horner,
    poly_extended_gcd_into, poly_gcd_into, poly_gcd_workspace_bytes, poly_make_monic,
    poly_max_norm, poly_resultant, resultant_workspace_bytes, sturm_root_count,
    sturm_workspace_bytes, yun_square_free_into, yun_workspace_bytes,
};
pub use tape::{ReverseTape, TapeCapacity, TapeSlice, TapeVar, tape_workspace_bytes};

#[cfg(test)]
mod tests;
