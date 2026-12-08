// [cite:engine_symbolic]
#![no_std]
#![forbid(unsafe_code)]
#![doc = include_str!("../README.md")]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(any(test, feature = "std"))]
extern crate std;

/// Hash-consed symbolic DAG engine over [`SolverWorkspace`].
///
/// # Example
///
/// ```rust
/// use engine_symbolic::dag_workspace_bytes;
///
/// assert!(dag_workspace_bytes(16) >= 256);
/// ```
pub mod dag;
/// Typed `#![no_std]` symbolic DAG, polynomial, and reverse-AD error diagnostics.
pub mod error;
/// Zero-allocation `#![no_std]` univariate polynomial algebra over [`SolverWorkspace`].
///
/// # Example
///
/// ```rust
/// use engine_symbolic::{poly_degree, poly_derivative_into, poly_eval_horner};
///
/// // p(x) = 1 + 2x + 3x^2
/// let p = [1.0_f64, 2.0, 3.0];
/// assert_eq!(poly_degree(&p, 1e-12), Some(2));
/// assert!((poly_eval_horner(&p, 2.0) - 17.0).abs() < 1e-12);
/// let mut dp = [0.0_f64; 2];
/// let len = poly_derivative_into(&p, &mut dp, 1e-12).expect("derivative");
/// assert_eq!(len, 2);
/// assert!((dp[0] - 2.0).abs() < 1e-12);
/// assert!((dp[1] - 6.0).abs() < 1e-12);
/// ```
pub mod poly;
/// Flat Wengert reverse-mode automatic differentiation tape over [`SolverWorkspace`].
///
/// # Example
///
/// ```rust
/// use engine_symbolic::{TapeCapacity, tape_workspace_bytes};
///
/// let cap = TapeCapacity {
///     vars: 32,
///     ops: 16,
///     meta_indices: 16,
///     meta_scalars: 16,
/// };
/// assert!(tape_workspace_bytes::<f64>(cap) > 0);
/// ```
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
