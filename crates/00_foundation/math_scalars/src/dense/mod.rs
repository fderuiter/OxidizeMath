// [cite:math_scalars]
//! `alloc`-gated owned dynamic dense containers [`DenseMatrix`] and [`DenseVector`].
//!
//! Uses row-major contiguous storage matching `engine_linalg::DenseView`, with optional `serde`
//! serialization and `bytemuck` slice accessors.

/// Row-major owned dynamic matrix [`DenseMatrix`].
pub mod matrix;
mod matrix_index;
/// Matrix-vector and matrix-matrix arithmetic operators.
pub mod ops;
#[cfg(feature = "serde")]
mod serde_impl;
/// Utility mutators and direct linear solvers for dense containers.
pub mod solve;
/// Contiguous owned dynamic vector [`DenseVector`].
pub mod vector;

pub use matrix::DenseMatrix;
pub use vector::DenseVector;

#[cfg(test)]
mod tests;
