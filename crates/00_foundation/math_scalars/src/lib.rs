// [cite:math_scalars]
#![no_std]
#![doc = include_str!("../README.md")]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(any(test, feature = "std"))]
extern crate std;

/// Stack-allocated [`CompensatedSum`] (Neumaier) and exponent-rescaled [`CompensatedDot`] (`Dot2`).
///
/// # Example
///
/// ```rust
/// use math_scalars::CompensatedSum;
///
/// let mut acc = CompensatedSum::<f64>::new();
/// acc.push(1.0e16);
/// acc.push(1.0);
/// acc.push(-1.0e16);
/// assert!((acc.total() - 1.0).abs() < 1e-12);
/// ```
pub mod accumulators;
/// `#![no_std]` Cartesian grid boundary descriptor [`GridBoundary`] and spacing helpers.
pub mod boundary;
/// `Complex<T>` implementations of [`RefOps`], [`Scalar`], [`Ring`], [`Field`], and [`ComplexField`].
pub mod complex;
/// `#![no_std]` CSR slice validation, degree reduction, and optional `alloc` edge-coalescing builders.
pub mod csr;
mod csr_views;
/// `alloc`-gated owned dynamic dense containers [`DenseMatrix`] and [`DenseVector`].
#[cfg(feature = "alloc")]
pub mod dense;
/// Forward-mode dual number [`Dual`] for exact first-order automatic differentiation.
///
/// # Example
///
/// ```rust
/// use math_scalars::Dual;
///
/// let x = Dual::variable(3.0_f64);
/// let y = x * x + Dual::constant(2.0) * x;
/// assert!((y.re - 15.0).abs() < 1e-12);
/// assert!((y.eps - 8.0).abs() < 1e-12);
/// ```
pub mod dual;
/// Stack-allocated `#![no_std]` [`ScalarError`] diagnostics.
pub mod error;
/// `#![no_std]` stack-allocated 2D/3D/4D geometry primitives ([`Vec2`], [`Vec3`], [`Vec4`], [`Point2`], [`Point3`], [`Mat2`], [`Mat3`], [`Mat4`], [`Quat`]).
pub mod geometry;
/// `0`-ULP `libm`-backed IEEE-754 kernels (`f32`, `f64`) and primitive integer [`Ring`] impls.
pub mod ieee;
/// Stack-allocated `#![no_std]` [`LinalgError`], [`LinearAlgebraError`], and [`mat_idx`].
pub mod linalg_error;
/// Stack-allocated online [`WeightedMoments`] (West & Chan weighted mean, variance, covariance).
///
/// # Example
///
/// ```rust
/// use math_scalars::WeightedMoments;
///
/// let mut m = WeightedMoments::<f64>::new();
/// m.push(1.0, 2.0, 1.0);
/// m.push(3.0, 6.0, 1.0);
/// assert_eq!(m.count(), 2);
/// assert!((m.weight_sum() - 2.0).abs() < 1e-12);
/// ```
pub mod moments;
/// Zero-copy 2D `(x, y)` coordinate series traits [`Sample2D`] and [`PointSeries`].
pub mod series;
/// Unified [`RefOps`], [`Scalar`], [`Ring`], [`Field`], [`ComplexField`], and [`RealField`] traits.
pub mod traits;
/// `#![no_std]` typed 2D coordinates ([`RowCol`], [`GridXY`]) and zero-copy views ([`MatrixView`], [`MatrixViewMut`], [`Grid2DView`], [`Grid2DViewMut`]).
pub mod views_2d;
/// Caller-owned [`ScalarWorkspace`], [`SolverWorkspace`], [`StepSize`], [`GridIndex`], [`Dimension`], and indexers.
///
/// # Example
///
/// ```rust
/// use math_scalars::{AlignedBytes, ByteArena};
///
/// let mut buf = AlignedBytes::<64>::zeroed();
/// let mut arena = ByteArena::new(buf.as_mut_slice());
/// let xs = arena.alloc_slice::<f64>(4).expect("f64 slice");
/// assert_eq!(xs.len(), 4);
/// ```
pub mod workspace;

pub use accumulators::{CompensatedDot, CompensatedSum};
pub use boundary::{GridBoundary, symmetric_neumann_axis_neighbors, validate_grid_spacing_2d};
pub use complex::{Complex, Complex32, Complex64};
pub use csr::{
    CsrError, CsrStructureView, CsrView, csr_count_undirected_edges, csr_mean_active_degree,
    csr_prefix_sum_and_cursors, validate_csr_slices, validate_csr_structure,
};
#[cfg(feature = "alloc")]
pub use csr::{CsrGraph, build_undirected_csr_last_wins, coalesce_directed_csr_sum};
#[cfg(feature = "alloc")]
pub use dense::{DenseMatrix, DenseVector};
pub use dual::Dual;
pub use error::ScalarError;
pub use geometry::{
    Mat2, Mat3, Mat4, Point2, Point3, Quat, StaticMat, StaticVec, Vec2, Vec3, Vec4,
};
pub use ieee::{hypot_f32, hypot_f64, sqrt_f32, sqrt_f64};
pub use linalg_error::{LinalgError, LinearAlgebraError, mat_idx};
pub use moments::WeightedMoments;
pub use series::{PointSeries, Sample2D};
pub use traits::{ComplexField, Field, RealField, RefOps, Ring, Scalar};
pub use views_2d::{Grid2DView, Grid2DViewMut, GridXY, MatrixView, MatrixViewMut, RowCol};
#[cfg(feature = "alloc")]
pub use workspace::OwnedByteArena;
pub use workspace::{
    AlignedBytes, ArenaCheckpoint, ArenaError, ArenaLayout, ByteArena, ByteCursor, Dimension,
    GridIndex, ScalarWorkspace, SolverWorkspace, StepSize, flatten_2d_index, flatten_3d_index,
};

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_grid_csr;
