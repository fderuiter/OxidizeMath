#![no_std]
#![cfg_attr(any(), verified(opt_out = "no_std_engine"))]
#![doc = include_str!("../README.md")]
// [cite:engine_linalg]
// [cite:advanced_linear_algebra]

#[cfg(feature = "alloc")]
extern crate alloc;

/// Cholesky ($LL^T$) factorization and SPD linear system solvers.
///
/// # Example
///
/// ```rust
/// use engine_linalg::{cholesky_factor, cholesky_solve_factored};
///
/// let a = [4.0_f64, 2.0, 2.0, 5.0];
/// let mut l = [0.0_f64; 4];
/// cholesky_factor(&a, &mut l, 2).expect("SPD Cholesky factor");
/// let b = [6.0_f64, 7.0];
/// let mut x = [0.0_f64; 2];
/// cholesky_solve_factored(&l, &b, &mut x, 2).expect("Cholesky solve");
/// assert!((x[0] - 1.0).abs() < 1e-12);
/// assert!((x[1] - 1.0).abs() < 1e-12);
/// ```
pub mod cholesky;
#[cfg(feature = "alloc")]
pub mod dense_ops;
pub mod eigen_hermitian;
pub mod krylov;
/// Partial-pivoting LU factorization, determinant, solve, and inverse routines.
///
/// # Example
///
/// ```rust
/// use engine_linalg::{lu_determinant, lu_factor_in_place, lu_solve_factored};
///
/// let mut lu = [2.0_f64, 1.0, 5.0, 3.0];
/// let mut pivots = [0_usize; 2];
/// let parity = lu_factor_in_place(&mut lu, 2, &mut pivots, 1e-12).expect("LU factor");
/// let det = lu_determinant(&lu, 2, parity).expect("determinant");
/// assert!((det - 1.0).abs() < 1e-12);
/// let mut x = [0.0_f64; 2];
/// lu_solve_factored(&lu, 2, &pivots, &[3.0, 8.0], &mut x).expect("LU solve");
/// assert!((x[0] - 1.0).abs() < 1e-12);
/// assert!((x[1] - 1.0).abs() < 1e-12);
/// ```
pub mod lu;
#[cfg(feature = "nalgebra")]
pub use nalgebra;
#[cfg(feature = "nalgebra")]
pub mod nalgebra_interop;
#[cfg(feature = "nalgebra")]
pub mod nalgebra_ops;
/// Matrix norms (`norm_l1`, `norm_linf`, `norm_frobenius`, `norm_spectral`) and condition numbers.
///
/// # Example
///
/// ```rust
/// use engine_linalg::{norm_frobenius, norm_l1, norm_linf};
///
/// let a = [3.0_f64, 0.0, 0.0, 4.0];
/// assert!((norm_frobenius(&a, 2, 2).expect("frobenius") - 5.0).abs() < 1e-12);
/// assert!((norm_l1(&a, 2, 2).expect("l1") - 4.0).abs() < 1e-12);
/// assert!((norm_linf(&a, 2, 2).expect("linf") - 4.0).abs() < 1e-12);
/// ```
pub mod norms;
pub mod qr;
pub mod qz;
mod qz_reorder;
mod qz_steps;
pub mod scalar;
pub mod schur;
mod schur_francis;
pub mod sparse;
pub mod svd_bidiag;
pub mod svd_jacobi;
pub mod svd_ops;
pub mod tikhonov;
pub mod types;

pub use cholesky::{
    cholesky_factor, cholesky_semidefinite, cholesky_semidefinite_workspace_len, cholesky_solve,
    cholesky_solve_factored, cholesky_workspace_len,
};
#[cfg(feature = "alloc")]
pub use dense_ops::{
    cholesky_factor_dense, cholesky_solve_dense, least_squares_dense, lu_determinant_dense,
    lu_inverse_dense, pseudoinverse_dense, real_eigenvalues_dense, solve_linear_system_dense,
    svd_dense, symmetric_eigen_dense, tikhonov_solve_dense,
};
pub use eigen_hermitian::{hermitian_eigen_jacobi, hermitian_eigen_workspace_len};
pub use krylov::{KrylovReport, cg_solve, cg_workspace_len, gmres_solve, gmres_workspace_len};
pub use lu::{
    lu_determinant, lu_factor_in_place, lu_inverse, lu_inverse_workspace_len, lu_solve,
    lu_solve_factored, lu_solve_transpose_factored, lu_workspace_len,
};
#[cfg(feature = "alloc")]
pub use math_scalars::{DenseMatrix, DenseVector};
pub use math_scalars::{Grid2DView, Grid2DViewMut, GridXY, MatrixView, MatrixViewMut, RowCol};
pub use math_scalars::{
    Mat2, Mat3, Mat4, Point2, Point3, Quat, StaticMat, StaticVec, Vec2, Vec3, Vec4,
};
pub use norms::{
    cond_l1, cond_l1_workspace_len, cond_spectral, norm_frobenius, norm_l1, norm_linf,
    norm_spectral, spectral_workspace_len,
};
pub use qr::{
    StreamingQr, qr_apply_qt, qr_factor_pivoted, qr_factor_workspace_len,
    qr_least_squares_workspace_len, qr_solve_least_squares, qr_solve_r_pivoted,
    qr_solve_rt_permuted,
};
pub use qz::{
    GeneralizedEigenvalue, extract_qz_eigenvalues, qz_reorder_by, qz_reorder_stable,
    qz_reorder_workspace_len, qz_schur, qz_schur_workspace_len,
};
pub use scalar::{
    Complex, Complex32, Complex64, ComplexField, RealField, Scalar, hypot_f32, hypot_f64, sqrt_f32,
    sqrt_f64,
};
pub use schur::{
    real_eigenvalues_francis, real_eigenvalues_workspace_len, real_schur_francis,
    real_schur_workspace_len,
};
pub use sparse::CsrMatrixView;
pub use svd_bidiag::{svd_bidiagonal, svd_bidiagonal_workspace_len};
pub use svd_jacobi::{
    svd_jacobi, svd_jacobi_workspace_len, symmetric_eigen_jacobi, symmetric_eigen_workspace_len,
};
pub use svd_ops::{
    qr_or_svd_solve, qr_or_svd_workspace_len, svd_effective_rank, svd_low_rank_approx,
    svd_ops_workspace_len, svd_pseudoinverse, svd_solve_least_squares,
};
pub use tikhonov::{
    DampingStyle, damped_normal_workspace_len, solve_damped_normal, tikhonov_solve,
    tikhonov_workspace_len,
};
#[cfg(feature = "alloc")]
pub use types::OwnedByteArena;
pub use types::{
    ArenaCheckpoint, ArenaError, ByteArena, ByteCursor, DenseView, LinalgError, LinalgWorkspace,
    LinearAlgebraError, SolverWorkspace, add_scaled_vec_array, check_all_finite, identity_array,
    identity_plus_scaled_array, mat_idx, mat_mul, mat_mul_array, mat_mul_transpose_right,
    mat_mul_transpose_right_array, mat_vec_mul,
};

#[cfg(test)]
mod serde_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_conditioning;
#[cfg(test)]
mod tests_dense_ops;
#[cfg(test)]
mod tests_eigen_schur;
#[cfg(test)]
mod tests_qz;
