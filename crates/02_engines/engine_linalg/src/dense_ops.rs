#![cfg_attr(any(), verified(opt_out = "no_std_engine"))]
// [cite:engine_linalg]
// [cite:advanced_linear_algebra]
//! Owned-container (`DenseMatrix` / `DenseVector`) high-level linear algebra wrappers over
//! `#![no_std]` [`crate`] slice solvers.

use crate::cholesky::{cholesky_factor, cholesky_solve, cholesky_workspace_len};
use crate::lu::{
    lu_determinant, lu_factor_in_place, lu_inverse, lu_inverse_workspace_len, lu_solve,
    lu_workspace_len,
};
use crate::scalar::{Complex, Scalar};
use crate::schur::{real_eigenvalues_francis, real_eigenvalues_workspace_len};
use crate::svd_bidiag::{svd_bidiagonal, svd_bidiagonal_workspace_len};
use crate::svd_jacobi::{symmetric_eigen_jacobi, symmetric_eigen_workspace_len};
use crate::svd_ops::{
    qr_or_svd_solve, qr_or_svd_workspace_len, svd_ops_workspace_len, svd_pseudoinverse,
};
use crate::tikhonov::{tikhonov_solve, tikhonov_workspace_len};
use crate::types::{LinalgError, LinalgWorkspace};
use alloc::vec;
use alloc::vec::Vec;
use math_scalars::{DenseMatrix, DenseVector};

/// Solves $A x = b$ for square $A$ using partial-pivoting LU factorization.
///
/// Reference: Higham (2002), DOI: 10.1137/1.9780898718027;
/// [`docs/math_specs/engine_linalg.md`](../../../../docs/math_specs/engine_linalg.md). `[cite:engine_linalg]`
///
/// # Stability
/// Partial row pivoting bounds $|L_{ij}| \le 1$ and rejects singular pivots within componentwise
/// elimination roundoff noise $O(n\,\varepsilon_{\text{mach}}\sum_{p < k}|L_{ip}||U_{pk}|)$.
///
/// # Domain of Validity
/// Requires square finite nonsingular `a` (`n x n`) and finite `b` of length `n`.
pub fn solve_linear_system_dense<T: Scalar>(
    a: &DenseMatrix<T>,
    b: &DenseVector<T>,
) -> Result<DenseVector<T>, LinalgError> {
    let n = a.nrows();
    if a.ncols() != n || b.len() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    let mut x = vec![T::ZERO; n];
    let mut pivots = vec![0_usize; n];
    let mut scratch = vec![T::ZERO; lu_workspace_len(n)];
    let mut ws = LinalgWorkspace::new(&mut scratch);
    lu_solve(a.as_slice(), b.as_slice(), &mut x, n, &mut pivots, &mut ws)?;
    Ok(DenseVector::from_vec(x))
}

/// Computes the matrix inverse $A^{-1}$ via partial-pivoting LU factorization.
/// `[cite:engine_linalg]`
pub fn lu_inverse_dense<T: Scalar>(a: &DenseMatrix<T>) -> Result<DenseMatrix<T>, LinalgError> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    let mut inv = vec![T::ZERO; n.saturating_mul(n)];
    let mut pivots = vec![0_usize; n];
    let mut scratch = vec![T::ZERO; lu_inverse_workspace_len(n)];
    let mut ws = LinalgWorkspace::new(&mut scratch);
    lu_inverse(a.as_slice(), &mut inv, n, &mut pivots, &mut ws)?;
    DenseMatrix::try_from_row_vec(n, n, inv)
}

/// Computes $\det(A)$ via partial-pivoting LU factorization.
/// `[cite:engine_linalg]`
pub fn lu_determinant_dense<T: Scalar>(a: &DenseMatrix<T>) -> Result<T, LinalgError> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    let mut lu = a.as_slice().to_vec();
    let mut pivots = vec![0_usize; n];
    let parity = match lu_factor_in_place(&mut lu, n, &mut pivots, T::ZERO) {
        Ok(parity) => parity,
        Err(LinalgError::SingularMatrix) => return Ok(T::ZERO),
        Err(err) => return Err(err),
    };
    lu_determinant(&lu, n, parity)
}

/// Computes the lower-triangular Cholesky factor $L$ such that $A = L L^T$.
/// `[cite:engine_linalg]`
pub fn cholesky_factor_dense<T: Scalar>(a: &DenseMatrix<T>) -> Result<DenseMatrix<T>, LinalgError> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    let mut l = vec![T::ZERO; n.saturating_mul(n)];
    cholesky_factor(a.as_slice(), &mut l, n)?;
    DenseMatrix::try_from_row_vec(n, n, l)
}

/// Solves a symmetric positive-definite system $A x = b$ via Cholesky factorization.
///
/// Reference: Golub & Van Loan (2013), *Matrix Computations*, DOI: 10.56021/9781421407944;
/// [`docs/math_specs/engine_linalg.md`](../../../../docs/math_specs/engine_linalg.md). `[cite:engine_linalg]`
///
/// # Stability
/// Backward-stable with normwise backward error $\|\Delta A\|_2 / \|A\|_2 = O(n\,\varepsilon_{\text{mach}})$
/// and zero pivot growth on symmetric positive-definite matrices.
///
/// # Domain of Validity
/// Requires square finite symmetric positive-definite `a` (`n x n`) and finite `b` of length `n`.
pub fn cholesky_solve_dense<T: Scalar>(
    a: &DenseMatrix<T>,
    b: &DenseVector<T>,
) -> Result<DenseVector<T>, LinalgError> {
    let n = a.nrows();
    if a.ncols() != n || b.len() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    let mut x = vec![T::ZERO; n];
    let mut scratch = vec![T::ZERO; cholesky_workspace_len(n)];
    let mut ws = LinalgWorkspace::new(&mut scratch);
    cholesky_solve(a.as_slice(), b.as_slice(), &mut x, n, &mut ws)?;
    Ok(DenseVector::from_vec(x))
}

/// Computes eigenvalues and orthonormal column eigenvectors of symmetric $A$ via cyclic Jacobi.
/// `[cite:advanced_linear_algebra]`
pub fn symmetric_eigen_dense<T: Scalar>(
    a: &DenseMatrix<T>,
) -> Result<(DenseVector<T>, DenseMatrix<T>), LinalgError> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    let mut eigvals = vec![T::ZERO; n];
    let mut eigvecs = vec![T::ZERO; n.saturating_mul(n)];
    let mut scratch = vec![T::ZERO; symmetric_eigen_workspace_len(n)];
    let mut ws = LinalgWorkspace::new(&mut scratch);
    let max_sweeps = 100usize.max(10usize.saturating_mul(n));
    symmetric_eigen_jacobi(
        a.as_slice(),
        n,
        &mut eigvals,
        &mut eigvecs,
        max_sweeps,
        &mut ws,
    )?;
    Ok((
        DenseVector::from_vec(eigvals),
        DenseMatrix::try_from_row_vec(n, n, eigvecs)?,
    ))
}

/// Computes all complex eigenvalues of a real square matrix $A$ via Francis QR iteration.
/// `[cite:advanced_linear_algebra]`
pub fn real_eigenvalues_dense<T: Scalar>(
    a: &DenseMatrix<T>,
) -> Result<Vec<Complex<T>>, LinalgError> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    let mut eigvals = vec![Complex::new(T::ZERO, T::ZERO); n];
    let mut scratch = vec![T::ZERO; real_eigenvalues_workspace_len(n)];
    let mut ws = LinalgWorkspace::new(&mut scratch);
    real_eigenvalues_francis(a.as_slice(), n, &mut eigvals, &mut ws)?;
    Ok(eigvals)
}

/// Thin SVD factors `(U, singular_values, V^T)` returned by [`svd_dense`].
pub type DenseSvd<T> = (DenseMatrix<T>, DenseVector<T>, DenseMatrix<T>);

/// Computes thin SVD $A = U \operatorname{diag}(s) V^T$ via Golub-Kahan bidiagonalization.
/// `[cite:advanced_linear_algebra]`
pub fn svd_dense<T: Scalar>(a: &DenseMatrix<T>) -> Result<DenseSvd<T>, LinalgError> {
    let m = a.nrows();
    let n = a.ncols();
    let k = m.min(n);
    let mut u = vec![T::ZERO; m.saturating_mul(k)];
    let mut s = vec![T::ZERO; k];
    let mut vt = vec![T::ZERO; k.saturating_mul(n)];
    let mut scratch = vec![T::ZERO; svd_bidiagonal_workspace_len(m, n)];
    let mut ws = LinalgWorkspace::new(&mut scratch);
    svd_bidiagonal(a.as_slice(), m, n, &mut u, &mut s, &mut vt, &mut ws)?;
    Ok((
        DenseMatrix::try_from_row_vec(m, k, u)?,
        DenseVector::from_vec(s),
        DenseMatrix::try_from_row_vec(k, n, vt)?,
    ))
}

/// Computes the Moore-Penrose pseudoinverse $A^+$ with singular-value cutoff `epsilon`.
/// `[cite:advanced_linear_algebra]`
pub fn pseudoinverse_dense<T: Scalar>(
    a: &DenseMatrix<T>,
    epsilon: T,
) -> Result<DenseMatrix<T>, LinalgError> {
    let m = a.nrows();
    let n = a.ncols();
    let mut pinv = vec![T::ZERO; n.saturating_mul(m)];
    let mut scratch = vec![T::ZERO; svd_ops_workspace_len(m, n)];
    let mut ws = LinalgWorkspace::new(&mut scratch);
    svd_pseudoinverse(a.as_slice(), m, n, epsilon, &mut pinv, &mut ws)?;
    DenseMatrix::try_from_row_vec(n, m, pinv)
}

/// Solves least-squares $\min_x \|A x - b\|_2$ via pivoted QR with SVD fallback.
/// `[cite:advanced_linear_algebra]`
pub fn least_squares_dense<T: Scalar>(
    a: &DenseMatrix<T>,
    b: &DenseVector<T>,
) -> Result<DenseVector<T>, LinalgError> {
    let m = a.nrows();
    let n = a.ncols();
    if b.len() != m {
        return Err(LinalgError::DimensionMismatch);
    }
    let mut x = vec![T::ZERO; n];
    let mut scratch = vec![T::ZERO; qr_or_svd_workspace_len(m, n)];
    let mut ws = LinalgWorkspace::new(&mut scratch);
    let mut col_perm = vec![0_usize; n];
    qr_or_svd_solve(
        a.as_slice(),
        m,
        n,
        b.as_slice(),
        &mut x,
        &mut col_perm,
        &mut ws,
    )?;
    Ok(DenseVector::from_vec(x))
}

/// Solves Tikhonov ridge regression $\min_x \|A x - b\|_2^2 + \lambda^2 \|x\|_2^2$.
///
/// Reference: Golub, Hansen, & O'Leary (1999), DOI: 10.1137/S0895479897326432;
/// [`docs/math_specs/engine_linalg.md`](../../../../docs/math_specs/engine_linalg.md). `[cite:advanced_linear_algebra]`
///
/// # Stability
/// Spectral filter weights $\sigma_i / (\sigma_i^2 + \lambda^2)$ are bounded by $1 / (2\lambda)$ for
/// $\lambda > 0$ and truncate $\sigma_i \le \max(m,n)\varepsilon_{\text{mach}}\sigma_1$ when $\lambda = 0$.
///
/// # Domain of Validity
/// Requires finite `a` (`m x n`), finite `b` of length `m`, and finite regularization `lambda >= 0`.
pub fn tikhonov_solve_dense<T: Scalar>(
    a: &DenseMatrix<T>,
    b: &DenseVector<T>,
    lambda: T,
) -> Result<DenseVector<T>, LinalgError> {
    let m = a.nrows();
    let n = a.ncols();
    if b.len() != m {
        return Err(LinalgError::DimensionMismatch);
    }
    let mut x = vec![T::ZERO; n];
    let mut scratch = vec![T::ZERO; tikhonov_workspace_len(m, n)];
    let mut ws = LinalgWorkspace::new(&mut scratch);
    tikhonov_solve(a.as_slice(), m, n, b.as_slice(), lambda, &mut x, &mut ws)?;
    Ok(DenseVector::from_vec(x))
}
