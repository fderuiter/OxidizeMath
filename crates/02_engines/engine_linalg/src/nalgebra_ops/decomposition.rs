//! # Matrix Decomposition
//!
//! Factorizing matrices into products of simpler matrices is fundamental for computation and theoretical analysis.
//!
//! ## LU Decomposition (Gaussian Elimination)
//! *   Any square matrix $A$ can be factored into a lower triangular matrix $L$ and an upper triangular matrix $U$:
//!     $$A = LU$$
//! *   **L (Lower):** Contains the multipliers used during Gaussian elimination, with $1$s on the diagonal.
//! *   **U (Upper):** The echelon form resulting from elimination; its diagonal entries are the **pivots**.
//! *   **Application:** This allows solving systems $Ax = b$ efficiently by splitting the problem into two triangular systems: $Lc = b$ (forward substitution) and $Ux = c$ (back substitution).
//!
//! ## Singular Value Decomposition (SVD)
//! *   Any $m \times n$ matrix $A$ can be factored into:
//!     $$A = U \Sigma V^T$$
//! *   **Rank:** The number of non-zero singular values equals the **rank** of the matrix.
//! *   **Application:** SVD is used for least squares estimation, low-rank Eckart-Young approximation, and determining the effective rank of a matrix.
// [cite:engine_linalg]
// [cite:advanced_linear_algebra]

use super::numerical::{LinearAlgebraError, workspace::copy_dmatrix_to_row_major_slice};
use crate::{
    LinalgError, SolverWorkspace, mat_idx, svd_effective_rank, svd_low_rank_approx,
    svd_ops_workspace_len,
};
use math_memory::{ArenaLayout, OwnedByteArena};
use nalgebra::DMatrix;

const DEFAULT_EFFECTIVE_RANK_TOL: f64 = 1e-12;

/// Returns conservative byte capacity required by [`effective_rank_with_workspace`] and [`try_low_rank_approximation_with_workspace`].
#[must_use]
pub fn svd_decomposition_workspace_bytes(nrows: usize, ncols: usize) -> usize {
    let mn = nrows.saturating_mul(ncols);
    let mut layout = ArenaLayout::new();
    let _ = layout.reserve::<f64>(
        mn.saturating_mul(2)
            .saturating_add(svd_ops_workspace_len(nrows, ncols)),
    );
    layout.padded_bytes_for_unaligned()
}

/// Computes the effective rank of `matrix` using caller-supplied `workspace` (`0` heap allocations).
pub fn effective_rank_with_workspace(
    matrix: &DMatrix<f64>,
    tolerance: Option<f64>,
    workspace: &mut (impl SolverWorkspace + ?Sized),
) -> Result<usize, LinearAlgebraError> {
    let tol = tolerance.unwrap_or(DEFAULT_EFFECTIVE_RANK_TOL);
    let (m, n) = matrix.shape();
    let mut cur = workspace.cursor();
    let a_row = cur.alloc_slice::<f64>(m * n).map_err(LinalgError::from)?;
    copy_dmatrix_to_row_major_slice(matrix, a_row);
    let mut sub = cur.into_arena();
    Ok(svd_effective_rank(a_row, m, n, tol, &mut sub)?)
}

/// Computes the effective rank of a matrix using [`crate`] Singular Value Decomposition (SVD).
///
/// # Examples
///
/// ```
/// use engine_linalg::nalgebra_ops::decomposition::effective_rank;
/// use nalgebra::{DMatrix, DVector};
///
/// let diag = DMatrix::from_diagonal(&DVector::from_row_slice(&[1.0, 0.00000000001, 3.0]));
/// assert_eq!(effective_rank(&diag, Some(1e-5)), 2);
/// ```
pub fn effective_rank(matrix: &DMatrix<f64>, tolerance: Option<f64>) -> usize {
    let (m, n) = matrix.shape();
    let mut ws = OwnedByteArena::with_capacity(svd_decomposition_workspace_bytes(m, n));
    effective_rank_with_workspace(matrix, tolerance, &mut ws).unwrap_or(0)
}

/// Computes rank-`k` Eckart-Young SVD approximation into `out_approx` (`nrows x ncols`) using `workspace` (`0` heap allocations).
pub fn try_low_rank_approximation_with_workspace(
    matrix: &DMatrix<f64>,
    k: usize,
    out_approx: &mut DMatrix<f64>,
    workspace: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), LinearAlgebraError> {
    let (m, n) = matrix.shape();
    if out_approx.shape() != (m, n) {
        return Err(LinearAlgebraError::DimensionMismatch);
    }
    let mut cur = workspace.cursor();
    let a_row = cur.alloc_slice::<f64>(m * n).map_err(LinalgError::from)?;
    copy_dmatrix_to_row_major_slice(matrix, a_row);
    let approx_row = cur.alloc_slice::<f64>(m * n).map_err(LinalgError::from)?;
    let mut sub = cur.into_arena();
    svd_low_rank_approx(a_row, m, n, k, approx_row, &mut sub)?;
    for r in 0..m {
        for c in 0..n {
            out_approx[(r, c)] = approx_row[mat_idx(r, c, n)];
        }
    }
    Ok(())
}

/// Checked Eckart-Young rank-`k` SVD matrix approximation returning [`LinearAlgebraError`] on `NaN` or non-convergence.
pub fn try_low_rank_approximation(
    matrix: &DMatrix<f64>,
    k: usize,
) -> Result<DMatrix<f64>, LinearAlgebraError> {
    let (m, n) = matrix.shape();
    let mut out_approx = DMatrix::zeros(m, n);
    let mut ws = OwnedByteArena::with_capacity(svd_decomposition_workspace_bytes(m, n));
    try_low_rank_approximation_with_workspace(matrix, k, &mut out_approx, &mut ws)?;
    Ok(out_approx)
}

/// Computes a rank-`k` SVD approximation of `matrix` without panicking; prefer [`try_low_rank_approximation`] for checked error handling.
pub fn low_rank_approximation(matrix: &DMatrix<f64>, k: usize) -> DMatrix<f64> {
    try_low_rank_approximation(matrix, k)
        .unwrap_or_else(|_| DMatrix::zeros(matrix.nrows(), matrix.ncols()))
}

/// Output of a generalized real Schur (`QZ`) decomposition $A = Q S Z^T$, $B = Q T Z^T$.
#[derive(Debug, Clone)]
pub struct QzSchurResult {
    /// Quasi-upper-triangular factor $S$.
    pub s: DMatrix<f64>,
    /// Upper-triangular factor $T$.
    pub t: DMatrix<f64>,
    /// Left orthogonal factor $Q$.
    pub q: DMatrix<f64>,
    /// Right orthogonal factor $Z$.
    pub z: DMatrix<f64>,
    /// Generalized eigenvalues $(\alpha_i, \beta_i)$ with $\lambda_i = \alpha_i / \beta_i$.
    pub eigenvalues: alloc::vec::Vec<crate::GeneralizedEigenvalue<f64>>,
    /// Count of stable eigenvalues ($|\lambda| \le 1 + \mathrm{tol}$) when reordered.
    pub n_stable: usize,
}

/// Returns conservative byte capacity required by [`qz_schur_with_workspace`] for an `n x n` pencil.
#[must_use]
pub fn qz_decomposition_workspace_bytes(n: usize) -> usize {
    let nn = n.saturating_mul(n);
    let mut layout = ArenaLayout::new();
    let _ = layout.reserve::<f64>(
        nn.saturating_mul(6)
            .saturating_add(crate::qz_schur_workspace_len(n)),
    );
    layout.padded_bytes_for_unaligned()
}

fn copy_row_major_to_dmatrix(src: &[f64], out: &mut DMatrix<f64>) {
    let (m, n) = out.shape();
    for r in 0..m {
        for c in 0..n {
            out[(r, c)] = src[mat_idx(r, c, n)];
        }
    }
}

/// Computes the generalized real Schur (`QZ`) decomposition of `(a, b)` into caller-owned matrices
/// using `workspace`, optionally reordering discrete-time stable eigenvalues ($|\lambda| \le 1 + \mathrm{tol}$)
/// into the top-left block.
#[allow(clippy::too_many_arguments)]
pub fn qz_schur_with_workspace(
    a: &DMatrix<f64>,
    b: &DMatrix<f64>,
    s_out: &mut DMatrix<f64>,
    t_out: &mut DMatrix<f64>,
    q_out: &mut DMatrix<f64>,
    z_out: &mut DMatrix<f64>,
    eigvals: &mut [crate::GeneralizedEigenvalue<f64>],
    reorder_stable_tol: Option<f64>,
    workspace: &mut (impl SolverWorkspace + ?Sized),
) -> Result<usize, LinearAlgebraError> {
    let n = a.nrows();
    if a.ncols() != n
        || b.shape() != (n, n)
        || s_out.shape() != (n, n)
        || t_out.shape() != (n, n)
        || q_out.shape() != (n, n)
        || z_out.shape() != (n, n)
        || eigvals.len() != n
    {
        return Err(LinearAlgebraError::DimensionMismatch);
    }
    let nn = n * n;
    let mut cur = workspace.cursor();
    let a_row = cur.alloc_slice::<f64>(nn).map_err(LinalgError::from)?;
    let b_row = cur.alloc_slice::<f64>(nn).map_err(LinalgError::from)?;
    let s_row = cur.alloc_slice::<f64>(nn).map_err(LinalgError::from)?;
    let t_row = cur.alloc_slice::<f64>(nn).map_err(LinalgError::from)?;
    let q_row = cur.alloc_slice::<f64>(nn).map_err(LinalgError::from)?;
    let z_row = cur.alloc_slice::<f64>(nn).map_err(LinalgError::from)?;
    copy_dmatrix_to_row_major_slice(a, a_row);
    copy_dmatrix_to_row_major_slice(b, b_row);
    let mut sub = cur.into_arena();
    crate::qz_schur(
        a_row,
        b_row,
        n,
        s_row,
        t_row,
        Some(q_row),
        Some(z_row),
        eigvals,
        &mut sub,
    )?;
    let n_stable = if let Some(tol) = reorder_stable_tol {
        crate::qz_reorder_stable(
            s_row,
            t_row,
            Some(q_row),
            Some(z_row),
            n,
            tol,
            eigvals,
            &mut sub,
        )?
    } else {
        0
    };
    copy_row_major_to_dmatrix(s_row, s_out);
    copy_row_major_to_dmatrix(t_row, t_out);
    copy_row_major_to_dmatrix(q_row, q_out);
    copy_row_major_to_dmatrix(z_row, z_out);
    Ok(n_stable)
}

/// Convenience wrapper computing the generalized real Schur (`QZ`) decomposition of `(a, b)`,
/// optionally reordering stable eigenvalues ($|\lambda| \le 1 + \mathrm{tol}$) to the top-left.
pub fn qz_schur(
    a: &DMatrix<f64>,
    b: &DMatrix<f64>,
    reorder_stable_tol: Option<f64>,
) -> Result<QzSchurResult, LinearAlgebraError> {
    let n = a.nrows();
    let mut s = DMatrix::zeros(n, n);
    let mut t = DMatrix::zeros(n, n);
    let mut q = DMatrix::zeros(n, n);
    let mut z = DMatrix::zeros(n, n);
    let mut eigenvalues = alloc::vec![
        crate::GeneralizedEigenvalue {
            alpha_re: 0.0,
            alpha_im: 0.0,
            beta: 1.0,
        };
        n
    ];
    let mut ws = OwnedByteArena::with_capacity(qz_decomposition_workspace_bytes(n));
    let n_stable = qz_schur_with_workspace(
        a,
        b,
        &mut s,
        &mut t,
        &mut q,
        &mut z,
        &mut eigenvalues,
        reorder_stable_tol,
        &mut ws,
    )?;
    Ok(QzSchurResult {
        s,
        t,
        q,
        z,
        eigenvalues,
        n_stable,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DMatrix;

    #[test]
    fn test_effective_rank() {
        let m = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(effective_rank(&m, None), 1);

        let m2 = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
        assert_eq!(effective_rank(&m2, None), 2);
    }

    #[test]
    fn test_low_rank_approx_and_checked_nan_rejection() {
        let m = DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 1.0]);
        let approx = try_low_rank_approximation(&m, 1).unwrap();
        let diff = &m - &approx;
        assert!((diff.norm() - 1.0).abs() < 1e-5);
        assert_eq!(low_rank_approximation(&m, 1), approx);

        let bad = DMatrix::from_row_slice(2, 2, &[1.0, f64::NAN, 0.0, 2.0]);
        assert!(try_low_rank_approximation(&bad, 1).is_err());

        let mut out_approx = DMatrix::zeros(2, 2);
        let mut ws = OwnedByteArena::with_capacity(svd_decomposition_workspace_bytes(2, 2));
        let (rank, _) = verified_engine::engine::VerifiedEngine::run_verified(|| {
            let r = effective_rank_with_workspace(&m, Some(1e-8), &mut ws).unwrap();
            try_low_rank_approximation_with_workspace(&m, 1, &mut out_approx, &mut ws).unwrap();
            r
        });
        assert_eq!(rank, 2);
        assert_eq!(out_approx, approx);
    }
}
