//! Zero-allocation row-major Cholesky factorization and triangular solve for Kelly portfolios,
//! delegating to [`engine_linalg::cholesky_factor`] and [`engine_linalg::cholesky_solve_factored`].

use crate::error::KellyError;
use engine_linalg::nalgebra::DMatrix;
use engine_linalg::{cholesky_factor, cholesky_solve_factored};
use math_scalars::mat_idx;

pub(super) const CHOL_PIVOT_TOL: f64 = 1e-12;

/// Computes in-place lower-triangular Cholesky factor `L` into row-major `chol_flat[..n*n]`.
#[verified_engine::verified]
pub(crate) fn cholesky_into_flat(
    covariance: &DMatrix<f64>,
    n: usize,
    sym_flat: &mut [f64],
    chol_flat: &mut [f64],
) -> Result<(), KellyError> {
    let nn = n * n;
    debug_assert!(sym_flat.len() >= nn && chol_flat.len() >= nn);
    for i in 0..n {
        sym_flat[mat_idx(i, i, n)] = covariance[(i, i)];
        for j in (i + 1)..n {
            let avg = 0.5 * (covariance[(i, j)] + covariance[(j, i)]);
            sym_flat[mat_idx(i, j, n)] = avg;
            sym_flat[mat_idx(j, i, n)] = avg;
        }
    }
    cholesky_factor(&sym_flat[..nn], &mut chol_flat[..nn], n)
        .map_err(|_| KellyError::NotPositiveDefinite)?;
    for i in 0..n {
        let diag = chol_flat[mat_idx(i, i, n)];
        if !diag.is_finite() || diag <= CHOL_PIVOT_TOL {
            return Err(KellyError::NotPositiveDefinite);
        }
    }
    debug_assert!(chol_flat[..nn].iter().all(|v| v.is_finite()));
    Ok(())
}

/// Solves `(L * L^T) * out = rhs` in-place from a row-major lower-triangular Cholesky factor `L`.
#[verified_engine::verified]
pub(super) fn cholesky_solve_flat(
    chol_flat: &[f64],
    rhs: &[f64],
    out: &mut [f64],
    n: usize,
) -> Result<(), KellyError> {
    debug_assert!(chol_flat.len() >= n * n && rhs.len() >= n && out.len() >= n);
    for i in 0..n {
        let diag = chol_flat[mat_idx(i, i, n)];
        if !diag.is_finite() || diag <= CHOL_PIVOT_TOL {
            return Err(KellyError::NotPositiveDefinite);
        }
    }
    cholesky_solve_factored(&chol_flat[..n * n], &rhs[..n], &mut out[..n], n)
        .map_err(|_| KellyError::NotPositiveDefinite)
}
