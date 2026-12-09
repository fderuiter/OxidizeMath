//! Zero-allocation row-major Cholesky factorization and triangular solve for Kelly portfolios,
//! delegating to [`engine_linalg::cholesky_factor`] and [`engine_linalg::cholesky_solve_factored`].

use crate::error::KellyError;
use engine_linalg::nalgebra::DMatrix;
use engine_linalg::{cholesky_factor, cholesky_solve_factored};
use math_scalars::mat_idx;

pub(super) const CHOL_PIVOT_TOL: f64 = 1e-12;
const STACK_CHOL_MAX_DIM: usize = 16;

/// Verifies strict positive-definiteness of `covariance` via Cholesky factorization,
/// using stack scratch for `n <= 16` (zero heap allocations) and an annotated heap
/// fallback for larger matrices.
#[verified_engine::verified]
pub(crate) fn verify_covariance_positive_definite(
    covariance: &DMatrix<f64>,
    n: usize,
) -> Result<(), KellyError> {
    if n <= STACK_CHOL_MAX_DIM {
        let mut sym_flat = [0.0_f64; STACK_CHOL_MAX_DIM * STACK_CHOL_MAX_DIM];
        let mut chol_flat = [0.0_f64; STACK_CHOL_MAX_DIM * STACK_CHOL_MAX_DIM];
        cholesky_into_flat(covariance, n, &mut sym_flat, &mut chol_flat)
    } else {
        verify_covariance_pd_large(covariance, n)
    }
}

#[verified_engine::verified(alloc_ok = "large_matrix_cholesky")]
fn verify_covariance_pd_large(covariance: &DMatrix<f64>, n: usize) -> Result<(), KellyError> {
    let nn = n.checked_mul(n).ok_or(KellyError::NotPositiveDefinite)?;
    let mut sym_flat = vec![0.0_f64; nn];
    let mut chol_flat = vec![0.0_f64; nn];
    cholesky_into_flat(covariance, n, &mut sym_flat, &mut chol_flat)
}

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
