//! Zero-allocation symmetric Jacobi PSD check and positive-semidefinite Cholesky factorization,
//! delegating to [`engine_linalg::cholesky_semidefinite`].

use crate::error::CopulaError;
use engine_linalg::{cholesky_semidefinite, cholesky_semidefinite_workspace_len};
use math_memory::SolverWorkspace;

#[inline]
#[verified_engine::verified]
pub(super) const fn psd_cholesky_scratch_len(n: usize) -> usize {
    cholesky_semidefinite_workspace_len(n)
}

#[verified_engine::verified]
pub(super) fn factor_psd_cholesky_in_workspace(
    sym_row: &mut [f64],
    lower: &mut [f64],
    n: usize,
    psd_tol: f64,
    workspace: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), CopulaError> {
    let nn = n * n;
    debug_assert!(sym_row.len() >= nn && lower.len() >= nn);
    debug_assert!(psd_tol.is_finite() && psd_tol >= 0.0);
    cholesky_semidefinite(
        &sym_row[..nn],
        &mut lower[..nn],
        n,
        1e-12,
        psd_tol,
        workspace,
    )
    .map_err(|_| CopulaError::NotPositiveDefinite)
}
