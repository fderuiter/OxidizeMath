#![cfg_attr(any(), verified(opt_out = "no_std_engine"))]
// [cite:engine_linalg]
// [cite:advanced_linear_algebra]
//! Strict symmetric positive-definite ($L L^T$) and positive-semidefinite Cholesky factorizations.

use crate::scalar::Scalar;
use crate::svd_jacobi::{symmetric_eigen_jacobi, symmetric_eigen_workspace_len};
use crate::types::{LinalgError, SolverWorkspace, carve_scalars, check_all_finite, mat_idx};

/// Workspace scalar capacity required by [`cholesky_solve`] for an `n x n` SPD matrix.
/// `[cite:engine_linalg]`
#[inline]
pub const fn cholesky_workspace_len(n: usize) -> usize {
    n * n
}

/// Workspace scalar capacity required by [`cholesky_semidefinite`] for an `n x n` PSD matrix.
/// `[cite:engine_linalg]`
#[inline]
pub const fn cholesky_semidefinite_workspace_len(n: usize) -> usize {
    n + n * n + symmetric_eigen_workspace_len(n)
}

fn check_symmetric<T: Scalar>(a: &[T], n: usize, sym_tol: T) -> Result<(), LinalgError> {
    for i in 0..n {
        for j in (i + 1)..n {
            let diff = (a[mat_idx(i, j, n)] - a[mat_idx(j, i, n)]).abs();
            if diff > sym_tol {
                return Err(LinalgError::NotPositiveDefinite);
            }
        }
    }
    Ok(())
}

/// Computes the strict lower-triangular Cholesky factor $A = L L^T$ of a symmetric positive-definite matrix.
/// `[cite:engine_linalg]`
pub fn cholesky_factor<T: Scalar>(a: &[T], l: &mut [T], n: usize) -> Result<(), LinalgError> {
    if n.checked_mul(n) != Some(a.len()) || l.len() != a.len() {
        return Err(LinalgError::DimensionMismatch);
    }
    check_all_finite(a)?;
    let mut max_diag = T::ONE;
    for i in 0..n {
        max_diag = max_diag.max(a[mat_idx(i, i, n)].abs());
    }
    let sym_tol = T::DEFAULT_TOL_SCALE * T::EPSILON * max_diag;
    check_symmetric(a, n, sym_tol)?;

    l.fill(T::ZERO);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[mat_idx(i, j, n)];
            for k in 0..j {
                sum -= l[mat_idx(i, k, n)] * l[mat_idx(j, k, n)];
            }
            if i == j {
                if sum <= T::ZERO || !sum.is_finite() {
                    return Err(LinalgError::NotPositiveDefinite);
                }
                l[mat_idx(i, i, n)] = sum.sqrt();
            } else {
                let diag = l[mat_idx(j, j, n)];
                l[mat_idx(i, j, n)] = sum / diag;
            }
        }
    }
    Ok(())
}

/// Solves $L L^T x = b$ given a lower-triangular Cholesky factor `l` from [`cholesky_factor`].
///
/// Reference: Golub & Van Loan (2013), *Matrix Computations*, DOI: 10.56021/9781421407944;
/// [`docs/math_specs/engine_linalg.md`](../../../../docs/math_specs/engine_linalg.md). `[cite:engine_linalg]`
///
/// # Stability
/// Forward and backward triangular sweeps achieve componentwise backward stability with
/// backward error $O(n\,\varepsilon_{\text{mach}})$ without pivoting when $L_{ii} > 0$.
///
/// # Domain of Validity
/// Requires `l.len() == n * n`, `b.len() == n`, `x.len() == n`, finite `b`, and strictly positive
/// Cholesky diagonal entries $L_{ii} > 0$ (`LinalgError::NotPositiveDefinite` otherwise).
pub fn cholesky_solve_factored<T: Scalar>(
    l: &[T],
    b: &[T],
    x: &mut [T],
    n: usize,
) -> Result<(), LinalgError> {
    if n.checked_mul(n) != Some(l.len()) || b.len() != n || x.len() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    check_all_finite(b)?;

    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[mat_idx(i, k, n)] * x[k];
        }
        let diag = l[mat_idx(i, i, n)];
        if diag <= T::ZERO {
            return Err(LinalgError::NotPositiveDefinite);
        }
        x[i] = sum / diag;
    }

    for i in (0..n).rev() {
        let mut sum = x[i];
        for k in (i + 1)..n {
            sum -= l[mat_idx(k, i, n)] * x[k];
        }
        x[i] = sum / l[mat_idx(i, i, n)];
    }
    Ok(())
}

/// Solves a symmetric positive-definite linear system $A x = b$ via strict $A = L L^T$ Cholesky in `ws`.
///
/// Reference: Golub & Van Loan (2013), *Matrix Computations*, DOI: 10.56021/9781421407944;
/// [`docs/math_specs/engine_linalg.md`](../../../../docs/math_specs/engine_linalg.md). `[cite:engine_linalg]`
///
/// # Stability
/// Backward-stable with normwise backward error $\|\Delta A\|_2 / \|A\|_2 = O(n\,\varepsilon_{\text{mach}})$
/// and zero pivot growth on symmetric positive-definite matrices.
///
/// # Domain of Validity
/// Requires finite symmetric positive-definite `a` (`n * n`), finite `b` (`n`), `x` (`n`), and
/// `ws` capacity at least [`cholesky_workspace_len`]`(n)`.
pub fn cholesky_solve<T: Scalar>(
    a: &[T],
    b: &[T],
    x: &mut [T],
    n: usize,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), LinalgError> {
    if n.checked_mul(n) != Some(a.len()) || b.len() != n || x.len() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let l_buf = carve_scalars::<T>(&mut cur, cholesky_workspace_len(n))?;
    cholesky_factor(a, l_buf, n)?;
    cholesky_solve_factored(l_buf, b, x, n)
}

fn scaled_row_segment_norm<T: Scalar>(
    mat: &[T],
    n: usize,
    row: usize,
    start_col: usize,
    end_col: usize,
) -> T {
    let mut scale = T::ZERO;
    let mut ssq = T::ONE;
    for c in start_col..end_col {
        let v = mat[mat_idx(row, c, n)].abs();
        if v > T::ZERO {
            if scale < v {
                let ratio = scale / v;
                ssq = T::ONE + ssq * ratio * ratio;
                scale = v;
            } else {
                let ratio = v / scale;
                ssq += ratio * ratio;
            }
        }
    }
    scale * ssq.sqrt()
}

fn factor_pivoted_schur_psd<T: Scalar>(
    schur: &mut [T],
    b_factor: &mut [T],
    diag_init: &[T],
    n: usize,
    psd_tol: T,
) -> Result<usize, LinalgError> {
    b_factor.fill(T::ZERO);
    let noise_scale = T::from_usize(n.max(1)) * T::DEFAULT_TOL_SCALE * T::EPSILON;
    let mut rank = 0;
    for col in 0..n {
        let mut best_p = 0;
        let mut best_diag = T::ZERO;
        let mut found = false;
        for (i, &d0) in diag_init.iter().enumerate().take(n) {
            let d_ii = schur[mat_idx(i, i, n)];
            if d_ii < -psd_tol {
                return Err(LinalgError::NotPositiveDefinite);
            }
            if d_ii > noise_scale * d0 && (!found || d_ii > best_diag) {
                best_diag = d_ii;
                best_p = i;
                found = true;
            }
        }
        if !found {
            break;
        }
        let root = best_diag.sqrt();
        for i in 0..n {
            b_factor[mat_idx(i, col, n)] = if i == best_p {
                root
            } else {
                schur[mat_idx(i, best_p, n)] / root
            };
        }
        for i in 0..n {
            if i == best_p {
                for j in 0..n {
                    schur[mat_idx(i, j, n)] = T::ZERO;
                }
                continue;
            }
            let bi = b_factor[mat_idx(i, col, n)];
            for j in 0..n {
                if j == best_p {
                    schur[mat_idx(i, j, n)] = T::ZERO;
                } else {
                    schur[mat_idx(i, j, n)] -= bi * b_factor[mat_idx(j, col, n)];
                }
            }
        }
        rank += 1;
    }
    Ok(rank)
}

fn reflect_row_echelon_step<T: Scalar>(
    b_factor: &mut [T],
    n: usize,
    row: usize,
    col: usize,
    rank: usize,
    row_norm: T,
) {
    let tail = if col + 1 < rank {
        scaled_row_segment_norm(b_factor, n, row, col + 1, rank)
    } else {
        T::ZERO
    };
    if tail > T::ZERO {
        let y0 = b_factor[mat_idx(row, col, n)];
        let alpha = -row_norm.copysign(y0);
        let w0 = y0 - alpha;
        let tau = -w0 / alpha;
        b_factor[mat_idx(row, col, n)] = alpha;
        for c in (col + 1)..rank {
            b_factor[mat_idx(row, c, n)] /= w0;
        }
        for r in (row + 1)..n {
            let mut dot = b_factor[mat_idx(r, col, n)];
            for c in (col + 1)..rank {
                dot += b_factor[mat_idx(r, c, n)] * b_factor[mat_idx(row, c, n)];
            }
            let factor = tau * dot;
            b_factor[mat_idx(r, col, n)] -= factor;
            for c in (col + 1)..rank {
                let wc = b_factor[mat_idx(row, c, n)];
                b_factor[mat_idx(r, c, n)] -= factor * wc;
            }
        }
        for c in (col + 1)..rank {
            b_factor[mat_idx(row, c, n)] = T::ZERO;
        }
    }
    if b_factor[mat_idx(row, col, n)] < T::ZERO {
        for r in row..n {
            let idx = mat_idx(r, col, n);
            b_factor[idx] = -b_factor[idx];
        }
    }
}

fn triangularize_psd_factor<T: Scalar>(
    b_factor: &mut [T],
    diag_init: &[T],
    l: &mut [T],
    n: usize,
    rank: usize,
) {
    l.fill(T::ZERO);
    let noise_scale = T::from_usize(n.max(1)) * T::DEFAULT_TOL_SCALE * T::EPSILON;
    let mut col = 0;
    for (row, &d0) in diag_init.iter().enumerate().take(n) {
        if col >= rank {
            break;
        }
        let row_norm = scaled_row_segment_norm(b_factor, n, row, col, rank);
        let row_tol = noise_scale * d0.sqrt();
        if row_norm <= row_tol || row_norm == T::ZERO {
            continue;
        }
        reflect_row_echelon_step(b_factor, n, row, col, rank, row_norm);
        for r in row..n {
            l[mat_idx(r, row, n)] = b_factor[mat_idx(r, col, n)];
        }
        col += 1;
    }
}

/// Computes a positive-semidefinite lower-triangular Cholesky factor $A \approx L L^T$.
///
/// Validates symmetry within `sym_tol`, checks via symmetric Jacobi eigenvalues that
/// $\lambda_{\min}(A) \ge -\text{psd\_tol}$, factors $A$ with complete diagonal pivoting on the
/// Schur complement, and recovers a lower-triangular $L$ via right row-echelon Householder reflections.
/// `[cite:engine_linalg]`
pub fn cholesky_semidefinite<T: Scalar>(
    a: &[T],
    l: &mut [T],
    n: usize,
    sym_tol: T,
    psd_tol: T,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), LinalgError> {
    if n.checked_mul(n) != Some(a.len()) || l.len() != a.len() {
        return Err(LinalgError::DimensionMismatch);
    }
    if sym_tol < T::ZERO || psd_tol < T::ZERO || !sym_tol.is_finite() || !psd_tol.is_finite() {
        return Err(LinalgError::InvalidInput);
    }
    check_all_finite(a)?;
    check_symmetric(a, n, sym_tol)?;

    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let diag_init = carve_scalars::<T>(&mut cur, n)?;
    let schur = carve_scalars::<T>(&mut cur, n * n)?;
    {
        let mut eig_ws = cur.reborrow();
        symmetric_eigen_jacobi(a, n, diag_init, schur, 64, &mut eig_ws)?;
    }
    for &ev in diag_init.iter() {
        if ev < -psd_tol {
            return Err(LinalgError::NotPositiveDefinite);
        }
    }

    let b_factor = carve_scalars::<T>(&mut cur, n * n)?;
    for (i, slot) in diag_init.iter_mut().enumerate().take(n) {
        *slot = a[mat_idx(i, i, n)].max(T::ZERO);
    }
    schur.copy_from_slice(a);
    let rank = factor_pivoted_schur_psd(schur, b_factor, diag_init, n, psd_tol)?;
    triangularize_psd_factor(b_factor, diag_init, l, n, rank);
    Ok(())
}
