//! Zero-allocation symmetric Jacobi PSD check and positive-semidefinite Cholesky factorization.

use crate::error::CopulaError;
use math_memory::SolverWorkspace;
use math_scalars::mat_idx;

const MAX_JACOBI_SWEEPS: usize = 64;
const JACOBI_TOL_SCALE: f64 = 16.0;

#[inline]
#[verified_engine::verified]
pub(super) const fn psd_cholesky_scratch_len(n: usize) -> usize {
    n.saturating_mul(n)
}

#[verified_engine::verified]
fn jacobi_eigenvalue_sweep(work: &mut [f64], n: usize, tol: f64) -> f64 {
    let mut max_off = 0.0_f64;
    for p in 0..n {
        for q in (p + 1)..n {
            let apq = work[mat_idx(p, q, n)];
            max_off = max_off.max(apq.abs());
            if apq.abs() <= tol {
                continue;
            }
            let app = work[mat_idx(p, p, n)];
            let aqq = work[mat_idx(q, q, n)];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + 1.0_f64.hypot(tau))
            } else {
                -1.0 / (-tau + 1.0_f64.hypot(tau))
            };
            let c = 1.0 / 1.0_f64.hypot(t);
            let s = t * c;

            work[mat_idx(p, p, n)] = app - t * apq;
            work[mat_idx(q, q, n)] = aqq + t * apq;
            work[mat_idx(p, q, n)] = 0.0;
            work[mat_idx(q, p, n)] = 0.0;
            for r in 0..n {
                if r != p && r != q {
                    let arp = work[mat_idx(r, p, n)];
                    let arq = work[mat_idx(r, q, n)];
                    let new_rp = c * arp - s * arq;
                    let new_rq = s * arp + c * arq;
                    work[mat_idx(r, p, n)] = new_rp;
                    work[mat_idx(p, r, n)] = new_rp;
                    work[mat_idx(r, q, n)] = new_rq;
                    work[mat_idx(q, r, n)] = new_rq;
                }
            }
        }
    }
    max_off
}

#[verified_engine::verified]
fn verify_min_eigenvalue_nonnegative(
    sym_row: &[f64],
    work: &mut [f64],
    n: usize,
    psd_tol: f64,
) -> Result<(), CopulaError> {
    work[..n * n].copy_from_slice(&sym_row[..n * n]);
    if n <= 1 {
        if n == 1 && work[0] < -psd_tol {
            return Err(CopulaError::NotPositiveDefinite);
        }
        return Ok(());
    }
    let mut scale = 0.0_f64;
    for &v in &work[..n * n] {
        scale = scale.max(v.abs());
    }
    let tol = JACOBI_TOL_SCALE * f64::EPSILON * scale.max(f64::MIN_POSITIVE);
    let mut converged = false;
    for _ in 0..MAX_JACOBI_SWEEPS {
        if jacobi_eigenvalue_sweep(work, n, tol) <= tol {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(CopulaError::NotPositiveDefinite);
    }
    for i in 0..n {
        if work[mat_idx(i, i, n)] < -psd_tol {
            return Err(CopulaError::NotPositiveDefinite);
        }
    }
    Ok(())
}

#[verified_engine::verified]
fn row_segment_norm_f64(
    mat: &[f64],
    n: usize,
    row: usize,
    start_col: usize,
    end_col: usize,
) -> f64 {
    let mut scale = 0.0_f64;
    let mut ssq = 1.0_f64;
    for c in start_col..end_col {
        let v = mat[mat_idx(row, c, n)].abs();
        if v > 0.0 {
            if scale < v {
                let ratio = scale / v;
                ssq = 1.0 + ssq * ratio * ratio;
                scale = v;
            } else {
                let ratio = v / scale;
                ssq += ratio * ratio;
            }
        }
    }
    scale * ssq.sqrt()
}

#[verified_engine::verified]
fn pivoted_schur_factor_f64(
    schur: &mut [f64],
    b_factor: &mut [f64],
    diag_cache: &[f64],
    n: usize,
    psd_tol: f64,
) -> Result<usize, CopulaError> {
    b_factor[..n * n].fill(0.0);
    let noise_scale = (n.max(1) as f64) * JACOBI_TOL_SCALE * f64::EPSILON;
    let mut rank = 0;
    for col in 0..n {
        let mut best_p = 0;
        let mut best_diag = 0.0_f64;
        let mut found = false;
        for i in 0..n {
            let d_ii = schur[mat_idx(i, i, n)];
            if d_ii < -psd_tol {
                return Err(CopulaError::NotPositiveDefinite);
            }
            let d0 = diag_cache[mat_idx(i, i, n)];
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
                    schur[mat_idx(i, j, n)] = 0.0;
                }
                continue;
            }
            let bi = b_factor[mat_idx(i, col, n)];
            for j in 0..n {
                if j == best_p {
                    schur[mat_idx(i, j, n)] = 0.0;
                } else {
                    schur[mat_idx(i, j, n)] -= bi * b_factor[mat_idx(j, col, n)];
                }
            }
        }
        rank += 1;
    }
    Ok(rank)
}

#[verified_engine::verified]
fn apply_right_row_reflector_f64(
    b_factor: &mut [f64],
    n: usize,
    row: usize,
    col: usize,
    rank: usize,
    row_norm: f64,
) {
    let tail = if col + 1 < rank {
        row_segment_norm_f64(b_factor, n, row, col + 1, rank)
    } else {
        0.0
    };
    if tail > 0.0 {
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
            b_factor[mat_idx(row, c, n)] = 0.0;
        }
    }
    if b_factor[mat_idx(row, col, n)] < 0.0 {
        for r in row..n {
            let idx = mat_idx(r, col, n);
            b_factor[idx] = -b_factor[idx];
        }
    }
}

#[verified_engine::verified]
pub(super) fn factor_psd_cholesky_in_workspace(
    sym_row: &mut [f64],
    lower: &mut [f64],
    n: usize,
    psd_tol: f64,
    workspace: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), CopulaError> {
    let mut cur = workspace.cursor();
    let work = cur
        .alloc_slice::<f64>(psd_cholesky_scratch_len(n))
        .map_err(|_| CopulaError::NotPositiveDefinite)?;
    verify_min_eigenvalue_nonnegative(sym_row, work, n, psd_tol)?;

    lower[..n * n].fill(0.0);
    for i in 0..n {
        lower[mat_idx(i, i, n)] = sym_row[mat_idx(i, i, n)].max(0.0);
    }
    let rank = pivoted_schur_factor_f64(sym_row, work, lower, n, psd_tol)?;

    let noise_scale = (n.max(1) as f64) * JACOBI_TOL_SCALE * f64::EPSILON;
    let mut col = 0;
    for row in 0..n {
        let d0 = lower[mat_idx(row, row, n)];
        lower[mat_idx(row, row, n)] = 0.0;
        if col >= rank {
            continue;
        }
        let row_norm = row_segment_norm_f64(work, n, row, col, rank);
        if row_norm <= noise_scale * d0.sqrt() || row_norm == 0.0 {
            continue;
        }
        apply_right_row_reflector_f64(work, n, row, col, rank, row_norm);
        for r in row..n {
            lower[mat_idx(r, row, n)] = work[mat_idx(r, col, n)];
        }
        col += 1;
    }
    Ok(())
}
