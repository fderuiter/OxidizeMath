#![cfg_attr(any(), verified(opt_out = "no_std_engine"))]
// [cite:engine_linalg]
// [cite:advanced_linear_algebra]
//! Golub-Kahan Householder bidiagonalization and implicit Wilkinson-shifted QR SVD.

mod qr_sweep;

use crate::scalar::Scalar;
use crate::svd_jacobi::{fill_thin_identity_svd, sort_thin_svd};
use crate::types::{LinalgError, SolverWorkspace, carve_scalars, check_all_finite, mat_idx};
use qr_sweep::{BidiagQrState, run_bidiagonal_qr};

/// Workspace scalar capacity required by [`svd_bidiagonal`] for an `m x n` matrix.
/// `[cite:engine_linalg]`
#[inline]
pub const fn svd_bidiagonal_workspace_len(m: usize, n: usize) -> usize {
    if m >= n {
        m.saturating_mul(n)
            .saturating_add(n.saturating_mul(n))
            .saturating_add(4usize.saturating_mul(n))
    } else {
        3usize
            .saturating_mul(m)
            .saturating_mul(n)
            .saturating_add(2usize.saturating_mul(m).saturating_mul(m))
            .saturating_add(3usize.saturating_mul(m))
    }
}

fn col_tail_norm<T: Scalar>(mat: &[T], m: usize, n: usize, col: usize, start_row: usize) -> T {
    let mut scale = T::ZERO;
    let mut ssq = T::ONE;
    for r in start_row..m {
        let v = mat[mat_idx(r, col, n)].abs();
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

fn row_tail_norm<T: Scalar>(mat: &[T], n: usize, row: usize, start_col: usize) -> T {
    let mut scale = T::ZERO;
    let mut ssq = T::ONE;
    for c in start_col..n {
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

fn bidiag_left_householder<T: Scalar>(work_a: &mut [T], m: usize, n: usize, k: usize) -> (T, T) {
    let tail = if k + 1 < m {
        col_tail_norm(work_a, m, n, k, k + 1)
    } else {
        T::ZERO
    };
    if tail == T::ZERO {
        return (T::ZERO, work_a[mat_idx(k, k, n)]);
    }
    let x0 = work_a[mat_idx(k, k, n)];
    let norm_x = col_tail_norm(work_a, m, n, k, k);
    let alpha = -norm_x.copysign(x0);
    let v0 = x0 - alpha;
    let tau = -v0 / alpha;
    work_a[mat_idx(k, k, n)] = alpha;
    for i in (k + 1)..m {
        work_a[mat_idx(i, k, n)] /= v0;
    }
    for j in (k + 1)..n {
        let mut dot = work_a[mat_idx(k, j, n)];
        for i in (k + 1)..m {
            dot += work_a[mat_idx(i, k, n)] * work_a[mat_idx(i, j, n)];
        }
        let factor = tau * dot;
        work_a[mat_idx(k, j, n)] -= factor;
        for i in (k + 1)..m {
            let ui = work_a[mat_idx(i, k, n)];
            work_a[mat_idx(i, j, n)] -= factor * ui;
        }
    }
    (tau, alpha)
}

fn bidiag_right_householder<T: Scalar>(work_a: &mut [T], m: usize, n: usize, k: usize) -> (T, T) {
    let r_tail = if k + 2 < n {
        row_tail_norm(work_a, n, k, k + 2)
    } else {
        T::ZERO
    };
    if r_tail == T::ZERO {
        return (T::ZERO, work_a[mat_idx(k, k + 1, n)]);
    }
    let y0 = work_a[mat_idx(k, k + 1, n)];
    let norm_y = row_tail_norm(work_a, n, k, k + 1);
    let beta = -norm_y.copysign(y0);
    let w0 = y0 - beta;
    let tau = -w0 / beta;
    work_a[mat_idx(k, k + 1, n)] = beta;
    for j in (k + 2)..n {
        work_a[mat_idx(k, j, n)] /= w0;
    }
    for i in (k + 1)..m {
        let mut dot = work_a[mat_idx(i, k + 1, n)];
        for j in (k + 2)..n {
            dot += work_a[mat_idx(i, j, n)] * work_a[mat_idx(k, j, n)];
        }
        let factor = tau * dot;
        work_a[mat_idx(i, k + 1, n)] -= factor;
        for j in (k + 2)..n {
            let vj = work_a[mat_idx(k, j, n)];
            work_a[mat_idx(i, j, n)] -= factor * vj;
        }
    }
    (tau, beta)
}

fn bidiagonalize_tall<T: Scalar>(
    work_a: &mut [T],
    m: usize,
    n: usize,
    tau_u: &mut [T],
    tau_v: &mut [T],
    d: &mut [T],
    e: &mut [T],
) {
    for k in 0..n {
        let (tu, dk) = bidiag_left_householder(work_a, m, n, k);
        tau_u[k] = tu;
        d[k] = dk;
        if k + 1 < n {
            let (tv, ek) = bidiag_right_householder(work_a, m, n, k);
            tau_v[k] = tv;
            e[k] = ek;
        }
    }
}

fn accumulate_bidiag_uv<T: Scalar>(
    work_a: &[T],
    m: usize,
    n: usize,
    tau_u: &[T],
    tau_v: &[T],
    u: &mut [T],
    v: &mut [T],
) {
    u.fill(T::ZERO);
    v.fill(T::ZERO);
    for i in 0..n {
        u[mat_idx(i, i, n)] = T::ONE;
        v[mat_idx(i, i, n)] = T::ONE;
    }

    for k in (0..n).rev() {
        let tk = tau_u[k];
        if tk == T::ZERO {
            continue;
        }
        for c in k..n {
            let mut dot = u[mat_idx(k, c, n)];
            for i in (k + 1)..m {
                dot += work_a[mat_idx(i, k, n)] * u[mat_idx(i, c, n)];
            }
            let factor = tk * dot;
            u[mat_idx(k, c, n)] -= factor;
            for i in (k + 1)..m {
                u[mat_idx(i, c, n)] -= factor * work_a[mat_idx(i, k, n)];
            }
        }
    }

    for k in (0..n.saturating_sub(2)).rev() {
        let tk = tau_v[k];
        if tk == T::ZERO {
            continue;
        }
        for c in (k + 1)..n {
            let mut dot = v[mat_idx(k + 1, c, n)];
            for i in (k + 2)..n {
                dot += work_a[mat_idx(k, i, n)] * v[mat_idx(i, c, n)];
            }
            let factor = tk * dot;
            v[mat_idx(k + 1, c, n)] -= factor;
            for i in (k + 2)..n {
                v[mat_idx(i, c, n)] -= factor * work_a[mat_idx(k, i, n)];
            }
        }
    }
}

fn svd_bidiagonal_tall<T: Scalar>(
    a: &[T],
    m: usize,
    n: usize,
    u: &mut [T],
    s: &mut [T],
    vt: &mut [T],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), LinalgError> {
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let work_a = carve_scalars::<T>(&mut cur, m * n)?;
    let v_mat = carve_scalars::<T>(&mut cur, n * n)?;
    let tau_u = carve_scalars::<T>(&mut cur, n)?;
    let tau_v = carve_scalars::<T>(&mut cur, n)?;
    let e = carve_scalars::<T>(&mut cur, n)?;

    let mut scale = T::ZERO;
    for &val in a {
        scale = scale.max(val.abs());
    }
    if scale == T::ZERO {
        fill_thin_identity_svd(u, s, vt, n);
        return Ok(());
    }
    for (dst, &src) in work_a.iter_mut().zip(a.iter()) {
        *dst = src / scale;
    }
    bidiagonalize_tall(work_a, m, n, tau_u, tau_v, s, e);
    accumulate_bidiag_uv(work_a, m, n, tau_u, tau_v, u, v_mat);
    let mut st = BidiagQrState {
        d: s,
        e,
        u,
        v: v_mat,
        m,
        n,
    };
    run_bidiagonal_qr(&mut st)?;
    sort_thin_svd(u, m, n, s, v_mat, n, vt);
    for sj in s.iter_mut().take(n) {
        *sj *= scale;
    }
    Ok(())
}

/// Computes the thin Singular Value Decomposition $A = U \operatorname{diag}(S) V^T$ via Golub-Kahan bidiagonalization and implicit QR shifts.
///
/// Output dimensions for $k = \min(m, n)$: `u` is `m x k`, `s` has length `k` (non-increasing), and `vt` is `k x n`.
/// `[cite:advanced_linear_algebra]`
pub fn svd_bidiagonal<T: Scalar>(
    a: &[T],
    m: usize,
    n: usize,
    u: &mut [T],
    s: &mut [T],
    vt: &mut [T],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), LinalgError> {
    let k = m.min(n);
    if m.checked_mul(n) != Some(a.len())
        || m.checked_mul(k) != Some(u.len())
        || s.len() != k
        || k.checked_mul(n) != Some(vt.len())
    {
        return Err(LinalgError::DimensionMismatch);
    }
    check_all_finite(a)?;
    if k == 0 {
        return Ok(());
    }
    if m >= n {
        return svd_bidiagonal_tall(a, m, n, u, s, vt, ws);
    }

    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let at = carve_scalars::<T>(&mut cur, n * m)?;
    let u_at = carve_scalars::<T>(&mut cur, n * m)?;
    let vt_at = carve_scalars::<T>(&mut cur, m * m)?;
    let mut inner_ws = cur.reborrow();
    {
        let a_view = math_scalars::MatrixView::new(a, m, n);
        let mut at_view = math_scalars::MatrixViewMut::new(at, n, m);
        for r in 0..m {
            for c in 0..n {
                at_view[math_scalars::RowCol::new(c, r)] = a_view[math_scalars::RowCol::new(r, c)];
            }
        }
    }
    svd_bidiagonal_tall(at, n, m, u_at, s, vt_at, &mut inner_ws)?;
    {
        let mut u_view = math_scalars::MatrixViewMut::new(u, m, m);
        let vt_at_view = math_scalars::MatrixView::new(vt_at, m, m);
        for r in 0..m {
            for c in 0..m {
                u_view[math_scalars::RowCol::new(r, c)] =
                    vt_at_view[math_scalars::RowCol::new(c, r)];
            }
        }
    }
    {
        let mut vt_view = math_scalars::MatrixViewMut::new(vt, m, n);
        let u_at_view = math_scalars::MatrixView::new(u_at, n, m);
        for r in 0..m {
            for c in 0..n {
                vt_view[math_scalars::RowCol::new(r, c)] =
                    u_at_view[math_scalars::RowCol::new(c, r)];
            }
        }
    }
    Ok(())
}
