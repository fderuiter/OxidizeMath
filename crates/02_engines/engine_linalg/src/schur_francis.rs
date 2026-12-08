// [cite:engine_linalg]
// [cite:advanced_linear_algebra]
//! Internal Householder upper-Hessenberg reduction, $2\times 2$ Schur standardization, and
//! implicit Francis double-shift QR bulge-chasing kernels.

use crate::scalar::{Complex, Scalar};
use crate::types::mat_idx;

pub(crate) fn reduce_to_hessenberg<T: Scalar>(
    h: &mut [T],
    mut q_orth: Option<&mut [T]>,
    v: &mut [T],
    n: usize,
) {
    if n <= 2 {
        return;
    }
    for k in 0..(n - 2) {
        let m = n - k - 1;
        let mut scale = T::ZERO;
        for i in 0..m {
            scale = scale.max(h[mat_idx(k + 1 + i, k, n)].abs());
        }
        if scale == T::ZERO {
            continue;
        }
        let mut sum_sq = T::ZERO;
        for i in 0..m {
            let val = h[mat_idx(k + 1 + i, k, n)] / scale;
            v[i] = val;
            sum_sq += val * val;
        }
        let norm_scaled = sum_sq.sqrt();
        let alpha_scaled = if v[0] >= T::ZERO {
            -norm_scaled
        } else {
            norm_scaled
        };
        v[0] -= alpha_scaled;
        let mut v_sq = T::ZERO;
        for val in v.iter().take(m) {
            v_sq += *val * *val;
        }
        if v_sq <= T::ZERO {
            continue;
        }
        let inv_v = T::ONE / v_sq.sqrt();
        for val in v.iter_mut().take(m) {
            *val *= inv_v;
        }

        // Left multiply rows (k+1..n), cols (k..n): H <- (I - 2 v v^T) H
        for col in k..n {
            let mut dot = T::ZERO;
            for i in 0..m {
                dot += v[i] * h[mat_idx(k + 1 + i, col, n)];
            }
            let two_dot = T::TWO * dot;
            for i in 0..m {
                h[mat_idx(k + 1 + i, col, n)] -= two_dot * v[i];
            }
        }
        h[mat_idx(k + 1, k, n)] = alpha_scaled * scale;
        for i in (k + 2)..n {
            h[mat_idx(i, k, n)] = T::ZERO;
        }

        // Right multiply rows (0..n), cols (k+1..n): H <- H (I - 2 v v^T)
        apply_right_reflector_slice(h, n, n, k + 1, &v[..m]);
        if let Some(q) = q_orth.as_deref_mut() {
            apply_right_reflector_slice(q, n, n, k + 1, &v[..m]);
        }
    }
}

fn apply_right_reflector_slice<T: Scalar>(
    mat: &mut [T],
    nrows: usize,
    ncols: usize,
    col_offset: usize,
    v: &[T],
) {
    let m = v.len();
    for row in 0..nrows {
        let mut dot = T::ZERO;
        for i in 0..m {
            dot += mat[mat_idx(row, col_offset + i, ncols)] * v[i];
        }
        let two_dot = T::TWO * dot;
        for i in 0..m {
            mat[mat_idx(row, col_offset + i, ncols)] -= two_dot * v[i];
        }
    }
}

pub(crate) fn scrub_subdiagonal<T: Scalar>(h: &mut [T], n: usize, l: usize, m: usize, norm_h: T) {
    let floor = T::EPSILON * norm_h.max(T::MIN_POSITIVE);
    for i in (l + 1)..=m {
        let diag_sum = h[mat_idx(i - 1, i - 1, n)].abs() + h[mat_idx(i, i, n)].abs();
        let thresh = (T::EPSILON * diag_sum).max(floor);
        if h[mat_idx(i, i - 1, n)].abs() <= thresh {
            h[mat_idx(i, i - 1, n)] = T::ZERO;
        }
    }
}

/// Splits a $2\times 2$ block with real eigenvalues ($\Delta \ge 0$) into upper-triangular form via Givens rotation.
pub(crate) fn split_real_2x2_block<T: Scalar>(
    h: &mut [T],
    q_orth: Option<&mut [T]>,
    n: usize,
    p: usize,
) {
    let q = p + 1;
    let a = h[mat_idx(p, p, n)];
    let b = h[mat_idx(p, q, n)];
    let c = h[mat_idx(q, p, n)];
    let d = h[mat_idx(q, q, n)];
    if c == T::ZERO {
        return;
    }
    let scale = a.abs().max(b.abs()).max(c.abs()).max(d.abs());
    if scale == T::ZERO {
        return;
    }
    let (a_s, b_s, c_s, d_s) = (a / scale, b / scale, c / scale, d / scale);
    let half_diff = T::HALF * (a_s - d_s);
    let disc = half_diff * half_diff + b_s * c_s;
    if disc < T::ZERO {
        return;
    }
    let root = disc.sqrt();
    let z = if half_diff >= T::ZERO {
        half_diff + root
    } else {
        half_diff - root
    };
    let r = c_s.hypot(z);
    if r == T::ZERO {
        return;
    }
    let (cs, sn) = (z / r, c_s / r);
    // Left Givens G^T on rows (p, q), cols (p..n) where G = [[cs, -sn], [sn, cs]]
    for col in p..n {
        let hp = h[mat_idx(p, col, n)];
        let hq = h[mat_idx(q, col, n)];
        h[mat_idx(p, col, n)] = cs * hp + sn * hq;
        h[mat_idx(q, col, n)] = -sn * hp + cs * hq;
    }
    // Right Givens G on rows (0..=q_max), cols (p, q)
    let row_end = if q_orth.is_some() { n } else { q + 1 };
    for row in 0..row_end {
        let hp = h[mat_idx(row, p, n)];
        let hq = h[mat_idx(row, q, n)];
        h[mat_idx(row, p, n)] = cs * hp + sn * hq;
        h[mat_idx(row, q, n)] = -sn * hp + cs * hq;
    }
    h[mat_idx(q, p, n)] = T::ZERO;
    if let Some(qmat) = q_orth {
        for row in 0..n {
            let qp = qmat[mat_idx(row, p, n)];
            let qq = qmat[mat_idx(row, q, n)];
            qmat[mat_idx(row, p, n)] = cs * qp + sn * qq;
            qmat[mat_idx(row, q, n)] = -sn * qp + cs * qq;
        }
    }
}

fn francis_shifts<T: Scalar>(
    h: &[T],
    n: usize,
    m: usize,
    stall_iters: usize,
    scale: T,
) -> (T, T, T, T) {
    let h22 = h[mat_idx(m, m, n)] / scale;
    if stall_iters > 0 && stall_iters.is_multiple_of(10) {
        let w = (h[mat_idx(m, m - 1, n)].abs() + h[mat_idx(m - 1, m - 2, n)].abs()) / scale
            + T::EPSILON;
        let shift = h22 + T::from_f64(0.75) * w;
        return (shift, -T::from_f64(0.4375) * w, w, shift);
    }
    let h11 = h[mat_idx(m - 1, m - 1, n)] / scale;
    let h12 = h[mat_idx(m - 1, m, n)] / scale;
    let h21 = h[mat_idx(m, m - 1, n)] / scale;
    (h11, h12, h21, h22)
}

fn build_reflector_3<T: Scalar>(x: T, y: T, z: T, len: usize) -> Option<([T; 3], T)> {
    let scale = if len == 3 {
        x.abs().max(y.abs()).max(z.abs())
    } else {
        x.abs().max(y.abs())
    };
    if scale == T::ZERO {
        return None;
    }
    let xs = x / scale;
    let ys = y / scale;
    let zs = if len == 3 { z / scale } else { T::ZERO };
    let norm = (xs * xs + ys * ys + zs * zs).sqrt();
    if norm == T::ZERO {
        return None;
    }
    let alpha = if xs >= T::ZERO { -norm } else { norm };
    let v0 = xs - alpha;
    let v_sq = v0 * v0 + ys * ys + zs * zs;
    if v_sq <= T::ZERO {
        return None;
    }
    let inv = T::ONE / v_sq.sqrt();
    Some(([v0 * inv, ys * inv, zs * inv], alpha * scale))
}

fn apply_bulge_reflector<T: Scalar>(
    h: &mut [T],
    q_orth: Option<&mut [T]>,
    bounds: (usize, usize, usize),
    step: (usize, usize),
    v: [T; 3],
) {
    let (n, l, m) = bounds;
    let (k, len) = step;
    let full_schur = q_orth.is_some();
    let col_start = if k > l { k } else { l };
    let col_end = if full_schur { n } else { m + 1 };
    for col in col_start..col_end {
        let mut dot = v[0] * h[mat_idx(k, col, n)] + v[1] * h[mat_idx(k + 1, col, n)];
        if len == 3 {
            dot += v[2] * h[mat_idx(k + 2, col, n)];
        }
        let two_dot = T::TWO * dot;
        h[mat_idx(k, col, n)] -= two_dot * v[0];
        h[mat_idx(k + 1, col, n)] -= two_dot * v[1];
        if len == 3 {
            h[mat_idx(k + 2, col, n)] -= two_dot * v[2];
        }
    }
    let row_start = if full_schur { 0 } else { l };
    let row_end = if full_schur { n } else { (k + 4).min(m + 1) };
    for row in row_start..row_end {
        let mut dot = v[0] * h[mat_idx(row, k, n)] + v[1] * h[mat_idx(row, k + 1, n)];
        if len == 3 {
            dot += v[2] * h[mat_idx(row, k + 2, n)];
        }
        let two_dot = T::TWO * dot;
        h[mat_idx(row, k, n)] -= two_dot * v[0];
        h[mat_idx(row, k + 1, n)] -= two_dot * v[1];
        if len == 3 {
            h[mat_idx(row, k + 2, n)] -= two_dot * v[2];
        }
    }
    if let Some(qmat) = q_orth {
        for row in 0..n {
            let mut dot = v[0] * qmat[mat_idx(row, k, n)] + v[1] * qmat[mat_idx(row, k + 1, n)];
            if len == 3 {
                dot += v[2] * qmat[mat_idx(row, k + 2, n)];
            }
            let two_dot = T::TWO * dot;
            qmat[mat_idx(row, k, n)] -= two_dot * v[0];
            qmat[mat_idx(row, k + 1, n)] -= two_dot * v[1];
            if len == 3 {
                qmat[mat_idx(row, k + 2, n)] -= two_dot * v[2];
            }
        }
    }
}

/// Executes one implicit Francis double-shift QR sweep on active unreduced submatrix `h[l..=m, l..=m]` (`m - l >= 2`).
pub(crate) fn francis_double_shift_step<T: Scalar>(
    h: &mut [T],
    mut q_orth: Option<&mut [T]>,
    n: usize,
    l: usize,
    m: usize,
    stall_iters: usize,
    norm_h: T,
) {
    if norm_h == T::ZERO {
        return;
    }
    let (s11, s12, s21, s22) = francis_shifts(h, n, m, stall_iters, norm_h);
    let h_ll = h[mat_idx(l, l, n)] / norm_h;
    let h_ll1 = h[mat_idx(l, l + 1, n)] / norm_h;
    let h_l1l = h[mat_idx(l + 1, l, n)] / norm_h;
    let h_l1l1 = h[mat_idx(l + 1, l + 1, n)] / norm_h;
    let h_l2l1 = h[mat_idx(l + 2, l + 1, n)] / norm_h;
    let mut x = (h_ll - s11) * (h_ll - s22) - s12 * s21 + h_ll1 * h_l1l;
    let mut y = h_l1l * ((h_ll - s11) + (h_l1l1 - s22));
    let mut z = h_l2l1 * h_l1l;

    for k in l..m {
        let len = if k + 2 <= m { 3 } else { 2 };
        if k > l {
            x = h[mat_idx(k, k - 1, n)];
            y = h[mat_idx(k + 1, k - 1, n)];
            z = if len == 3 {
                h[mat_idx(k + 2, k - 1, n)]
            } else {
                T::ZERO
            };
        }
        let Some((v, beta)) = build_reflector_3(x, y, z, len) else {
            continue;
        };
        if k > l {
            h[mat_idx(k, k - 1, n)] = beta;
            h[mat_idx(k + 1, k - 1, n)] = T::ZERO;
            if len == 3 {
                h[mat_idx(k + 2, k - 1, n)] = T::ZERO;
            }
        }
        apply_bulge_reflector(h, q_orth.as_deref_mut(), (n, l, m), (k, len), v);
    }
}

pub(crate) fn extract_quasi_triangular_eigenvalues<T: Scalar>(
    t_mat: &[T],
    n: usize,
    eigvals: &mut [Complex<T>],
) {
    let mut i = 0_usize;
    while i < n {
        if i + 1 < n && t_mat[mat_idx(i + 1, i, n)] != T::ZERO {
            let a = t_mat[mat_idx(i, i, n)];
            let b = t_mat[mat_idx(i, i + 1, n)];
            let c = t_mat[mat_idx(i + 1, i, n)];
            let d = t_mat[mat_idx(i + 1, i + 1, n)];
            let scale = a.abs().max(b.abs()).max(c.abs()).max(d.abs());
            if scale == T::ZERO {
                eigvals[i] = Complex::new(T::ZERO, T::ZERO);
                eigvals[i + 1] = Complex::new(T::ZERO, T::ZERO);
            } else {
                let (a_s, b_s, c_s, d_s) = (a / scale, b / scale, c / scale, d / scale);
                let mean = T::HALF * (a_s + d_s);
                let half_diff = T::HALF * (a_s - d_s);
                let disc = half_diff * half_diff + b_s * c_s;
                if disc >= T::ZERO {
                    let rt = disc.sqrt();
                    eigvals[i] = Complex::new((mean + rt) * scale, T::ZERO);
                    eigvals[i + 1] = Complex::new((mean - rt) * scale, T::ZERO);
                } else {
                    let im = (-disc).sqrt();
                    eigvals[i] = Complex::new(mean * scale, im * scale);
                    eigvals[i + 1] = Complex::new(mean * scale, -im * scale);
                }
            }
            i += 2;
        } else {
            eigvals[i] = Complex::new(t_mat[mat_idx(i, i, n)], T::ZERO);
            i += 1;
        }
    }
}
