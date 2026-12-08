// [cite:engine_linalg]
// [cite:advanced_linear_algebra]
//! Internal Givens rotations, Hessenberg-triangular reduction, infinite-eigenvalue deflation,
//! and implicit double-shift QZ bulge-chasing kernels.

use crate::scalar::Scalar;
use crate::types::mat_idx;

/// Computes Givens `(c, s)` such that `[c s; -s c] * [a; b] = [r; 0]`.
#[inline]
pub(crate) fn givens<T: Scalar>(a: T, b: T) -> (T, T) {
    if b == T::ZERO {
        return (T::ONE, T::ZERO);
    }
    if a == T::ZERO {
        let s = if b >= T::ZERO { T::ONE } else { -T::ONE };
        return (T::ZERO, s);
    }
    let r = a.hypot(b);
    (a / r, b / r)
}

/// Applies left Givens rotation `[c s; -s c]` to rows `(i, j)` for columns `col_start..n`.
#[inline]
pub(crate) fn apply_left_givens<T: Scalar>(
    m: &mut [T],
    n: usize,
    i: usize,
    j: usize,
    col_start: usize,
    c: T,
    s: T,
) {
    for col in col_start..n {
        let a = m[mat_idx(i, col, n)];
        let b = m[mat_idx(j, col, n)];
        m[mat_idx(i, col, n)] = c * a + s * b;
        m[mat_idx(j, col, n)] = -s * a + c * b;
    }
}

/// Applies right Givens rotation `[c -s; s c]` to columns `(i, j)` for rows `0..row_end`.
/// Note: multiplying columns by `G^T` where `G = [c s; -s c]` satisfies `(G M) G^T` invariance.
#[inline]
pub(crate) fn apply_right_givens<T: Scalar>(
    m: &mut [T],
    n: usize,
    i: usize,
    j: usize,
    row_end: usize,
    c: T,
    s: T,
) {
    for row in 0..row_end {
        let a = m[mat_idx(row, i, n)];
        let b = m[mat_idx(row, j, n)];
        m[mat_idx(row, i, n)] = c * a + s * b;
        m[mat_idx(row, j, n)] = -s * a + c * b;
    }
}

/// Applies a left rotation to `(s, t)` and accumulates `Q <- Q * G^T` so `Q S Z^T = A`.
#[inline]
pub(crate) fn rot_left<T: Scalar>(
    s_mat: &mut [T],
    t_mat: &mut [T],
    q_orth: &mut Option<&mut [T]>,
    n: usize,
    rows: (usize, usize),
    col_start: usize,
    rot: (T, T),
) {
    let (i, j) = rows;
    let (c, sn) = rot;
    apply_left_givens(s_mat, n, i, j, col_start, c, sn);
    apply_left_givens(t_mat, n, i, j, col_start, c, sn);
    if let Some(q) = q_orth.as_deref_mut() {
        apply_right_givens(q, n, i, j, n, c, sn);
    }
}

/// Applies a right rotation to `(s, t)` and accumulates `Z <- Z * G^T` so `Q S Z^T = A`.
#[inline]
pub(crate) fn rot_right<T: Scalar>(
    s_mat: &mut [T],
    t_mat: &mut [T],
    z_orth: &mut Option<&mut [T]>,
    n: usize,
    cols: (usize, usize),
    row_end: usize,
    rot: (T, T),
) {
    let (i, j) = cols;
    let (c, sn) = rot;
    apply_right_givens(s_mat, n, i, j, row_end, c, sn);
    apply_right_givens(t_mat, n, i, j, row_end, c, sn);
    if let Some(z) = z_orth.as_deref_mut() {
        apply_right_givens(z, n, i, j, n, c, sn);
    }
}

/// Reduces `(s_mat, t_mat)` to `(upper Hessenberg, upper triangular)` preserving `Q S Z^T = A`.
pub(crate) fn reduce_hessenberg_triangular<T: Scalar>(
    s_mat: &mut [T],
    t_mat: &mut [T],
    q_orth: &mut Option<&mut [T]>,
    z_orth: &mut Option<&mut [T]>,
    n: usize,
) {
    // 1. Reduce T to upper triangular via left Givens rotations.
    for col in 0..n {
        for row in ((col + 1)..n).rev() {
            let b = t_mat[mat_idx(row, col, n)];
            if b == T::ZERO {
                continue;
            }
            let a = t_mat[mat_idx(row - 1, col, n)];
            let (c, sn) = givens(a, b);
            rot_left(s_mat, t_mat, q_orth, n, (row - 1, row), 0, (c, sn));
            t_mat[mat_idx(row, col, n)] = T::ZERO;
        }
    }
    // 2. Reduce S to upper Hessenberg while preserving T upper triangular.
    if n <= 2 {
        return;
    }
    for col in 0..(n - 2) {
        for row in ((col + 2)..n).rev() {
            let b = s_mat[mat_idx(row, col, n)];
            if b == T::ZERO {
                continue;
            }
            let a = s_mat[mat_idx(row - 1, col, n)];
            let (c, sn) = givens(a, b);
            rot_left(s_mat, t_mat, q_orth, n, (row - 1, row), col, (c, sn));
            s_mat[mat_idx(row, col, n)] = T::ZERO;

            // Chase fill-in T[row, row - 1] back to zero with a right rotation.
            let t_fill = t_mat[mat_idx(row, row - 1, n)];
            if t_fill != T::ZERO {
                let t_diag = t_mat[mat_idx(row, row, n)];
                let (cz, sz) = givens(t_diag, -t_fill);
                rot_right(s_mat, t_mat, z_orth, n, (row - 1, row), n, (cz, sz));
                t_mat[mat_idx(row, row - 1, n)] = T::ZERO;
            }
        }
    }
}

/// Scrubs negligible subdiagonals of `S` and tiny diagonals of `T`.
pub(crate) fn scrub_qz<T: Scalar>(
    s_mat: &mut [T],
    t_mat: &mut [T],
    n: usize,
    m: usize,
    norm_s: T,
    norm_t: T,
) {
    let eps = T::EPSILON;
    let floor_s = norm_s * eps;
    let floor_t = norm_t * eps;
    for i in 1..=m {
        let diag = s_mat[mat_idx(i - 1, i - 1, n)].abs() + s_mat[mat_idx(i, i, n)].abs();
        let tol = (eps * diag).max(floor_s);
        if s_mat[mat_idx(i, i - 1, n)].abs() <= tol {
            s_mat[mat_idx(i, i - 1, n)] = T::ZERO;
        }
    }
    for i in 0..=m {
        if t_mat[mat_idx(i, i, n)].abs() <= floor_t {
            t_mat[mat_idx(i, i, n)] = T::ZERO;
        }
    }
}

/// Pushes a zero diagonal `T[k, k] == 0` down to `T[m, m]` and deflates `S[m, m-1]`.
pub(crate) fn deflate_infinite_eigenvalue<T: Scalar>(
    s_mat: &mut [T],
    t_mat: &mut [T],
    q_orth: &mut Option<&mut [T]>,
    z_orth: &mut Option<&mut [T]>,
    n: usize,
    range: (usize, usize, usize),
) {
    let (l, k, m) = range;
    for j in k..m {
        let a = t_mat[mat_idx(j, j + 1, n)];
        let b = t_mat[mat_idx(j + 1, j + 1, n)];
        let (c, sn) = givens(a, b);
        rot_left(s_mat, t_mat, q_orth, n, (j, j + 1), 0, (c, sn));
        t_mat[mat_idx(j + 1, j + 1, n)] = T::ZERO;
        if j > l {
            let s_a = s_mat[mat_idx(j + 1, j, n)];
            let s_b = s_mat[mat_idx(j + 1, j - 1, n)];
            let (cz, sz) = givens(s_a, -s_b);
            rot_right(s_mat, t_mat, z_orth, n, (j - 1, j), n, (cz, sz));
            s_mat[mat_idx(j + 1, j - 1, n)] = T::ZERO;
        }
    }
    if m > l {
        let s_a = s_mat[mat_idx(m, m, n)];
        let s_b = s_mat[mat_idx(m, m - 1, n)];
        let (cz, sz) = givens(s_a, -s_b);
        rot_right(s_mat, t_mat, z_orth, n, (m - 1, m), n, (cz, sz));
        s_mat[mat_idx(m, m - 1, n)] = T::ZERO;
    }
}

/// Splits a 2x2 block `(l, l+1)` into two 1x1 blocks if its generalized eigenvalues are real.
pub(crate) fn split_real_2x2_qz<T: Scalar>(
    s_mat: &mut [T],
    t_mat: &mut [T],
    q_orth: &mut Option<&mut [T]>,
    z_orth: &mut Option<&mut [T]>,
    n: usize,
    l: usize,
) {
    let s11 = s_mat[mat_idx(l, l, n)];
    let s12 = s_mat[mat_idx(l, l + 1, n)];
    let s21 = s_mat[mat_idx(l + 1, l, n)];
    let s22 = s_mat[mat_idx(l + 1, l + 1, n)];
    let t11 = t_mat[mat_idx(l, l, n)];
    let t12 = t_mat[mat_idx(l, l + 1, n)];
    let t22 = t_mat[mat_idx(l + 1, l + 1, n)];

    let scale_s = s11.abs().max(s12.abs()).max(s21.abs()).max(s22.abs());
    let scale_t = t11.abs().max(t12.abs()).max(t22.abs());
    if scale_s == T::ZERO
        || scale_t == T::ZERO
        || t11.abs() <= scale_t * T::EPSILON
        || t22.abs() <= scale_t * T::EPSILON
    {
        return;
    }
    let (s11s, s12s, s21s, s22s) = (s11 / scale_s, s12 / scale_s, s21 / scale_s, s22 / scale_s);
    let (t11s, t12s, t22s) = (t11 / scale_t, t12 / scale_t, t22 / scale_t);
    let a11 = s11s / t11s;
    let a21 = s21s / t11s;
    let a12 = (s12s - a11 * t12s) / t22s;
    let a22 = (s22s - a21 * t12s) / t22s;
    let half_diff = T::HALF * (a11 - a22);
    let d_scale = half_diff.abs().max(a12.abs()).max(a21.abs());
    let root = if d_scale == T::ZERO {
        T::ZERO
    } else {
        let hd = half_diff / d_scale;
        let disc = hd * hd + (a12 / d_scale) * (a21 / d_scale);
        if disc < T::ZERO {
            return;
        }
        d_scale * disc.sqrt()
    };
    let lam = T::HALF * (a11 + a22) + if half_diff >= T::ZERO { root } else { -root };

    let m11 = s11s - lam * t11s;
    let m12 = s12s - lam * t12s;
    let m22 = s22s - lam * t22s;
    let (v1, v2) = if m11.abs() + m12.abs() >= s21s.abs() + m22.abs() {
        (-m12, m11)
    } else {
        (-m22, s21s)
    };
    let (cz, sz) = givens(v1, v2);
    rot_right(s_mat, t_mat, z_orth, n, (l, l + 1), n, (cz, sz));

    let t_col = (t_mat[mat_idx(l, l, n)].abs() + t_mat[mat_idx(l + 1, l, n)].abs()) / scale_t;
    let s_col = (s_mat[mat_idx(l, l, n)].abs() + s_mat[mat_idx(l + 1, l, n)].abs()) / scale_s;
    let (cq, sq) = if t_col >= s_col {
        givens(t_mat[mat_idx(l, l, n)], t_mat[mat_idx(l + 1, l, n)])
    } else {
        givens(s_mat[mat_idx(l, l, n)], s_mat[mat_idx(l + 1, l, n)])
    };
    rot_left(s_mat, t_mat, q_orth, n, (l, l + 1), 0, (cq, sq));
    s_mat[mat_idx(l + 1, l, n)] = T::ZERO;
    t_mat[mat_idx(l + 1, l, n)] = T::ZERO;
}

fn local_bulge_scales<T: Scalar>(s_mat: &[T], t_mat: &[T], n: usize, l: usize, m: usize) -> (T, T) {
    let s_vals = [
        s_mat[mat_idx(m - 1, m - 1, n)],
        s_mat[mat_idx(m - 1, m, n)],
        s_mat[mat_idx(m, m - 1, n)],
        s_mat[mat_idx(m, m, n)],
        s_mat[mat_idx(l, l, n)],
        s_mat[mat_idx(l, l + 1, n)],
        s_mat[mat_idx(l + 1, l, n)],
        s_mat[mat_idx(l + 1, l + 1, n)],
        s_mat[mat_idx(l + 2, l + 1, n)],
    ];
    let t_vals = [
        t_mat[mat_idx(m - 1, m - 1, n)],
        t_mat[mat_idx(m - 1, m, n)],
        t_mat[mat_idx(m, m, n)],
        t_mat[mat_idx(l, l, n)],
        t_mat[mat_idx(l, l + 1, n)],
        t_mat[mat_idx(l + 1, l + 1, n)],
    ];
    let scale_s = s_vals.into_iter().fold(T::ZERO, |acc, v| acc.max(v.abs()));
    let scale_t = t_vals.into_iter().fold(T::ZERO, |acc, v| acc.max(v.abs()));
    (scale_s, scale_t)
}

/// Computes the initial 3-element bulge vector `(x, y, z)` for implicit double-shift QZ.
fn double_shift_bulge<T: Scalar>(
    s_mat: &[T],
    t_mat: &[T],
    n: usize,
    l: usize,
    m: usize,
    stall: usize,
) -> (T, T, T) {
    let (scale_s, scale_t) = local_bulge_scales(s_mat, t_mat, n, l, m);
    if scale_s == T::ZERO || scale_t == T::ZERO {
        return (T::ONE, T::ZERO, T::ZERO);
    }

    let (a11, a12, a21, a22) = if stall > 0 && stall.is_multiple_of(10) {
        let center = (s_mat[mat_idx(m, m, n)] / scale_s) / (t_mat[mat_idx(m, m, n)] / scale_t);
        let u = (s_mat[mat_idx(m, m - 1, n)].abs() / scale_s)
            / (t_mat[mat_idx(m - 1, m - 1, n)].abs() / scale_t);
        let shift = center + T::from_f64(0.75) * u;
        (shift, -T::from_f64(0.4375) * u, u, shift)
    } else {
        let t11 = t_mat[mat_idx(m - 1, m - 1, n)] / scale_t;
        let t12 = t_mat[mat_idx(m - 1, m, n)] / scale_t;
        let t22 = t_mat[mat_idx(m, m, n)] / scale_t;
        let a11 = (s_mat[mat_idx(m - 1, m - 1, n)] / scale_s) / t11;
        let a21 = (s_mat[mat_idx(m, m - 1, n)] / scale_s) / t11;
        let a12 = (s_mat[mat_idx(m - 1, m, n)] / scale_s - a11 * t12) / t22;
        let a22 = (s_mat[mat_idx(m, m, n)] / scale_s - a21 * t12) / t22;
        (a11, a12, a21, a22)
    };
    let tt11 = t_mat[mat_idx(l, l, n)] / scale_t;
    let tt12 = t_mat[mat_idx(l, l + 1, n)] / scale_t;
    let tt22 = t_mat[mat_idx(l + 1, l + 1, n)] / scale_t;
    let h11 = (s_mat[mat_idx(l, l, n)] / scale_s) / tt11;
    let h21 = (s_mat[mat_idx(l + 1, l, n)] / scale_s) / tt11;
    let h12 = (s_mat[mat_idx(l, l + 1, n)] / scale_s - h11 * tt12) / tt22;
    let h22 = (s_mat[mat_idx(l + 1, l + 1, n)] / scale_s - h21 * tt12) / tt22;
    let h32 = (s_mat[mat_idx(l + 2, l + 1, n)] / scale_s) / tt22;
    let x = (h11 - a11) * (h11 - a22) - a12 * a21 + h12 * h21;
    let y = h21 * ((h11 - a11) + (h22 - a22));
    let z = h21 * h32;
    (x, y, z)
}

/// Performs one Moler-Stewart implicit double-shift QZ bulge-chasing step on `l..=m`.
pub(crate) fn qz_double_shift_step<T: Scalar>(
    s_mat: &mut [T],
    t_mat: &mut [T],
    q_orth: &mut Option<&mut [T]>,
    z_orth: &mut Option<&mut [T]>,
    n: usize,
    range: (usize, usize),
    stall: usize,
) {
    let (l, m) = range;
    let (mut x, mut y, mut z) = double_shift_bulge(s_mat, t_mat, n, l, m, stall);
    for k in l..(m - 1) {
        // Introduce or chase bulge on rows (k, k+1, k+2) using two Givens rotations.
        if z != T::ZERO {
            let (c2, s2) = givens(y, z);
            rot_left(s_mat, t_mat, q_orth, n, (k + 1, k + 2), 0, (c2, s2));
            y = c2 * y + s2 * z;
        }
        let (c1, s1) = givens(x, y);
        rot_left(s_mat, t_mat, q_orth, n, (k, k + 1), 0, (c1, s1));

        // Restore T upper triangular: zero T[k+2, k], then T[k+2, k+1], then T[k+1, k].
        let (cz1, sz1) = givens(
            t_mat[mat_idx(k + 2, k + 2, n)],
            -t_mat[mat_idx(k + 2, k, n)],
        );
        rot_right(s_mat, t_mat, z_orth, n, (k, k + 2), n, (cz1, sz1));
        t_mat[mat_idx(k + 2, k, n)] = T::ZERO;

        let (cz2, sz2) = givens(
            t_mat[mat_idx(k + 2, k + 2, n)],
            -t_mat[mat_idx(k + 2, k + 1, n)],
        );
        rot_right(s_mat, t_mat, z_orth, n, (k + 1, k + 2), n, (cz2, sz2));
        t_mat[mat_idx(k + 2, k + 1, n)] = T::ZERO;

        let (cz3, sz3) = givens(
            t_mat[mat_idx(k + 1, k + 1, n)],
            -t_mat[mat_idx(k + 1, k, n)],
        );
        rot_right(s_mat, t_mat, z_orth, n, (k, k + 1), n, (cz3, sz3));
        t_mat[mat_idx(k + 1, k, n)] = T::ZERO;

        // Next bulge column is column k of S.
        x = s_mat[mat_idx(k + 1, k, n)];
        y = s_mat[mat_idx(k + 2, k, n)];
        z = if k + 3 <= m {
            s_mat[mat_idx(k + 3, k, n)]
        } else {
            T::ZERO
        };
        if k > l {
            s_mat[mat_idx(k + 1, k - 1, n)] = T::ZERO;
            s_mat[mat_idx(k + 2, k - 1, n)] = T::ZERO;
        }
    }
    // Final 2-row cleanup at (m-1, m).
    let (cq, sq) = givens(x, y);
    rot_left(s_mat, t_mat, q_orth, n, (m - 1, m), 0, (cq, sq));
    if m >= l + 2 {
        s_mat[mat_idx(m, m - 2, n)] = T::ZERO;
    }
    let (cz, sz) = givens(t_mat[mat_idx(m, m, n)], -t_mat[mat_idx(m, m - 1, n)]);
    rot_right(s_mat, t_mat, z_orth, n, (m - 1, m), n, (cz, sz));
    t_mat[mat_idx(m, m - 1, n)] = T::ZERO;
}
