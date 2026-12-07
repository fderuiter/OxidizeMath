// [cite:engine_linalg]
// [cite:advanced_linear_algebra]
//! Implicit Wilkinson-shifted Golub-Kahan bidiagonal QR sweep helpers.

use crate::scalar::Scalar;
use crate::types::{LinalgError, mat_idx};

pub(super) struct BidiagQrState<'a, T> {
    pub(super) d: &'a mut [T],
    pub(super) e: &'a mut [T],
    pub(super) u: &'a mut [T],
    pub(super) v: &'a mut [T],
    pub(super) m: usize,
    pub(super) n: usize,
}

#[inline]
fn givens_cs<T: Scalar>(f: T, g: T) -> (T, T, T) {
    if g == T::ZERO {
        (T::ONE, T::ZERO, f)
    } else if f == T::ZERO {
        let sign = if g >= T::ZERO { T::ONE } else { -T::ONE };
        (T::ZERO, sign, g.abs())
    } else {
        let r = f.hypot(g);
        (f / r, g / r, r)
    }
}

#[inline]
fn apply_col_givens<T: Scalar>(
    mat: &mut [T],
    nrows: usize,
    ncols: usize,
    col_a: usize,
    col_b: usize,
    c: T,
    s: T,
) {
    for r in 0..nrows {
        let ma = mat[mat_idx(r, col_a, ncols)];
        let mb = mat[mat_idx(r, col_b, ncols)];
        mat[mat_idx(r, col_a, ncols)] = c * ma + s * mb;
        mat[mat_idx(r, col_b, ncols)] = -s * ma + c * mb;
    }
}

fn decouple_zero_diagonal<T: Scalar>(
    st: &mut BidiagQrState<'_, T>,
    p: usize,
    q: usize,
    tol: T,
) -> bool {
    for i in p..q {
        if st.d[i].abs() <= tol {
            st.d[i] = T::ZERO;
            let mut rv = st.e[i];
            st.e[i] = T::ZERO;
            for k in (i + 1)..=q {
                let (c, s, r) = givens_cs(st.d[k], rv);
                st.d[k] = r;
                if k < q {
                    rv = -s * st.e[k];
                    st.e[k] = c * st.e[k];
                }
                apply_col_givens(st.u, st.m, st.n, k, i, c, s);
            }
            return true;
        }
    }
    if st.d[q].abs() <= tol {
        st.d[q] = T::ZERO;
        let mut rv = st.e[q - 1];
        st.e[q - 1] = T::ZERO;
        for k in (p..q).rev() {
            let (c, s, r) = givens_cs(st.d[k], rv);
            st.d[k] = r;
            if k > p {
                rv = -s * st.e[k - 1];
                st.e[k - 1] = c * st.e[k - 1];
            }
            apply_col_givens(st.v, st.n, st.n, k, q, c, s);
        }
        return true;
    }
    false
}

fn wilkinson_bulge_init<T: Scalar>(st: &BidiagQrState<'_, T>, p: usize, q: usize) -> (T, T) {
    let prev_e = if q >= p + 2 { st.e[q - 2] } else { T::ZERO };
    let scale = st.d[q - 1]
        .abs()
        .max(prev_e.abs())
        .max(st.d[q].abs())
        .max(st.e[q - 1].abs())
        .max(st.d[p].abs())
        .max(st.e[p].abs());
    if scale == T::ZERO {
        return (T::ZERO, T::ZERO);
    }
    let dq1 = st.d[q - 1] / scale;
    let pe = prev_e / scale;
    let dq = st.d[q] / scale;
    let eq1 = st.e[q - 1] / scale;
    let dp = st.d[p] / scale;
    let ep = st.e[p] / scale;

    let t11 = dq1 * dq1 + pe * pe;
    let t22 = dq * dq + eq1 * eq1;
    let t12 = dq1 * eq1;
    let delta = T::HALF * (t11 - t22);
    let mu = if delta == T::ZERO {
        t22 - t12.abs()
    } else {
        let denom = delta + delta.hypot(t12).copysign(delta);
        t22 - (t12 * t12) / denom
    };
    (dp * dp - mu, dp * ep)
}

fn golub_kahan_qr_step<T: Scalar>(st: &mut BidiagQrState<'_, T>, p: usize, q: usize) {
    let (mut f, mut g) = wilkinson_bulge_init(st, p, q);
    for k in p..q {
        let (c, s, r) = givens_cs(f, g);
        if k > p {
            st.e[k - 1] = r;
        }
        f = c * st.d[k] + s * st.e[k];
        st.e[k] = -s * st.d[k] + c * st.e[k];
        g = s * st.d[k + 1];
        st.d[k + 1] = c * st.d[k + 1];
        apply_col_givens(st.v, st.n, st.n, k, k + 1, c, s);

        let (c2, s2, r2) = givens_cs(f, g);
        st.d[k] = r2;
        f = c2 * st.e[k] + s2 * st.d[k + 1];
        st.d[k + 1] = -s2 * st.e[k] + c2 * st.d[k + 1];
        if k + 1 < q {
            g = s2 * st.e[k + 1];
            st.e[k + 1] = c2 * st.e[k + 1];
        }
        apply_col_givens(st.u, st.m, st.n, k, k + 1, c2, s2);
    }
    st.e[q - 1] = f;
}

fn normalize_nonnegative_singular_values<T: Scalar>(
    st: &mut BidiagQrState<'_, T>,
) -> Result<(), LinalgError> {
    let (m, n) = (st.m, st.n);
    for j in 0..n {
        if !st.d[j].is_finite() {
            return Err(LinalgError::NonConvergence);
        }
        if st.d[j] < T::ZERO {
            st.d[j] = -st.d[j];
            for r in 0..m {
                st.u[mat_idx(r, j, n)] = -st.u[mat_idx(r, j, n)];
            }
        }
    }
    Ok(())
}

pub(super) fn run_bidiagonal_qr<T: Scalar>(
    st: &mut BidiagQrState<'_, T>,
) -> Result<(), LinalgError> {
    let n = st.n;
    if n <= 1 {
        return normalize_nonnegative_singular_values(st);
    }
    let mut b_norm = T::ZERO;
    for i in 0..n {
        b_norm = b_norm.max(st.d[i].abs());
        if i + 1 < n {
            b_norm = b_norm.max(st.e[i].abs());
        }
    }
    let zero_tol = T::EPSILON * b_norm.max(T::MIN_POSITIVE);
    let max_iter = 75 * n;
    let mut iter = 0;

    while iter < max_iter {
        for i in 0..(n - 1) {
            let thresh = T::EPSILON * (st.d[i].abs() + st.d[i + 1].abs()) + zero_tol;
            if st.e[i].abs() <= thresh {
                st.e[i] = T::ZERO;
            }
        }
        let mut q = n - 1;
        while q > 0 && st.e[q - 1] == T::ZERO {
            q -= 1;
        }
        if q == 0 {
            break;
        }
        let mut p = q;
        while p > 0 && st.e[p - 1] != T::ZERO {
            p -= 1;
        }
        iter += 1;
        if !decouple_zero_diagonal(st, p, q, zero_tol) {
            golub_kahan_qr_step(st, p, q);
        }
    }
    if iter >= max_iter && (0..(n - 1)).any(|i| st.e[i] != T::ZERO) {
        return Err(LinalgError::NonConvergence);
    }
    normalize_nonnegative_singular_values(st)
}
