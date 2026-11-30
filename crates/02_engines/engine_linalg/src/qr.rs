#![cfg_attr(any(), verified(opt_out = "no_std_engine"))]
// [cite:engine_linalg]
// [cite:advanced_linear_algebra]
//! Householder QR with column pivoting ($A P = Q R$), contrast variance solvers, and streaming Givens QR.

use crate::scalar::Scalar;
use crate::types::{LinalgError, SolverWorkspace, carve_scalars, check_all_finite, mat_idx};

/// Workspace scalar capacity required by [`qr_factor_pivoted`] for an `m x n` matrix.
/// `[cite:engine_linalg]`
#[inline]
pub const fn qr_factor_workspace_len(n: usize) -> usize {
    n
}

/// Workspace scalar capacity required by [`qr_solve_least_squares`] for an `m x n` matrix.
/// `[cite:engine_linalg]`
#[inline]
pub const fn qr_least_squares_workspace_len(m: usize, n: usize) -> usize {
    let k = if m < n { m } else { n };
    m * n + k + m + n
}

fn swap_cols<T: Scalar>(mat: &mut [T], m: usize, n: usize, c1: usize, c2: usize) {
    if c1 == c2 {
        return;
    }
    for r in 0..m {
        mat.swap(mat_idx(r, c1, n), mat_idx(r, c2, n));
    }
}

fn col_norm_from_row<T: Scalar>(mat: &[T], m: usize, n: usize, col: usize, start_row: usize) -> T {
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

fn apply_householder_col<T: Scalar>(qr: &mut [T], m: usize, n: usize, k: usize, tau_k: T) {
    if tau_k == T::ZERO {
        return;
    }
    for j in (k + 1)..n {
        let mut dot = qr[mat_idx(k, j, n)];
        for i in (k + 1)..m {
            dot += qr[mat_idx(i, k, n)] * qr[mat_idx(i, j, n)];
        }
        let factor = tau_k * dot;
        qr[mat_idx(k, j, n)] -= factor;
        for i in (k + 1)..m {
            let v_i = qr[mat_idx(i, k, n)];
            qr[mat_idx(i, j, n)] -= factor * v_i;
        }
    }
}

fn qr_pivot_and_reflect<T: Scalar>(
    qr: &mut [T],
    m: usize,
    n: usize,
    k: usize,
    col_perm: &mut [usize],
    col_norms: &mut [T],
) -> T {
    let mut best_c = k;
    let mut best_norm = col_norms[k];
    for (c, &cn) in col_norms.iter().enumerate().take(n).skip(k + 1) {
        if cn > best_norm {
            best_norm = cn;
            best_c = c;
        }
    }
    if best_c != k {
        swap_cols(qr, m, n, k, best_c);
        col_perm.swap(k, best_c);
        col_norms.swap(k, best_c);
    }

    let tail_norm = if k + 1 < m {
        col_norm_from_row(qr, m, n, k, k + 1)
    } else {
        T::ZERO
    };
    let tau_k = if tail_norm == T::ZERO {
        T::ZERO
    } else {
        let norm_x = col_norm_from_row(qr, m, n, k, k);
        let x0 = qr[mat_idx(k, k, n)];
        let alpha = -norm_x.copysign(x0);
        let v0 = x0 - alpha;
        let tk = -v0 / alpha;
        qr[mat_idx(k, k, n)] = alpha;
        for i in (k + 1)..m {
            qr[mat_idx(i, k, n)] /= v0;
        }
        apply_householder_col(qr, m, n, k, tk);
        tk
    };

    for (c, slot) in col_norms.iter_mut().enumerate().take(n).skip(k + 1) {
        *slot = if k + 1 < m {
            col_norm_from_row(qr, m, n, c, k + 1)
        } else {
            T::ZERO
        };
    }
    tau_k
}

/// Factors row-major `qr` (`m x n`) in-place as $A P = Q R$ via Householder QR with column pivoting.
///
/// Stores implicit unit-lower Householder vectors below the diagonal of `qr`, upper-triangular $R$
/// on and above the diagonal, reflector scalars in `tau` (`min(m, n)`), and column permutation
/// indices in `col_perm` (`n`). Returns the numerical rank estimated from $|R_{ii}|$.
/// `[cite:engine_linalg]`
pub fn qr_factor_pivoted<T: Scalar>(
    qr: &mut [T],
    m: usize,
    n: usize,
    tau: &mut [T],
    col_perm: &mut [usize],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<usize, LinalgError> {
    let k_max = m.min(n);
    if m.checked_mul(n) != Some(qr.len()) || tau.len() < k_max || col_perm.len() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    check_all_finite(qr)?;
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let col_norms = carve_scalars::<T>(&mut cur, qr_factor_workspace_len(n))?;
    for j in 0..n {
        col_perm[j] = j;
        col_norms[j] = col_norm_from_row(qr, m, n, j, 0);
    }
    for (k, tau_slot) in tau.iter_mut().enumerate().take(k_max) {
        *tau_slot = qr_pivot_and_reflect(qr, m, n, k, col_perm, col_norms);
    }

    if k_max == 0 {
        return Ok(0);
    }
    let r00 = qr[mat_idx(0, 0, n)].abs();
    if r00 == T::ZERO {
        return Ok(0);
    }
    let rank_tol = T::from_usize(m.max(n)) * T::EPSILON * r00;
    let mut rank = 0;
    while rank < k_max && qr[mat_idx(rank, rank, n)].abs() > rank_tol {
        rank += 1;
    }
    Ok(rank)
}

/// Applies $Q^T$ in-place to `y` (`len == m`) using reflectors from [`qr_factor_pivoted`].
/// `[cite:engine_linalg]`
pub fn qr_apply_qt<T: Scalar>(
    qr: &[T],
    m: usize,
    n: usize,
    tau: &[T],
    y: &mut [T],
) -> Result<(), LinalgError> {
    let k_max = m.min(n);
    if m.checked_mul(n) != Some(qr.len()) || tau.len() < k_max || y.len() != m {
        return Err(LinalgError::DimensionMismatch);
    }
    check_all_finite(y)?;

    for k in 0..k_max {
        let tau_k = tau[k];
        if tau_k == T::ZERO {
            continue;
        }
        let mut dot = y[k];
        for i in (k + 1)..m {
            dot += qr[mat_idx(i, k, n)] * y[i];
        }
        let factor = tau_k * dot;
        y[k] -= factor;
        for i in (k + 1)..m {
            y[i] -= factor * qr[mat_idx(i, k, n)];
        }
    }
    Ok(())
}

/// Solves $R_{0..\text{rank}, 0..\text{rank}} z = (Q^T b)_{0..\text{rank}}$ and unpermutes $x = P z$.
///
/// Reference: Golub & Van Loan (2013), *Matrix Computations*, DOI: 10.56021/9781421407944;
/// [`docs/math_specs/engine_linalg.md`](../../../../docs/math_specs/engine_linalg.md). `[cite:engine_linalg]`
///
/// # Stability
/// Truncates trailing zero/near-zero rows beyond `rank` and back-substitutes on the leading
/// column-pivoted upper-triangular block $R_{11}$ without forming normal equations.
///
/// # Domain of Validity
/// Requires `qr.len() == m * n`, `col_perm.len() == n`, `qt_b.len() >= rank`, `x.len() == n`,
/// `z_work.len() >= n`, `rank <= m.min(n)`, and non-zero leading diagonal $R_{ii} \ne 0$ for `i < rank`.
pub fn qr_solve_r_pivoted<T: Scalar>(
    qr: &[T],
    dims: (usize, usize),
    rank: usize,
    col_perm: &[usize],
    qt_b: &[T],
    x: &mut [T],
    z_work: &mut [T],
) -> Result<(), LinalgError> {
    let (m, n) = dims;
    if m.checked_mul(n) != Some(qr.len())
        || col_perm.len() != n
        || qt_b.len() < rank
        || x.len() != n
        || z_work.len() < n
        || rank > m.min(n)
    {
        return Err(LinalgError::DimensionMismatch);
    }
    z_work[..n].fill(T::ZERO);
    for i in (0..rank).rev() {
        let mut sum = qt_b[i];
        for (j, &zj) in z_work.iter().enumerate().take(rank).skip(i + 1) {
            sum -= qr[mat_idx(i, j, n)] * zj;
        }
        let diag = qr[mat_idx(i, i, n)];
        if diag == T::ZERO {
            return Err(LinalgError::SingularMatrix);
        }
        z_work[i] = sum / diag;
    }
    x.fill(T::ZERO);
    for j in 0..n {
        x[col_perm[j]] = z_work[j];
    }
    Ok(())
}

/// Computes $c^T (A^T A)^{-1} c = \| R^{-T} (P^T c) \|_2^2$ directly from pivoted QR without forming $A^T A$.
///
/// Reference: Golub & Van Loan (2013), DOI: 10.56021/9781421407944;
/// [`docs/math_specs/engine_linalg.md`](../../../../docs/math_specs/engine_linalg.md). `[cite:engine_linalg]`
///
/// # Stability
/// Evaluates contrast variance at condition number $\kappa_2(A)$ rather than $\kappa_2(A)^2$ by
/// forward-solving $R^T w = P^T c$ directly on the orthogonal QR factor.
///
/// # Domain of Validity
/// Requires tall/square `m >= n`, full column rank (`rank == n`), `qr.len() == m * n`,
/// `col_perm.len() == n`, finite `c` (`n`), and `w_work.len() >= n`.
pub fn qr_solve_rt_permuted<T: Scalar>(
    qr: &[T],
    m: usize,
    n: usize,
    rank: usize,
    col_perm: &[usize],
    c: &[T],
    w_work: &mut [T],
) -> Result<T, LinalgError> {
    if m < n || m.checked_mul(n) != Some(qr.len()) || col_perm.len() != n || c.len() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    if w_work.len() < n {
        return Err(LinalgError::WorkspaceTooSmall {
            required: n,
            available: w_work.len(),
        });
    }
    check_all_finite(c)?;
    if rank < n {
        return Err(LinalgError::SingularMatrix);
    }

    let mut sq_norm = T::ZERO;
    for i in 0..n {
        let mut sum = c[col_perm[i]];
        for (j, &wj) in w_work.iter().enumerate().take(i) {
            sum -= qr[mat_idx(j, i, n)] * wj;
        }
        let diag = qr[mat_idx(i, i, n)];
        if diag == T::ZERO {
            return Err(LinalgError::SingularMatrix);
        }
        let wi = sum / diag;
        w_work[i] = wi;
        sq_norm += wi * wi;
    }
    Ok(sq_norm)
}

/// Solves $\min_x \|A x - b\|_2$ via Householder QR with column pivoting ($A P = Q R$) in `ws`, returning numerical rank.
///
/// Reference: Golub & Van Loan (2013), DOI: 10.56021/9781421407944;
/// [`docs/math_specs/engine_linalg.md`](../../../../docs/math_specs/engine_linalg.md). `[cite:engine_linalg]`
///
/// # Stability
/// Unconditionally backward-stable orthogonal Householder reflectors with scaled 2-norm column
/// pivoting avoid squaring $\kappa_2(A)$ and reveal numerical rank via $|R_{ii}| > \max(m,n)\varepsilon_{\text{mach}}|R_{00}|$.
///
/// # Domain of Validity
/// Requires finite `a` (`m * n`), finite `b` (`m`), `x` (`n`), `col_perm` (`n`), and `ws` capacity
/// at least [`qr_least_squares_workspace_len`]`(m, n)`.
pub fn qr_solve_least_squares<T: Scalar>(
    a: &[T],
    m: usize,
    n: usize,
    b: &[T],
    x: &mut [T],
    col_perm: &mut [usize],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<usize, LinalgError> {
    let k_max = m.min(n);
    if m.checked_mul(n) != Some(a.len()) || b.len() != m || x.len() != n || col_perm.len() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let qr_buf = carve_scalars::<T>(&mut cur, m * n)?;
    let tau = carve_scalars::<T>(&mut cur, k_max)?;
    let qt_b = carve_scalars::<T>(&mut cur, m)?;
    let z_work = carve_scalars::<T>(&mut cur, n)?;
    let mut factor_ws = cur.reborrow();

    qr_buf.copy_from_slice(a);
    let rank = qr_factor_pivoted(qr_buf, m, n, tau, col_perm, &mut factor_ws)?;
    qt_b.copy_from_slice(b);
    qr_apply_qt(qr_buf, m, n, tau, qt_b)?;
    qr_solve_r_pivoted(qr_buf, (m, n), rank, col_perm, qt_b, x, z_work)?;
    Ok(rank)
}

#[cfg(feature = "serde")]
#[path = "qr/serde_impl.rs"]
mod serde_impl;

/// Stack-allocated streaming orthogonal Givens QR accumulator for arbitrarily tall least-squares systems.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamingQr<T: Scalar, const MAX_P: usize> {
    r: [[T; MAX_P]; MAX_P],
    qty: [T; MAX_P],
    ncols: usize,
    nrows: usize,
}

#[inline]
fn givens_update_pair<T: Scalar>(
    rjj: T,
    xj: T,
    hyp: T,
    cs: (T, T),
    bounds: (T, T),
    piv_safe: bool,
    pair: (T, T),
) -> (T, T) {
    let (c, s) = cs;
    let (lo_bound, hi_bound) = bounds;
    let (old_r, old_w) = pair;
    let col_max = old_r.abs().max(old_w.abs());
    let safe = piv_safe && (col_max == T::ZERO || (col_max > lo_bound && col_max < hi_bound));
    let new_r = c * old_r + s * old_w;
    let new_w = if safe {
        T::diff_of_products(rjj, old_w, xj, old_r) / hyp
    } else {
        T::diff_of_products(c, old_w, s, old_r)
    };
    (new_r, new_w)
}

impl<T: Scalar, const MAX_P: usize> StreamingQr<T, MAX_P> {
    /// Creates an empty `ncols`-predictor upper-triangular QR accumulator (`ncols <= MAX_P`).
    pub fn new(ncols: usize) -> Result<Self, LinalgError> {
        if ncols == 0 || ncols > MAX_P {
            return Err(LinalgError::DimensionMismatch);
        }
        Ok(Self {
            r: [[T::ZERO; MAX_P]; MAX_P],
            qty: [T::ZERO; MAX_P],
            ncols,
            nrows: 0,
        })
    }

    /// Incorporates one observation row $(a_i, b_i)$ via orthogonal Givens plane rotations.
    pub fn push_row(&mut self, row: &[T], rhs: T) -> Result<(), LinalgError> {
        if row.len() != self.ncols {
            return Err(LinalgError::DimensionMismatch);
        }
        check_all_finite(row)?;
        if !rhs.is_finite() {
            return Err(LinalgError::InvalidInput);
        }

        let mut work = [T::ZERO; MAX_P];
        work[..self.ncols].copy_from_slice(row);
        let mut y = rhs;
        let bounds = (
            T::MIN_POSITIVE.sqrt() * T::TWO,
            T::MAX_VALUE.sqrt() * T::HALF,
        );

        for j in 0..self.ncols {
            let xj = work[j];
            if xj == T::ZERO {
                continue;
            }
            let rjj = self.r[j][j];
            let hyp = rjj.hypot(xj);
            let cs = (rjj / hyp, xj / hyp);
            let piv_safe = hyp > bounds.0 && hyp < bounds.1;
            self.r[j][j] = hyp;
            for (rk, wk) in self.r[j][(j + 1)..self.ncols]
                .iter_mut()
                .zip(&mut work[(j + 1)..self.ncols])
            {
                let (nr, nw) = givens_update_pair(rjj, xj, hyp, cs, bounds, piv_safe, (*rk, *wk));
                *rk = nr;
                *wk = nw;
            }
            let (nq, ny) = givens_update_pair(rjj, xj, hyp, cs, bounds, piv_safe, (self.qty[j], y));
            self.qty[j] = nq;
            y = ny;
        }
        self.nrows += 1;
        Ok(())
    }

    /// Back-substitutes $R x = (Q^T b)_{0..p}$, returning `Err(SingularMatrix)` if underdetermined or rank-deficient.
    pub fn solve(&self, rel_tol: T) -> Result<[T; MAX_P], LinalgError> {
        if self.nrows < self.ncols {
            return Err(LinalgError::SingularMatrix);
        }
        let mut max_diag = T::ZERO;
        for i in 0..self.ncols {
            max_diag = max_diag.max(self.r[i][i].abs());
        }
        if max_diag == T::ZERO {
            return Err(LinalgError::SingularMatrix);
        }
        let thresh = rel_tol.max(T::from_usize(self.nrows) * T::EPSILON) * max_diag;
        let mut sol = [T::ZERO; MAX_P];
        for i in (0..self.ncols).rev() {
            let diag = self.r[i][i];
            if diag.abs() <= thresh {
                return Err(LinalgError::SingularMatrix);
            }
            let mut sum = self.qty[i];
            for (&rij, &sj) in self.r[i][(i + 1)..self.ncols]
                .iter()
                .zip(&sol[(i + 1)..self.ncols])
            {
                sum -= rij * sj;
            }
            sol[i] = sum / diag;
        }
        Ok(sol)
    }
}
