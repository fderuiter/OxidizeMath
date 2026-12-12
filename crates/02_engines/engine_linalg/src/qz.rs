// [cite:engine_linalg]
// [cite:advanced_linear_algebra]
//! `#![no_std]` generalized real Schur (`QZ`) decomposition ($A = Q S Z^T$, $B = Q T Z^T$)
//! and generalized eigenvalue reordering for regular and singular matrix pencils $(A, B)$.

use crate::qz_reorder::{scrub_t_diag_range, swap_adjacent_qz_blocks};
use crate::qz_steps::{
    deflate_infinite_eigenvalue, qz_double_shift_step, reduce_hessenberg_triangular, scrub_qz,
    split_real_2x2_qz,
};
use crate::scalar::Scalar;
use crate::types::{LinalgError, SolverWorkspace, check_all_finite, mat_idx};

/// Generalized eigenvalue $\lambda = (\alpha_{\mathrm{re}} + i\,\alpha_{\mathrm{im}}) / \beta$
/// of a real matrix pencil $(A, B)$. When $\beta = 0$, the eigenvalue is infinite ($\lambda = \infty$).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeneralizedEigenvalue<T: Scalar> {
    /// Real part of numerator $\alpha$.
    pub alpha_re: T,
    /// Imaginary part of numerator $\alpha$.
    pub alpha_im: T,
    /// Real denominator $\beta \ge 0$ (`0` denotes an infinite eigenvalue).
    pub beta: T,
}

impl<T: Scalar> GeneralizedEigenvalue<T> {
    /// Returns the finite modulus $|\alpha| / |\beta|$, or `None` when $\beta = 0$ (infinite eigenvalue).
    #[inline]
    #[must_use]
    pub fn modulus(&self) -> Option<T> {
        let abs_b = self.beta.abs();
        if abs_b == T::ZERO {
            return None;
        }
        let ratio = self.alpha_re.hypot(self.alpha_im) / abs_b;
        if ratio.is_finite() { Some(ratio) } else { None }
    }

    /// Returns `true` if $|\lambda| \le 1 + \mathrm{tol}$ (discrete-time stable eigenvalue).
    #[inline]
    #[must_use]
    pub fn is_stable(&self, tol: T) -> bool {
        let abs_b = self.beta.abs();
        if abs_b == T::ZERO {
            return false;
        }
        let abs_a = self.alpha_re.hypot(self.alpha_im);
        abs_a <= abs_b * (T::ONE + tol)
    }
}

/// Workspace scalar (`T`) element count required by [`qz_schur`] for an `n x n` matrix pencil.
#[inline]
#[must_use]
pub const fn qz_schur_workspace_len(n: usize) -> usize {
    n
}

/// Workspace scalar (`T`) element count required by [`qz_reorder_by`] / [`qz_reorder_stable`].
#[inline]
#[must_use]
pub const fn qz_reorder_workspace_len(_n: usize) -> usize {
    0
}

fn init_identity<T: Scalar>(mat: &mut [T], n: usize) {
    mat.fill(T::ZERO);
    for i in 0..n {
        mat[mat_idx(i, i, n)] = T::ONE;
    }
}

fn max_abs<T: Scalar>(slice: &[T]) -> T {
    let mut acc = T::ZERO;
    for &v in slice {
        acc = acc.max(v.abs());
    }
    acc
}

fn find_unreduced_start<T: Scalar>(s_mat: &[T], n: usize, m: usize) -> usize {
    let mut l = m;
    while l > 0 && s_mat[mat_idx(l, l - 1, n)] != T::ZERO {
        l -= 1;
    }
    l
}

fn solve_scaled_2x2_disc<T: Scalar>(half_diff: T, a12: T, a21: T) -> (bool, T) {
    let d_scale = half_diff.abs().max(a12.abs()).max(a21.abs());
    if d_scale == T::ZERO {
        return (true, T::ZERO);
    }
    let hd = half_diff / d_scale;
    let disc = hd * hd + (a12 / d_scale) * (a21 / d_scale);
    if disc >= T::ZERO {
        (true, d_scale * disc.sqrt())
    } else {
        (false, d_scale * (-disc).sqrt())
    }
}

#[inline]
fn gen_eig<T: Scalar>(alpha_re: T, alpha_im: T, beta: T) -> GeneralizedEigenvalue<T> {
    GeneralizedEigenvalue {
        alpha_re,
        alpha_im,
        beta,
    }
}

fn extract_singular_2x2_qz<T: Scalar>(
    s: (T, T, T, T),
    t: (T, T, T),
    scale_t: T,
    t_tol: T,
    zero_diag: (bool, bool),
) -> (GeneralizedEigenvalue<T>, GeneralizedEigenvalue<T>) {
    let (s11, s12, s21, s22) = s;
    let (t11, t12, t22) = t;
    let (t11_zero, t22_zero) = zero_diag;
    let scale_s = s11.abs().max(s12.abs()).max(s21.abs()).max(s22.abs());
    if scale_t <= t_tol || scale_s == T::ZERO {
        return (
            gen_eig(s11, T::ZERO, T::ZERO),
            gen_eig(s22, T::ZERO, T::ZERO),
        );
    }
    let (s11s, s12s, s21s, s22s) = (s11 / scale_s, s12 / scale_s, s21 / scale_s, s22 / scale_s);
    let t11s = if t11_zero { T::ZERO } else { t11 / scale_t };
    let t12s = if t12.abs() <= t_tol {
        T::ZERO
    } else {
        t12 / scale_t
    };
    let t22s = if t22_zero { T::ZERO } else { t22 / scale_t };
    let alpha_s = s11s * s22s - s12s * s21s;
    let beta_s = s11s * t22s + s22s * t11s - s21s * t12s;
    let beta_scale =
        (s11s.abs() * t22s.abs() + s22s.abs() * t11s.abs() + s21s.abs() * t12s.abs()).max(T::ONE);
    if beta_s.abs() <= T::EPSILON * beta_scale {
        return (
            gen_eig(s11, T::ZERO, T::ZERO),
            gen_eig(s22, T::ZERO, T::ZERO),
        );
    }
    let (ar, b) = if beta_s < T::ZERO {
        (-scale_s * alpha_s, -scale_t * beta_s)
    } else {
        (scale_s * alpha_s, scale_t * beta_s)
    };
    let inf_alpha = if t11_zero && !t22_zero { s11 } else { s22 };
    (
        gen_eig(ar, T::ZERO, b),
        gen_eig(inf_alpha, T::ZERO, T::ZERO),
    )
}

fn extract_2x2_qz_eigenvalues<T: Scalar>(
    s_mat: &[T],
    t_mat: &[T],
    n: usize,
    i: usize,
    t_floor: T,
) -> (GeneralizedEigenvalue<T>, GeneralizedEigenvalue<T>) {
    let s11 = s_mat[mat_idx(i, i, n)];
    let s12 = s_mat[mat_idx(i, i + 1, n)];
    let s21 = s_mat[mat_idx(i + 1, i, n)];
    let s22 = s_mat[mat_idx(i + 1, i + 1, n)];
    let t11 = t_mat[mat_idx(i, i, n)];
    let t12 = t_mat[mat_idx(i, i + 1, n)];
    let t22 = t_mat[mat_idx(i + 1, i + 1, n)];
    let scale_t = t11.abs().max(t12.abs()).max(t22.abs());
    let t_tol = (scale_t * T::EPSILON).max(t_floor);
    let t11_zero = t11.abs() <= t_tol;
    let t22_zero = t22.abs() <= t_tol;
    if scale_t <= t_tol || t11_zero || t22_zero {
        return extract_singular_2x2_qz(
            (s11, s12, s21, s22),
            (t11, t12, t22),
            scale_t,
            t_tol,
            (t11_zero, t22_zero),
        );
    }
    let (t11s, t12s, t22s) = (t11 / scale_t, t12 / scale_t, t22 / scale_t);
    let beta_s = t11s.abs().sqrt() * t22s.abs().sqrt();
    let beta = scale_t * beta_s;
    let scale_s = s11.abs().max(s12.abs()).max(s21.abs()).max(s22.abs());
    if scale_s == T::ZERO {
        let zero = gen_eig(T::ZERO, T::ZERO, beta);
        return (zero, zero);
    }
    let a11 = (s11 / scale_s) / t11s;
    let a21 = (s21 / scale_s) / t11s;
    let a12 = (s12 / scale_s - a11 * t12s) / t22s;
    let a22 = (s22 / scale_s - a21 * t12s) / t22s;
    let re = T::HALF * (a11 + a22);
    let (is_real, spread) = solve_scaled_2x2_disc(T::HALF * (a11 - a22), a12, a21);
    if is_real {
        (
            gen_eig(scale_s * ((re + spread) * beta_s), T::ZERO, beta),
            gen_eig(scale_s * ((re - spread) * beta_s), T::ZERO, beta),
        )
    } else {
        let ar = scale_s * (re * beta_s);
        let ai = scale_s * (spread * beta_s);
        (gen_eig(ar, ai, beta), gen_eig(ar, -ai, beta))
    }
}

/// Extracts generalized eigenvalues from converged quasi-upper-triangular `(S, T)`.
pub fn extract_qz_eigenvalues<T: Scalar>(
    s_mat: &[T],
    t_mat: &[T],
    n: usize,
    eigvals: &mut [GeneralizedEigenvalue<T>],
) -> Result<(), LinalgError> {
    let nn = n.checked_mul(n).ok_or(LinalgError::DimensionMismatch)?;
    if s_mat.len() != nn || t_mat.len() != nn || eigvals.len() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    let t_floor = max_abs(t_mat) * T::EPSILON;
    let mut i = 0;
    while i < n {
        if i + 1 < n && s_mat[mat_idx(i + 1, i, n)] != T::ZERO {
            let (e1, e2) = extract_2x2_qz_eigenvalues(s_mat, t_mat, n, i, t_floor);
            eigvals[i] = e1;
            eigvals[i + 1] = e2;
            i += 2;
        } else {
            let s_ii = s_mat[mat_idx(i, i, n)];
            let t_ii = t_mat[mat_idx(i, i, n)];
            let (ar, b) = if t_ii.abs() <= t_floor {
                (s_ii, T::ZERO)
            } else if t_ii < T::ZERO {
                (-s_ii, -t_ii)
            } else {
                (s_ii, t_ii)
            };
            eigvals[i] = gen_eig(ar, T::ZERO, b);
            i += 1;
        }
    }
    Ok(())
}

fn run_qz_iterations<T: Scalar>(
    s_mat: &mut [T],
    t_mat: &mut [T],
    q_orth: &mut Option<&mut [T]>,
    z_orth: &mut Option<&mut [T]>,
    n: usize,
) -> Result<(), LinalgError> {
    let norm_s = max_abs(s_mat);
    let norm_t = max_abs(t_mat);
    let max_iters = 80 * n.max(1);
    let mut total_iters = 0_usize;
    let mut stall_iters = 0_usize;
    let mut m = n - 1;

    while m > 0 {
        scrub_qz(s_mat, t_mat, n, m, norm_s, norm_t);
        let l = find_unreduced_start(s_mat, n, m);
        if l == m {
            m -= 1;
            stall_iters = 0;
            continue;
        }
        if let Some(k_zero) = (l..=m).find(|&k| t_mat[mat_idx(k, k, n)] == T::ZERO) {
            deflate_infinite_eigenvalue(s_mat, t_mat, q_orth, z_orth, n, (l, k_zero, m));
            m -= 1;
            stall_iters = 0;
            continue;
        }
        if l + 1 == m {
            split_real_2x2_qz(s_mat, t_mat, q_orth, z_orth, n, l);
            m = l.saturating_sub(1);
            stall_iters = 0;
            continue;
        }
        if total_iters >= max_iters {
            return Err(LinalgError::NonConvergence);
        }
        total_iters += 1;
        stall_iters += 1;
        qz_double_shift_step(s_mat, t_mat, q_orth, z_orth, n, (l, m), stall_iters);
    }
    if n >= 2 && s_mat[mat_idx(1, 0, n)] != T::ZERO {
        split_real_2x2_qz(s_mat, t_mat, q_orth, z_orth, n, 0);
    }
    Ok(())
}

/// Computes the generalized real Schur (`QZ`) decomposition $A = Q S Z^T$, $B = Q T Z^T$
/// for a general (possibly singular-$B$) real matrix pencil $(A, B)$.
///
/// # Examples
/// ```rust
/// use engine_linalg::{
///     GeneralizedEigenvalue, LinalgWorkspace, qz_schur, qz_schur_workspace_len,
/// };
///
/// let a = [2.0_f64, 1.0, 0.0, 3.0];
/// let b = [1.0_f64, 0.5, 0.0, 0.0]; // singular B -> one finite (2.0), one infinite eigenvalue
/// let mut s = [0.0_f64; 4];
/// let mut t = [0.0_f64; 4];
/// let mut q = [0.0_f64; 4];
/// let mut z = [0.0_f64; 4];
/// let mut eigs = [GeneralizedEigenvalue { alpha_re: 0.0, alpha_im: 0.0, beta: 1.0 }; 2];
/// let mut buf = [0.0_f64; qz_schur_workspace_len(2)];
/// let mut ws = LinalgWorkspace::new(&mut buf);
/// qz_schur(&a, &b, 2, &mut s, &mut t, Some(&mut q), Some(&mut z), &mut eigs, &mut ws).unwrap();
/// assert!(eigs.iter().any(|e| e.modulus().is_none()));
/// ```
#[allow(clippy::too_many_arguments)]
pub fn qz_schur<T: Scalar>(
    a: &[T],
    b: &[T],
    n: usize,
    s_out: &mut [T],
    t_out: &mut [T],
    mut q_orth: Option<&mut [T]>,
    mut z_orth: Option<&mut [T]>,
    eigvals: &mut [GeneralizedEigenvalue<T>],
    _ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), LinalgError> {
    let nn = n.checked_mul(n).ok_or(LinalgError::DimensionMismatch)?;
    if a.len() != nn
        || b.len() != nn
        || s_out.len() != nn
        || t_out.len() != nn
        || eigvals.len() != n
    {
        return Err(LinalgError::DimensionMismatch);
    }
    if let Some(ref q) = q_orth
        && q.len() != nn
    {
        return Err(LinalgError::DimensionMismatch);
    }
    if let Some(ref z) = z_orth
        && z.len() != nn
    {
        return Err(LinalgError::DimensionMismatch);
    }
    check_all_finite(a)?;
    check_all_finite(b)?;
    if n == 0 {
        return Ok(());
    }
    s_out.copy_from_slice(a);
    t_out.copy_from_slice(b);
    if let Some(q) = q_orth.as_deref_mut() {
        init_identity(q, n);
    }
    if let Some(z) = z_orth.as_deref_mut() {
        init_identity(z, n);
    }
    if n > 1 {
        reduce_hessenberg_triangular(s_out, t_out, &mut q_orth, &mut z_orth, n);
        run_qz_iterations(s_out, t_out, &mut q_orth, &mut z_orth, n)?;
    }
    extract_qz_eigenvalues(s_out, t_out, n, eigvals)
}

fn validate_qz_reorder_inputs<T: Scalar>(
    s_mat: &[T],
    t_mat: &[T],
    q_orth: Option<&[T]>,
    z_orth: Option<&[T]>,
    n: usize,
    eigvals_len: usize,
) -> Result<(), LinalgError> {
    let nn = n.checked_mul(n).ok_or(LinalgError::DimensionMismatch)?;
    if s_mat.len() != nn || t_mat.len() != nn || eigvals_len != n {
        return Err(LinalgError::DimensionMismatch);
    }
    if let Some(q) = q_orth
        && q.len() != nn
    {
        return Err(LinalgError::DimensionMismatch);
    }
    if let Some(z) = z_orth
        && z.len() != nn
    {
        return Err(LinalgError::DimensionMismatch);
    }
    check_all_finite(s_mat)?;
    check_all_finite(t_mat)?;
    if let Some(q) = q_orth {
        check_all_finite(q)?;
    }
    if let Some(z) = z_orth {
        check_all_finite(z)?;
    }
    Ok(())
}

/// Reorders a converged generalized real Schur form `(S, T, Q, Z)` in place so that all
/// diagonal blocks satisfying `select(eig)` appear in the top-left `k x k` sub-pencil.
///
/// Returns the number `k` of selected eigenvalues moved to the top-left.
#[allow(clippy::too_many_arguments)]
pub fn qz_reorder_by<T: Scalar, F>(
    s_mat: &mut [T],
    t_mat: &mut [T],
    mut q_orth: Option<&mut [T]>,
    mut z_orth: Option<&mut [T]>,
    n: usize,
    eigvals: &mut [GeneralizedEigenvalue<T>],
    mut select: F,
    _ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<usize, LinalgError>
where
    F: FnMut(&GeneralizedEigenvalue<T>) -> bool,
{
    validate_qz_reorder_inputs(
        s_mat,
        t_mat,
        q_orth.as_deref(),
        z_orth.as_deref(),
        n,
        eigvals.len(),
    )?;
    let floor_t = max_abs(t_mat) * T::EPSILON;
    extract_qz_eigenvalues(s_mat, t_mat, n, eigvals)?;
    let mut top = 0_usize;
    let mut cur = 0_usize;
    while cur < n {
        let cur_sz = if cur + 1 < n && s_mat[mat_idx(cur + 1, cur, n)] != T::ZERO {
            2
        } else {
            1
        };
        if select(&eigvals[cur]) {
            let mut pos = cur;
            while pos > top {
                let prev_sz = if pos >= 2 && s_mat[mat_idx(pos - 1, pos - 2, n)] != T::ZERO {
                    2
                } else {
                    1
                };
                let prev_start = pos - prev_sz;
                swap_adjacent_qz_blocks(
                    s_mat,
                    t_mat,
                    &mut q_orth,
                    &mut z_orth,
                    n,
                    (prev_start, prev_sz, cur_sz),
                    floor_t,
                )?;
                pos = prev_start;
            }
            top += cur_sz;
        }
        cur += cur_sz;
    }
    scrub_t_diag_range(t_mat, n, 0, n, floor_t);
    extract_qz_eigenvalues(s_mat, t_mat, n, eigvals)?;
    Ok(top)
}

/// Reorders a converged generalized real Schur form so discrete-time stable eigenvalues
/// ($|\lambda| \le 1 + \mathrm{tol}$) appear in the top-left `n_stable x n_stable` block.
#[allow(clippy::too_many_arguments)]
pub fn qz_reorder_stable<T: Scalar>(
    s_mat: &mut [T],
    t_mat: &mut [T],
    q_orth: Option<&mut [T]>,
    z_orth: Option<&mut [T]>,
    n: usize,
    tol: T,
    eigvals: &mut [GeneralizedEigenvalue<T>],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<usize, LinalgError> {
    qz_reorder_by(
        s_mat,
        t_mat,
        q_orth,
        z_orth,
        n,
        eigvals,
        |e| e.is_stable(tol),
        ws,
    )
}
