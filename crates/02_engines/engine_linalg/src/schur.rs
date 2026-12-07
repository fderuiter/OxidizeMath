// [cite:engine_linalg]
// [cite:advanced_linear_algebra]
//! `#![no_std]` real Schur decomposition ($A = Q T Q^T$) and general real-matrix complex
//! eigensolver via Householder Hessenberg reduction and Francis implicit double-shift QR iterations.

use crate::scalar::{Complex, Scalar};
use crate::schur_francis::{
    extract_quasi_triangular_eigenvalues, francis_double_shift_step, reduce_to_hessenberg,
    scrub_subdiagonal, split_real_2x2_block,
};
use crate::types::{LinalgError, SolverWorkspace, carve_scalars, check_all_finite, mat_idx};

/// Workspace scalar (`T`) element count required by [`real_schur_francis`] for an `n x n` matrix.
/// `[cite:engine_linalg]`
#[inline]
#[must_use]
pub const fn real_schur_workspace_len(n: usize) -> usize {
    n
}

/// Workspace scalar (`T`) element count required by [`real_eigenvalues_francis`] for an `n x n` matrix.
/// `[cite:engine_linalg]`
#[inline]
#[must_use]
pub const fn real_eigenvalues_workspace_len(n: usize) -> usize {
    n * n + n
}

fn find_unreduced_start<T: Scalar>(h: &[T], n: usize, m: usize) -> usize {
    let mut l = m;
    while l > 0 && h[mat_idx(l, l - 1, n)] != T::ZERO {
        l -= 1;
    }
    l
}

fn run_francis_qr_loop<T: Scalar>(
    t_schur: &mut [T],
    mut q_orth: Option<&mut [T]>,
    n: usize,
) -> Result<(), LinalgError> {
    let mut norm_h = T::ZERO;
    for &val in t_schur.iter() {
        norm_h = norm_h.max(val.abs());
    }
    let max_total_iters = 60 * n;
    let mut total_iters = 0_usize;
    let mut stall_iters = 0_usize;
    let mut m = n - 1;

    while m > 0 {
        scrub_subdiagonal(t_schur, n, 0, m, norm_h);
        let l = find_unreduced_start(t_schur, n, m);
        if l == m {
            m -= 1;
            stall_iters = 0;
            continue;
        }
        if l + 1 == m {
            split_real_2x2_block(t_schur, q_orth.as_deref_mut(), n, l);
            m = l.saturating_sub(1);
            stall_iters = 0;
            continue;
        }
        if total_iters >= max_total_iters {
            return Err(LinalgError::NonConvergence);
        }
        total_iters += 1;
        stall_iters += 1;
        francis_double_shift_step(t_schur, q_orth.as_deref_mut(), n, l, m, stall_iters, norm_h);
    }
    if n >= 2 && t_schur[mat_idx(1, 0, n)] != T::ZERO {
        split_real_2x2_block(t_schur, q_orth, n, 0);
    }
    Ok(())
}

/// Computes the real Schur decomposition $A = Q T Q^T$ and all complex eigenvalues of a general
/// row-major real `n x n` matrix `a` via Householder Hessenberg reduction and Francis double-shift QR.
/// `[cite:advanced_linear_algebra]`
///
/// ## Mathematical Formulation
/// Reduces $A \in \mathbb{R}^{n \times n}$ to upper Hessenberg form $H = Q_0^T A Q_0$ in $n - 2$
/// Householder reflections, then drives subdiagonal entries to zero via Francis (1961) implicit
/// double-shift QR bulge-chasing steps so $A = Q T Q^T$ where $Q^T Q = I_n$ and $T$ is real
/// quasi-upper-triangular ($1 \times 1$ real blocks and $2 \times 2$ complex-conjugate blocks).
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(n^3)$ ($\approx 10 n^3$ flops without $Q$, $\approx 25 n^3$ flops with $Q$).
/// - **Space**: `n` scalar elements carved from `ws` (`0` heap allocations).
///
/// ## Error Bounds & Conditioning
/// Orthogonal similarity steps guarantee backward stability $\|A - Q T Q^T\|_F \le \mathcal{O}(n \varepsilon \|A\|_F)$
/// with exceptional Wilkinson-LAPACK shifts preventing stagnation on cyclic and skew-symmetric matrices.
///
/// # Examples
/// ```rust
/// use engine_linalg::{
///     LinalgWorkspace, real_schur_francis, real_schur_workspace_len,
/// };
/// use engine_linalg::scalar::Complex;
///
/// // 90-degree rotation matrix with eigenvalues +-i
/// let a = [0.0_f64, -1.0, 1.0, 0.0];
/// let mut t_schur = [0.0_f64; 4];
/// let mut q_orth = [0.0_f64; 4];
/// let mut eigvals = [Complex::new(0.0, 0.0); 2];
/// let mut buf = [0.0_f64; real_schur_workspace_len(2)];
/// let mut ws = LinalgWorkspace::new(&mut buf);
/// real_schur_francis(&a, 2, &mut t_schur, Some(&mut q_orth), &mut eigvals, &mut ws).unwrap();
/// assert!(eigvals[0].re.abs() < 1.0e-12 && (eigvals[0].im.abs() - 1.0).abs() < 1.0e-12);
/// ```
pub fn real_schur_francis<T: Scalar>(
    a: &[T],
    n: usize,
    t_schur: &mut [T],
    mut q_orth: Option<&mut [T]>,
    eigvals: &mut [Complex<T>],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), LinalgError> {
    if n.checked_mul(n) != Some(a.len()) || t_schur.len() != a.len() || eigvals.len() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    if let Some(q) = q_orth.as_deref()
        && q.len() != a.len()
    {
        return Err(LinalgError::DimensionMismatch);
    }
    check_all_finite(a)?;
    if n == 0 {
        return Ok(());
    }
    t_schur.copy_from_slice(a);
    if let Some(q) = q_orth.as_deref_mut() {
        q.fill(T::ZERO);
        for i in 0..n {
            q[mat_idx(i, i, n)] = T::ONE;
        }
    }
    if n == 1 {
        eigvals[0] = Complex::new(t_schur[0], T::ZERO);
        return Ok(());
    }

    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let v_scratch = carve_scalars::<T>(&mut cur, real_schur_workspace_len(n))?;
    reduce_to_hessenberg(t_schur, q_orth.as_deref_mut(), v_scratch, n);
    run_francis_qr_loop(t_schur, q_orth, n)?;
    extract_quasi_triangular_eigenvalues(t_schur, n, eigvals);
    Ok(())
}

/// Computes all complex eigenvalues of a general real row-major `n x n` matrix `a` via
/// Householder Hessenberg reduction and Francis double-shift QR without accumulating $Q$.
/// `[cite:advanced_linear_algebra]`
///
/// # Examples
/// ```rust
/// use engine_linalg::{
///     LinalgWorkspace, real_eigenvalues_francis, real_eigenvalues_workspace_len,
/// };
/// use engine_linalg::scalar::Complex;
///
/// let a = [-2.0_f64, 1.0, 0.0, -3.0];
/// let mut eigvals = [Complex::new(0.0, 0.0); 2];
/// let mut buf = [0.0_f64; real_eigenvalues_workspace_len(2)];
/// let mut ws = LinalgWorkspace::new(&mut buf);
/// real_eigenvalues_francis(&a, 2, &mut eigvals, &mut ws).unwrap();
/// assert!(eigvals.iter().all(|z| z.re < 0.0 && z.im.abs() < 1.0e-12));
/// ```
pub fn real_eigenvalues_francis<T: Scalar>(
    a: &[T],
    n: usize,
    eigvals: &mut [Complex<T>],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), LinalgError> {
    if n.checked_mul(n) != Some(a.len()) || eigvals.len() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    if n == 0 {
        check_all_finite(a)?;
        return Ok(());
    }
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let t_work = carve_scalars::<T>(&mut cur, n * n)?;
    let mut rest_ws = cur.into_arena();
    real_schur_francis(a, n, t_work, None, eigvals, &mut rest_ws)
}
