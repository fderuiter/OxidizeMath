#![cfg_attr(any(), verified(opt_out = "no_std_engine"))]
// [cite:engine_linalg]
// [cite:advanced_linear_algebra]
//! Tikhonov / ridge regularization ($\min \|A x - b\|_2^2 + \lambda^2 \|x\|_2^2$) and damped normal solvers.

use crate::lu::{lu_factor_in_place, lu_solve_factored, lu_workspace_len};
use crate::scalar::Scalar;
use crate::svd_bidiag::{svd_bidiagonal, svd_bidiagonal_workspace_len};
use crate::types::{
    ByteArena, LinalgError, SolverWorkspace, carve_scalars, check_all_finite, mat_idx,
};

/// Workspace scalar capacity required by [`tikhonov_solve`] for an `m x n` matrix.
/// `[cite:engine_linalg]`
#[inline]
pub const fn tikhonov_workspace_len(m: usize, n: usize) -> usize {
    let k = if m < n { m } else { n };
    m * k + k + k * n + svd_bidiagonal_workspace_len(m, n)
}

/// Workspace scalar capacity required by [`solve_damped_normal`] for an `n x n` normal matrix.
/// `[cite:engine_linalg]`
#[inline]
pub const fn damped_normal_workspace_len(n: usize) -> usize {
    n * n + lu_workspace_len(n)
}

/// Solves Tikhonov ridge regression $\min_x \|A x - b\|_2^2 + \lambda^2 \|x\|_2^2$ via SVD filter factors.
///
/// Uses $x = \sum_i \frac{\sigma_i}{\sigma_i^2 + \lambda^2} (u_i^T b) v_i$ directly on $A$, avoiding
/// condition-number squaring in $A^T A + \lambda^2 I$.
/// Reference: Golub, Hansen, & O'Leary (1999), DOI: 10.1137/S0895479897326432;
/// [`docs/math_specs/engine_linalg.md`](../../../../docs/math_specs/engine_linalg.md). `[cite:advanced_linear_algebra]`
///
/// # Stability
/// Spectral filter weights $\sigma_i / (\sigma_i^2 + \lambda^2)$ are bounded by $1 / (2\lambda)$ for
/// $\lambda > 0$ and truncate $\sigma_i \le \max(m,n)\varepsilon_{\text{mach}}\sigma_1$ when $\lambda = 0$.
///
/// # Domain of Validity
/// Requires finite `a` (`m * n`), finite `b` (`m`), finite regularization `lambda >= 0`, `x` (`n`),
/// and `ws` capacity at least [`tikhonov_workspace_len`]`(m, n)`.
pub fn tikhonov_solve<T: Scalar>(
    a: &[T],
    m: usize,
    n: usize,
    b: &[T],
    lambda: T,
    x: &mut [T],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), LinalgError> {
    if !lambda.is_finite() || lambda < T::ZERO {
        return Err(LinalgError::InvalidInput);
    }
    if m.checked_mul(n) != Some(a.len()) || b.len() != m || x.len() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    check_all_finite(a)?;
    check_all_finite(b)?;

    let k = m.min(n);
    x.fill(T::ZERO);
    if k == 0 {
        return Ok(());
    }

    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let u = carve_scalars::<T>(&mut cur, m * k)?;
    let s = carve_scalars::<T>(&mut cur, k)?;
    let vt = carve_scalars::<T>(&mut cur, k * n)?;
    let mut inner_ws = ByteArena::new(cur.into_bytes());
    svd_bidiagonal(a, m, n, u, s, vt, &mut inner_ws)?;

    let zero_cut = T::from_usize(m.max(n)) * T::EPSILON * s[0];
    for (idx, &sigma) in s.iter().enumerate().take(k) {
        if sigma == T::ZERO || (lambda == T::ZERO && sigma <= zero_cut) {
            continue;
        }
        let scale_m = sigma.max(lambda);
        let r_sigma = sigma / scale_m;
        let r_lambda = lambda / scale_m;
        let filter = r_sigma / (r_sigma * r_sigma + r_lambda * r_lambda);
        let mut ut_b = T::ZERO;
        for (r, &br) in b.iter().enumerate().take(m) {
            ut_b += u[mat_idx(r, idx, k)] * br;
        }
        let weight = if scale_m >= T::ONE {
            (ut_b / scale_m) * filter
        } else {
            (ut_b * filter) / scale_m
        };
        for (c, xc) in x.iter_mut().enumerate().take(n) {
            *xc += weight * vt[mat_idx(idx, c, n)];
        }
    }
    Ok(())
}

fn row_col_abs_max<T: Scalar>(mat: &[T], n: usize, idx: usize) -> T {
    let mut best = T::ZERO;
    for j in 0..n {
        best = best
            .max(mat[mat_idx(idx, j, n)].abs())
            .max(mat[mat_idx(j, idx, n)].abs());
    }
    best
}

fn equilibrate_damped_system<T: Scalar>(
    damped: &mut [T],
    jtr: &[T],
    scales: &mut [T],
    scaled_rhs: &mut [T],
    n: usize,
) {
    for i in 0..n {
        let d_abs = damped[mat_idx(i, i, n)].abs();
        let base = if d_abs > T::ZERO {
            d_abs
        } else {
            row_col_abs_max(damped, n, i)
        };
        let si = if base > T::ZERO { base.sqrt() } else { T::ONE };
        scales[i] = if si.is_finite() && si > T::ZERO {
            si
        } else {
            T::ONE
        };
        scaled_rhs[i] = jtr[i] / scales[i];
    }
    for (r, sr) in scales[..n].iter().copied().enumerate() {
        for (c, sc) in scales[..n].iter().copied().enumerate() {
            let idx = mat_idx(r, c, n);
            damped[idx] = (damped[idx] / sr) / sc;
        }
    }
}

fn apply_diagonal_damping<T: Scalar>(damped: &mut [T], n: usize, damping: DampingStyle<T>) {
    for i in 0..n {
        let ii = mat_idx(i, i, n);
        let d_ii = damped[ii];
        damped[ii] = match damping {
            DampingStyle::Isotropic(lambda) => d_ii + lambda,
            DampingStyle::Marquardt { lambda, diag_floor } => {
                let base = d_ii.abs().max(diag_floor);
                d_ii + lambda * base
            }
        };
    }
}
/// Diagonal regularization strategy for [`solve_damped_normal`].
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DampingStyle<T> {
    /// Isotropic additive diagonal damping $H_{ii} + \lambda$.
    Isotropic(T),
    /// Multiplicative Marquardt diagonal damping $H_{ii} + \lambda \max(|H_{ii}|, \text{diag\_floor})$.
    Marquardt {
        /// Damping multiplier $\lambda \ge 0$.
        lambda: T,
        /// Minimum diagonal scale floor $\ge 0$.
        diag_floor: T,
    },
}

/// Solves a damped Levenberg-Marquardt / ridge normal system $(H + \lambda D) \delta = g$ via pivoted LU.
///
/// Reference: Marquardt (1963), DOI: 10.1137/0111030;
/// [`docs/math_specs/engine_linalg.md`](../../../../docs/math_specs/engine_linalg.md). `[cite:engine_linalg]`
///
/// # Stability
/// Positive diagonal shifts (`Isotropic` or scale-invariant `Marquardt` with `diag_floor`) lift
/// singular normal-matrix eigenvalues away from zero prior to partial-pivoting LU factorization.
///
/// # Domain of Validity
/// Requires finite `jtj` (`n * n`), finite `jtr` (`n`), finite non-negative damping parameters
/// (`lambda >= 0`, `diag_floor >= 0`), `delta` (`n`), `pivots` (`n`), and `ws` capacity at least
/// [`damped_normal_workspace_len`]`(n)`.
pub fn solve_damped_normal<T: Scalar>(
    jtj: &[T],
    jtr: &[T],
    n: usize,
    damping: DampingStyle<T>,
    delta: &mut [T],
    pivots: &mut [usize],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), LinalgError> {
    match damping {
        DampingStyle::Isotropic(lambda) => {
            if !lambda.is_finite() || lambda < T::ZERO {
                return Err(LinalgError::InvalidInput);
            }
        }
        DampingStyle::Marquardt { lambda, diag_floor } => {
            if !lambda.is_finite()
                || lambda < T::ZERO
                || !diag_floor.is_finite()
                || diag_floor < T::ZERO
            {
                return Err(LinalgError::InvalidInput);
            }
        }
    }
    if n.checked_mul(n) != Some(jtj.len())
        || jtr.len() != n
        || delta.len() != n
        || pivots.len() != n
    {
        return Err(LinalgError::DimensionMismatch);
    }
    check_all_finite(jtj)?;
    check_all_finite(jtr)?;

    if n == 0 {
        return Ok(());
    }
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let damped = carve_scalars::<T>(&mut cur, n * n)?;
    let scratch = carve_scalars::<T>(&mut cur, n * n)?;
    damped.copy_from_slice(jtj);
    apply_diagonal_damping(damped, n, damping);

    if n == 1 {
        if damped[0] == T::ZERO {
            return Err(LinalgError::SingularMatrix);
        }
        pivots[0] = 0;
        let sol = jtr[0] / damped[0];
        if !sol.is_finite() {
            return Err(LinalgError::SingularMatrix);
        }
        delta[0] = sol;
        return Ok(());
    }

    let (scales, rest) = scratch.split_at_mut(n);
    let scaled_rhs = &mut rest[..n];
    equilibrate_damped_system(damped, jtr, scales, scaled_rhs, n);
    lu_factor_in_place(damped, n, pivots, T::ZERO)?;
    lu_solve_factored(damped, n, pivots, scaled_rhs, delta)?;
    for (slot, &si) in delta.iter_mut().zip(scales.iter()).take(n) {
        *slot /= si;
        if !slot.is_finite() {
            return Err(LinalgError::SingularMatrix);
        }
    }
    Ok(())
}
