#![cfg_attr(any(), verified(opt_out = "no_std_engine"))]
// [cite:engine_linalg]
// [cite:advanced_linear_algebra]
//! Preallocated zero-allocation Conjugate Gradient (CG) and restarted GMRES Krylov solvers.

use crate::scalar::Scalar;
use crate::sparse::CsrMatrixView;
use crate::types::{LinalgError, SolverWorkspace, carve_scalars, check_all_finite, mat_idx};
use math_scalars::{CompensatedDot, CompensatedSum};

/// Convergence summary returned by [`cg_solve`] and [`gmres_solve`].
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KrylovReport<T> {
    /// Total inner Krylov iterations executed.
    pub iterations: usize,
    /// Final Euclidean residual norm $\|b - A x\|_2$.
    pub residual_norm: T,
}

/// Workspace scalar capacity required by [`cg_solve`] for an `n x n` SPD CSR matrix.
/// `[cite:engine_linalg]`
#[inline]
pub const fn cg_workspace_len(n: usize) -> usize {
    3 * n
}

/// Workspace scalar capacity required by [`gmres_solve`] for an `n x n` CSR matrix and `restart`.
/// `[cite:engine_linalg]`
#[inline]
pub const fn gmres_workspace_len(n: usize, restart: usize) -> usize {
    (restart + 1) * n + (restart + 1) * restart + 4 * restart + 1 + n
}

#[inline]
fn dot_vec<T: Scalar>(a: &[T], b: &[T]) -> T {
    CompensatedDot::from_slices(a, b).total()
}

#[inline]
fn norm2_vec<T: Scalar>(v: &[T]) -> T {
    CompensatedDot::from_slices(v, v).sqrt_nonneg()
}

/// Solves a symmetric positive-definite sparse system $A x = b$ via preallocated Conjugate Gradient.
///
/// Reference: Hestenes & Stiefel (1952), DOI: 10.6028/jres.049.044;
/// [`docs/math_specs/engine_linalg.md`](../../../../docs/math_specs/engine_linalg.md). `[cite:advanced_linear_algebra]`
///
/// # Stability
/// Minimizes the $A$-energy norm $\|x - x^*\|_A$ over $\mathcal{K}_k(A, r_0)$ with rate governed
/// by $(\sqrt{\kappa_2(A)} - 1) / (\sqrt{\kappa_2(A)} + 1)$ and guards $p_k^T A p_k > 0$ at each step.
///
/// # Domain of Validity
/// Requires square SPD `a` (`n x n`), finite `b` and initial guess `x` (`len == n`), strictly
/// positive finite `tol > 0`, and `ws` capacity at least [`cg_workspace_len`]`(n)`.
pub fn cg_solve<T: Scalar>(
    a: &CsrMatrixView<'_, T>,
    b: &[T],
    x: &mut [T],
    tol: T,
    max_iter: usize,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<KrylovReport<T>, LinalgError> {
    let n = a.nrows();
    if a.ncols() != n || b.len() != n || x.len() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    if !tol.is_finite() || tol <= T::ZERO {
        return Err(LinalgError::InvalidInput);
    }
    check_all_finite(b)?;
    check_all_finite(x)?;
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let r = carve_scalars::<T>(&mut cur, n)?;
    let p = carve_scalars::<T>(&mut cur, n)?;
    let ap = carve_scalars::<T>(&mut cur, n)?;
    a.spmv(x, ap)?;
    for i in 0..n {
        r[i] = b[i] - ap[i];
        p[i] = r[i];
    }
    let b_norm = norm2_vec(b);
    let mut rs_old = CompensatedDot::from_slices(r, r);
    let mut res_norm = rs_old.sqrt_nonneg();
    let stop = tol * if b_norm > T::ZERO { b_norm } else { res_norm };
    if res_norm <= stop {
        return Ok(KrylovReport {
            iterations: 0,
            residual_norm: res_norm,
        });
    }
    for iter in 1..=max_iter {
        let alpha = cg_step_alpha(a, p, ap, rs_old)?;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let rs_new = CompensatedDot::from_slices(r, r);
        res_norm = rs_new.sqrt_nonneg();
        if res_norm <= stop {
            return Ok(KrylovReport {
                iterations: iter,
                residual_norm: res_norm,
            });
        }
        let beta = CompensatedDot::ratio(rs_new, rs_old);
        for i in 0..n {
            p[i] = r[i] + beta * p[i];
        }
        rs_old = rs_new;
    }
    Err(LinalgError::NonConvergence)
}

#[inline]
fn cg_step_alpha<T: Scalar>(
    a: &CsrMatrixView<'_, T>,
    p: &[T],
    ap: &mut [T],
    rs_old: CompensatedDot<T>,
) -> Result<T, LinalgError> {
    a.spmv(p, ap)?;
    let p_ap = CompensatedDot::from_slices(p, ap);
    if !p_ap.is_positive() {
        return Err(LinalgError::NotPositiveDefinite);
    }
    let alpha = CompensatedDot::ratio(rs_old, p_ap);
    alpha
        .is_finite()
        .then_some(alpha)
        .ok_or(LinalgError::NotPositiveDefinite)
}

fn spmv_abs_norm2<T: Scalar>(a: &CsrMatrixView<'_, T>, v: &[T]) -> T {
    let row_ptr = a.row_ptr();
    let col_ind = a.col_ind();
    let values = a.values();
    let mut norm_acc = CompensatedDot::<T>::new();
    for r in 0..a.nrows() {
        let mut row_abs = CompensatedSum::<T>::new();
        for idx in row_ptr[r]..row_ptr[r + 1] {
            row_abs.push(values[idx].abs() * v[col_ind[idx]].abs());
        }
        let rv = row_abs.total();
        norm_acc.push(rv, rv);
    }
    norm_acc.sqrt_nonneg()
}

fn arnoldi_mgs_step<T: Scalar>(
    a: &CsrMatrixView<'_, T>,
    v_basis: &mut [T],
    h_mat: &mut [T],
    w: &mut [T],
    n: usize,
    m: usize,
    j: usize,
) -> Result<(), LinalgError> {
    let vj_start = j * n;
    let vj = &v_basis[vj_start..(vj_start + n)];
    a.spmv(vj, w)?;
    let raw_norm = norm2_vec(&w[..n]);
    let cancel_floor = T::DEFAULT_TOL_SCALE * T::EPSILON * spmv_abs_norm2(a, vj);
    if raw_norm <= cancel_floor {
        w[..n].fill(T::ZERO);
    }
    for i in 0..=j {
        let vi_start = i * n;
        let hij = dot_vec(&w[..n], &v_basis[vi_start..(vi_start + n)]);
        h_mat[mat_idx(i, j, m)] = hij;
        for k in 0..n {
            w[k] -= hij * v_basis[vi_start + k];
        }
    }
    let h_next = norm2_vec(&w[..n]);
    h_mat[mat_idx(j + 1, j, m)] = h_next;
    if h_next > T::ZERO {
        let next_start = (j + 1) * n;
        for k in 0..n {
            v_basis[next_start + k] = w[k] / h_next;
        }
    }
    Ok(())
}

fn apply_gmres_rotations<T: Scalar>(
    h_mat: &mut [T],
    cs: &mut [T],
    sn: &mut [T],
    g: &mut [T],
    m: usize,
    j: usize,
) {
    for i in 0..j {
        let h_ij = h_mat[mat_idx(i, j, m)];
        let h_next = h_mat[mat_idx(i + 1, j, m)];
        h_mat[mat_idx(i, j, m)] = cs[i] * h_ij + sn[i] * h_next;
        h_mat[mat_idx(i + 1, j, m)] = -sn[i] * h_ij + cs[i] * h_next;
    }
    let h_jj = h_mat[mat_idx(j, j, m)];
    let h_j1j = h_mat[mat_idx(j + 1, j, m)];
    let denom = h_jj.hypot(h_j1j);
    if denom == T::ZERO {
        cs[j] = T::ONE;
        sn[j] = T::ZERO;
    } else {
        cs[j] = h_jj / denom;
        sn[j] = h_j1j / denom;
    }
    h_mat[mat_idx(j, j, m)] = cs[j] * h_jj + sn[j] * h_j1j;
    h_mat[mat_idx(j + 1, j, m)] = T::ZERO;

    let gj = g[j];
    g[j] = cs[j] * gj;
    g[j + 1] = -sn[j] * gj;
}

#[inline]
fn gmres_diag_tol<T: Scalar>(n: usize, span: usize, max_diag: T) -> T {
    T::from_usize(n.max(span).max(1)) * T::DEFAULT_TOL_SCALE * T::EPSILON * max_diag
}

fn true_residual_norm<T: Scalar>(
    a: &CsrMatrixView<'_, T>,
    b: &[T],
    x: &[T],
    w: &mut [T],
) -> Result<T, LinalgError> {
    let n = b.len();
    a.spmv(x, &mut w[..n])?;
    for k in 0..n {
        w[k] = b[k] - w[k];
    }
    Ok(norm2_vec(&w[..n]))
}

fn update_gmres_x<T: Scalar>(
    h_mat: &[T],
    v_basis: &[T],
    g: &[T],
    y: &mut [T],
    x: &mut [T],
    dims: (usize, usize, usize),
) -> Result<(), LinalgError> {
    let (n, m, steps) = dims;
    if steps == 0 {
        return Ok(());
    }
    let mut max_diag = T::ZERO;
    for i in 0..steps {
        max_diag = max_diag.max(h_mat[mat_idx(i, i, m)].abs());
    }
    if max_diag == T::ZERO {
        return Err(LinalgError::SingularMatrix);
    }
    let diag_tol = gmres_diag_tol(n, steps, max_diag);
    for i in (0..steps).rev() {
        let mut acc = CompensatedSum::with_initial(g[i]);
        for (k, &yk) in y.iter().enumerate().take(steps).skip(i + 1) {
            acc.push(-(h_mat[mat_idx(i, k, m)] * yk));
        }
        let diag = h_mat[mat_idx(i, i, m)];
        if diag.abs() <= diag_tol {
            return Err(LinalgError::SingularMatrix);
        }
        let yi = acc.total() / diag;
        if !yi.is_finite() {
            return Err(LinalgError::SingularMatrix);
        }
        y[i] = yi;
    }
    for (j, &yj) in y.iter().enumerate().take(steps) {
        let vj_start = j * n;
        for (k, xk) in x.iter_mut().enumerate().take(n) {
            *xk += yj * v_basis[vj_start + k];
        }
    }
    Ok(())
}

struct GmresCycleScratch<'a, T> {
    v_basis: &'a mut [T],
    h_mat: &'a mut [T],
    cs: &'a mut [T],
    sn: &'a mut [T],
    g: &'a mut [T],
    y: &'a mut [T],
    w: &'a mut [T],
}

fn run_gmres_cycle<T: Scalar>(
    a: &CsrMatrixView<'_, T>,
    b: &[T],
    x: &mut [T],
    m: usize,
    stop: T,
    total_iters: &mut usize,
    sc: &mut GmresCycleScratch<'_, T>,
) -> Result<Option<T>, LinalgError> {
    let n = b.len();
    let mut max_diag = T::ZERO;
    let mut valid_steps = 0;
    for j in 0..m {
        arnoldi_mgs_step(a, sc.v_basis, sc.h_mat, sc.w, n, m, j)?;
        let arnoldi_zero = sc.h_mat[mat_idx(j + 1, j, m)] == T::ZERO;
        apply_gmres_rotations(sc.h_mat, sc.cs, sc.sn, sc.g, m, j);
        *total_iters += 1;

        let r_jj = sc.h_mat[mat_idx(j, j, m)].abs();
        max_diag = max_diag.max(r_jj);
        if max_diag == T::ZERO || r_jj <= gmres_diag_tol(n, m, max_diag) {
            update_gmres_x(sc.h_mat, sc.v_basis, sc.g, sc.y, x, (n, m, valid_steps))?;
            let true_res = true_residual_norm(a, b, x, sc.w)?;
            return if true_res <= stop {
                Ok(Some(true_res))
            } else {
                Err(LinalgError::SingularMatrix)
            };
        }
        valid_steps = j + 1;
        if sc.g[j + 1].abs() <= stop || arnoldi_zero {
            update_gmres_x(sc.h_mat, sc.v_basis, sc.g, sc.y, x, (n, m, valid_steps))?;
            let true_res = true_residual_norm(a, b, x, sc.w)?;
            if true_res <= stop {
                return Ok(Some(true_res));
            }
            if arnoldi_zero {
                return Err(LinalgError::SingularMatrix);
            }
            return Ok(None);
        }
    }
    update_gmres_x(sc.h_mat, sc.v_basis, sc.g, sc.y, x, (n, m, valid_steps))?;
    let true_res = true_residual_norm(a, b, x, sc.w)?;
    Ok((true_res <= stop).then_some(true_res))
}

/// Solves a general nonsymmetric sparse linear system $A x = b$ via preallocated restarted $\text{GMRES}(m)$.
///
/// Reference: Saad & Schultz (1986), DOI: 10.1137/0907058;
/// [`docs/math_specs/engine_linalg.md`](../../../../docs/math_specs/engine_linalg.md). `[cite:advanced_linear_algebra]`
///
/// # Stability
/// Orthogonalizes the Arnoldi basis via Modified Gram-Schmidt and solves each $m$-step upper-Hessenberg
/// least-squares problem $\min_y \|\beta e_1 - \bar{H}_m y\|_2$ via plane Givens rotations.
///
/// # Domain of Validity
/// Requires square `a` (`n x n`), finite `b` and initial `x` (`n`), `restart >= 1`, strictly
/// positive finite `tol > 0`, and `ws` capacity at least [`gmres_workspace_len`]`(n, restart)`.
pub fn gmres_solve<T: Scalar>(
    a: &CsrMatrixView<'_, T>,
    b: &[T],
    x: &mut [T],
    restart: usize,
    tol: T,
    max_restarts: usize,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<KrylovReport<T>, LinalgError> {
    let n = a.nrows();
    if a.ncols() != n || b.len() != n || x.len() != n {
        return Err(LinalgError::DimensionMismatch);
    }
    if restart == 0 || !tol.is_finite() || tol <= T::ZERO {
        return Err(LinalgError::InvalidInput);
    }
    check_all_finite(b)?;
    check_all_finite(x)?;
    let m = restart;
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let v_basis = carve_scalars::<T>(&mut cur, (m + 1) * n)?;
    let h_mat = carve_scalars::<T>(&mut cur, (m + 1) * m)?;
    let cs = carve_scalars::<T>(&mut cur, m)?;
    let sn = carve_scalars::<T>(&mut cur, m)?;
    let g = carve_scalars::<T>(&mut cur, m + 1)?;
    let y = carve_scalars::<T>(&mut cur, m)?;
    let w = carve_scalars::<T>(&mut cur, n)?;

    let mut sc = GmresCycleScratch {
        v_basis,
        h_mat,
        cs,
        sn,
        g,
        y,
        w,
    };
    let b_norm = norm2_vec(b);
    let mut stop_opt = (b_norm > T::ZERO).then_some(tol * b_norm);
    let mut total_iters = 0;

    for _cycle in 0..max_restarts {
        let beta = init_gmres_cycle(a, b, x, sc.v_basis, sc.h_mat, sc.g, sc.w)?;
        let stop = *stop_opt.get_or_insert_with(|| tol * beta);
        if beta <= stop {
            return Ok(KrylovReport {
                iterations: total_iters,
                residual_norm: beta,
            });
        }
        if let Some(res_norm) = run_gmres_cycle(a, b, x, m, stop, &mut total_iters, &mut sc)? {
            return Ok(KrylovReport {
                iterations: total_iters,
                residual_norm: res_norm,
            });
        }
    }
    Err(LinalgError::NonConvergence)
}

fn init_gmres_cycle<T: Scalar>(
    a: &CsrMatrixView<'_, T>,
    b: &[T],
    x: &[T],
    v_basis: &mut [T],
    h_mat: &mut [T],
    g: &mut [T],
    w: &mut [T],
) -> Result<T, LinalgError> {
    let n = b.len();
    a.spmv(x, w)?;
    for k in 0..n {
        w[k] = b[k] - w[k];
    }
    let beta = norm2_vec(&w[..n]);
    if beta > T::ZERO {
        v_basis.fill(T::ZERO);
        h_mat.fill(T::ZERO);
        g.fill(T::ZERO);
        for k in 0..n {
            v_basis[k] = w[k] / beta;
        }
        g[0] = beta;
    }
    Ok(beta)
}
