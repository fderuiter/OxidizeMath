// [cite:engine_linalg]
// [cite:advanced_linear_algebra]
//! Internal adjacent-block swapping for generalized real Schur (`QZ`) eigenvalue reordering.

use crate::lu::{lu_factor_in_place, lu_solve_factored};
use crate::qz_steps::{givens, rot_left, rot_right};
use crate::scalar::Scalar;
use crate::types::{LinalgError, mat_idx};

/// Zeroes negligible `T` diagonals within `floor_t` and normalizes `-0.0` to `+0.0`.
pub(crate) fn scrub_t_diag_range<T: Scalar>(
    t_mat: &mut [T],
    n: usize,
    start: usize,
    count: usize,
    floor_t: T,
) {
    for i in start..(start + count) {
        let idx = mat_idx(i, i, n);
        if t_mat[idx].abs() <= floor_t {
            t_mat[idx] = T::ZERO;
        }
    }
}

/// Swaps two adjacent 1x1 diagonal blocks at `(k, k + 1)` in `(S, T)`.
fn swap_1x1_1x1<T: Scalar>(
    s_mat: &mut [T],
    t_mat: &mut [T],
    q_orth: &mut Option<&mut [T]>,
    z_orth: &mut Option<&mut [T]>,
    n: usize,
    k: usize,
    floor_t: T,
) {
    let s11 = s_mat[mat_idx(k, k, n)];
    let s12 = s_mat[mat_idx(k, k + 1, n)];
    let s22 = s_mat[mat_idx(k + 1, k + 1, n)];
    let t11 = t_mat[mat_idx(k, k, n)];
    let t12 = t_mat[mat_idx(k, k + 1, n)];
    let t22 = t_mat[mat_idx(k + 1, k + 1, n)];

    let scale_s = s11.abs().max(s12.abs()).max(s22.abs());
    let scale_t = t11.abs().max(t12.abs()).max(t22.abs());
    if scale_s == T::ZERO || scale_t == T::ZERO {
        return;
    }
    let (s11s, s12s, s22s) = (s11 / scale_s, s12 / scale_s, s22 / scale_s);
    let (t11s, t12s, t22s) = (t11 / scale_t, t12 / scale_t, t22 / scale_t);

    // Nullvector of (t22s * S_s - s22s * T_s) moves eigenvalue (s22, t22) to top-left.
    let f = t22s * s11s - s22s * t11s;
    let g = t22s * s12s - s22s * t12s;
    let scale_fg = t22s.abs() * (s11s.abs() + s12s.abs()) + s22s.abs() * (t11s.abs() + t12s.abs());
    if f.abs() + g.abs() <= T::EPSILON * scale_fg {
        return;
    }
    let (cz, sz) = givens(-g, f);
    rot_right(s_mat, t_mat, z_orth, n, (k, k + 1), n, (cz, sz));

    let t_col = (t_mat[mat_idx(k, k, n)].abs() + t_mat[mat_idx(k + 1, k, n)].abs()) / scale_t;
    let s_col = (s_mat[mat_idx(k, k, n)].abs() + s_mat[mat_idx(k + 1, k, n)].abs()) / scale_s;
    let (cq, sq) = if t_col >= s_col {
        givens(t_mat[mat_idx(k, k, n)], t_mat[mat_idx(k + 1, k, n)])
    } else {
        givens(s_mat[mat_idx(k, k, n)], s_mat[mat_idx(k + 1, k, n)])
    };
    rot_left(s_mat, t_mat, q_orth, n, (k, k + 1), 0, (cq, sq));
    s_mat[mat_idx(k + 1, k, n)] = T::ZERO;
    t_mat[mat_idx(k + 1, k, n)] = T::ZERO;
    scrub_t_diag_range(t_mat, n, k, 2, floor_t);
}

/// Computes full orthogonal matrix `Q_m` (`m x m`, `m <= 4`) whose first `q` columns span `basis` (`m x q`).
fn orthogonal_basis_4x4<T: Scalar>(basis: &[[T; 2]; 4], m: usize, q: usize) -> [[T; 4]; 4] {
    let mut a = [[T::ZERO; 4]; 4];
    for r in 0..m {
        for c in 0..q {
            a[r][c] = basis[r][c];
        }
    }
    let mut orth = [[T::ZERO; 4]; 4];
    for (i, row) in orth.iter_mut().enumerate().take(m) {
        row[i] = T::ONE;
    }
    for col in 0..q {
        for row in ((col + 1)..m).rev() {
            let (c, sn) = givens(a[row - 1][col], a[row][col]);
            let (top_rows, bot_rows) = a.split_at_mut(row);
            for (x_slot, y_slot) in top_rows[row - 1][col..q]
                .iter_mut()
                .zip(bot_rows[0][col..q].iter_mut())
            {
                let x = *x_slot;
                let y = *y_slot;
                *x_slot = c * x + sn * y;
                *y_slot = -sn * x + c * y;
            }
            for orth_row in orth.iter_mut().take(m) {
                let x = orth_row[row - 1];
                let y = orth_row[row];
                orth_row[row - 1] = c * x + sn * y;
                orth_row[row] = -sn * x + c * y;
            }
        }
    }
    orth
}

/// Applies small `m x m` (`m <= 4`) orthogonal block update on the left of rows `k..k+m`.
fn apply_small_left<T: Scalar>(mat: &mut [T], n: usize, k: usize, m: usize, q_loc: &[[T; 4]; 4]) {
    for col in 0..n {
        let mut tmp = [T::ZERO; 4];
        for i in 0..m {
            let mut sum = T::ZERO;
            for r in 0..m {
                sum += q_loc[r][i] * mat[mat_idx(k + r, col, n)];
            }
            tmp[i] = sum;
        }
        for i in 0..m {
            mat[mat_idx(k + i, col, n)] = tmp[i];
        }
    }
}

/// Applies small `m x m` (`m <= 4`) orthogonal block update on the right of cols `k..k+m`.
fn apply_small_right<T: Scalar>(mat: &mut [T], n: usize, k: usize, m: usize, z_loc: &[[T; 4]; 4]) {
    for row in 0..n {
        let mut tmp = [T::ZERO; 4];
        for j in 0..m {
            let mut sum = T::ZERO;
            for c in 0..m {
                sum += mat[mat_idx(row, k + c, n)] * z_loc[c][j];
            }
            tmp[j] = sum;
        }
        for j in 0..m {
            mat[mat_idx(row, k + j, n)] = tmp[j];
        }
    }
}

/// Assembles the `(2*p*q) x (2*p*q)` generalized Sylvester system for `(R, L)`.
fn build_generalized_sylvester<T: Scalar>(
    s_mat: &[T],
    t_mat: &[T],
    n: usize,
    block: (usize, usize, usize),
    sys: &mut [T; 64],
    rhs: &mut [T; 8],
) {
    let (k, p, q) = block;
    let pq = p * q;
    let dim = 2 * pq;
    for i in 0..p {
        for j in 0..q {
            let eq_s = i * q + j;
            let eq_t = pq + eq_s;
            rhs[eq_s] = -s_mat[mat_idx(k + i, k + p + j, n)];
            rhs[eq_t] = -t_mat[mat_idx(k + i, k + p + j, n)];
            for r in 0..p {
                let col_r = mat_idx(r, j, q);
                sys[mat_idx(eq_s, col_r, dim)] += s_mat[mat_idx(k + i, k + r, n)];
                sys[mat_idx(eq_t, col_r, dim)] += t_mat[mat_idx(k + i, k + r, n)];
            }
            for c in 0..q {
                let col_l = pq + mat_idx(i, c, q);
                sys[mat_idx(eq_s, col_l, dim)] -= s_mat[mat_idx(k + p + c, k + p + j, n)];
                sys[mat_idx(eq_t, col_l, dim)] -= t_mat[mat_idx(k + p + c, k + p + j, n)];
            }
        }
    }
}

fn cleanup_swapped_t_blocks<T: Scalar>(
    s_mat: &mut [T],
    t_mat: &mut [T],
    q_orth: &mut Option<&mut [T]>,
    n: usize,
    block: (usize, usize, usize),
    floor_t: T,
) {
    let (k, p, q) = block;
    let m = p + q;
    for r in q..m {
        for c in 0..q {
            s_mat[mat_idx(k + r, k + c, n)] = T::ZERO;
            t_mat[mat_idx(k + r, k + c, n)] = T::ZERO;
        }
    }
    if q == 2 && t_mat[mat_idx(k + 1, k, n)] != T::ZERO {
        let (cq, sq) = givens(t_mat[mat_idx(k, k, n)], t_mat[mat_idx(k + 1, k, n)]);
        rot_left(s_mat, t_mat, q_orth, n, (k, k + 1), 0, (cq, sq));
        t_mat[mat_idx(k + 1, k, n)] = T::ZERO;
    }
    if p == 2 && t_mat[mat_idx(k + q + 1, k + q, n)] != T::ZERO {
        let (cq, sq) = givens(
            t_mat[mat_idx(k + q, k + q, n)],
            t_mat[mat_idx(k + q + 1, k + q, n)],
        );
        rot_left(s_mat, t_mat, q_orth, n, (k + q, k + q + 1), 0, (cq, sq));
        t_mat[mat_idx(k + q + 1, k + q, n)] = T::ZERO;
    }
    scrub_t_diag_range(t_mat, n, k, m, floor_t);
}

/// Swaps adjacent diagonal blocks of sizes `p` and `q` (`1` or `2`) starting at `k`.
pub(crate) fn swap_adjacent_qz_blocks<T: Scalar>(
    s_mat: &mut [T],
    t_mat: &mut [T],
    q_orth: &mut Option<&mut [T]>,
    z_orth: &mut Option<&mut [T]>,
    n: usize,
    block: (usize, usize, usize),
    floor_t: T,
) -> Result<(), LinalgError> {
    let (k, p, q) = block;
    if p == 1 && q == 1 {
        swap_1x1_1x1(s_mat, t_mat, q_orth, z_orth, n, k, floor_t);
        return Ok(());
    }
    let m = p + q;
    let pq = p * q;
    let dim = 2 * pq;
    let mut sys = [T::ZERO; 64];
    let mut rhs = [T::ZERO; 8];
    build_generalized_sylvester(s_mat, t_mat, n, block, &mut sys, &mut rhs);

    let mut pivots = [0_usize; 8];
    let mut sol = [T::ZERO; 8];
    let mut sys_norm = T::ZERO;
    for &v in &sys[..dim * dim] {
        sys_norm = sys_norm.max(v.abs());
    }
    let tol = sys_norm * T::EPSILON * T::from_f64(1e-2);
    lu_factor_in_place(&mut sys[..dim * dim], dim, &mut pivots[..dim], tol)?;
    lu_solve_factored(
        &sys[..dim * dim],
        dim,
        &pivots[..dim],
        &rhs[..dim],
        &mut sol[..dim],
    )?;

    let mut r_basis = [[T::ZERO; 2]; 4];
    let mut l_basis = [[T::ZERO; 2]; 4];
    for i in 0..p {
        for j in 0..q {
            let idx = mat_idx(i, j, q);
            r_basis[i][j] = sol[idx];
            l_basis[i][j] = sol[pq + idx];
        }
    }
    for j in 0..q {
        r_basis[p + j][j] = T::ONE;
        l_basis[p + j][j] = T::ONE;
    }
    let z_loc = orthogonal_basis_4x4(&r_basis, m, q);
    let q_loc = orthogonal_basis_4x4(&l_basis, m, q);

    apply_small_left(s_mat, n, k, m, &q_loc);
    apply_small_left(t_mat, n, k, m, &q_loc);
    if let Some(qm) = q_orth.as_deref_mut() {
        apply_small_right(qm, n, k, m, &q_loc);
    }
    apply_small_right(s_mat, n, k, m, &z_loc);
    apply_small_right(t_mat, n, k, m, &z_loc);
    if let Some(zm) = z_orth.as_deref_mut() {
        apply_small_right(zm, n, k, m, &z_loc);
    }
    cleanup_swapped_t_blocks(s_mat, t_mat, q_orth, n, block, floor_t);
    Ok(())
}
