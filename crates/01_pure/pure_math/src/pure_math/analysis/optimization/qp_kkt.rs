//! Internal zero-allocation KKT linear solver, blocking step computation, and objective
//! evaluation for [`super::QuadraticProgram`].

use super::{QpWorkspace, QuadraticProgram};
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};

#[verified_engine::verified]
fn kkt_matrix_inf_norm(a: &DMatrix<f64>, dim: usize) -> f64 {
    let mut max_row = 0.0_f64;
    for r in 0..dim {
        let mut row_sum = 0.0_f64;
        for c in 0..dim {
            row_sum += a[(r, c)].abs();
        }
        max_row = max_row.max(row_sum);
    }
    max_row
}

#[verified_engine::verified]
pub(super) fn try_append_independent_row(
    mat: &DMatrix<f64>,
    row_idx: usize,
    n: usize,
    basis_len: &mut usize,
    ws: &mut QpWorkspace,
) -> bool {
    if *basis_len >= n {
        return false;
    }
    let mut row_norm_sq = 0.0_f64;
    for j in 0..n {
        let v = mat[(row_idx, j)];
        ws.kkt_sol[j] = v;
        row_norm_sq += v * v;
    }
    let row_norm = row_norm_sq.sqrt();
    if !row_norm.is_finite() || row_norm == 0.0 {
        return false;
    }
    for _pass in 0..2 {
        for b in 0..*basis_len {
            let mut dot = 0.0_f64;
            for j in 0..n {
                dot += ws.kkt_mat[(b, j)] * ws.kkt_sol[j];
            }
            for j in 0..n {
                ws.kkt_sol[j] -= dot * ws.kkt_mat[(b, j)];
            }
        }
    }
    let mut res_norm_sq = 0.0_f64;
    for j in 0..n {
        res_norm_sq += ws.kkt_sol[j] * ws.kkt_sol[j];
    }
    let res_norm = res_norm_sq.sqrt();
    if !res_norm.is_finite() || res_norm <= 1e-10 * row_norm {
        return false;
    }
    let slot = *basis_len;
    for j in 0..n {
        ws.kkt_mat[(slot, j)] = ws.kkt_sol[j] / res_norm;
    }
    *basis_len += 1;
    true
}

#[verified_engine::verified]
fn solve_dense_gaussian_in_place(
    a: &mut DMatrix<f64>,
    b: &mut DVector<f64>,
    x: &mut DVector<f64>,
    dim: usize,
) -> bool {
    let kkt_inf = kkt_matrix_inf_norm(a, dim);
    let piv_tol = (1e-14 * kkt_inf).max(if kkt_inf > 0.0 {
        f64::MIN_POSITIVE
    } else {
        1e-14
    });
    let mut well_conditioned = true;
    for k in 0..dim {
        let mut max_row = k;
        let mut max_val = a[(k, k)].abs();
        for r in (k + 1)..dim {
            let v = a[(r, k)].abs();
            if v > max_val {
                max_val = v;
                max_row = r;
            }
        }
        if max_row != k {
            for c in k..dim {
                let tmp = a[(k, c)];
                a[(k, c)] = a[(max_row, c)];
                a[(max_row, c)] = tmp;
            }
            let tmp_b = b[k];
            b[k] = b[max_row];
            b[max_row] = tmp_b;
        }
        let piv = if a[(k, k)].abs() < piv_tol {
            well_conditioned = false;
            if a[(k, k)] >= 0.0 { piv_tol } else { -piv_tol }
        } else {
            a[(k, k)]
        };
        for r in (k + 1)..dim {
            let factor = a[(r, k)] / piv;
            if factor != 0.0 {
                for c in (k + 1)..dim {
                    a[(r, c)] -= factor * a[(k, c)];
                }
                b[r] -= factor * b[k];
            }
        }
        a[(k, k)] = piv;
    }

    for i in (0..dim).rev() {
        let mut acc = b[i];
        for c in (i + 1)..dim {
            acc -= a[(i, c)] * x[c];
        }
        x[i] = acc / a[(i, i)];
    }
    well_conditioned
}

#[verified_engine::verified]
fn constraint_block_scale(qp: &QuadraticProgram, ws: &QpWorkspace) -> f64 {
    let n = qp.c.len();
    let mut q_inf = 0.0_f64;
    for i in 0..n {
        let mut row_sum = 0.0_f64;
        for j in 0..n {
            row_sum += 0.5 * (qp.q[(i, j)] + qp.q[(j, i)]).abs();
        }
        q_inf = q_inf.max(row_sum);
    }
    let mut a_inf = 0.0_f64;
    for r in 0..qp.b_eq.len() {
        let mut row_sum = 0.0_f64;
        for j in 0..n {
            row_sum += qp.a_eq[(r, j)].abs();
        }
        a_inf = a_inf.max(row_sum);
    }
    for &ineq_idx in &ws.working_set {
        let mut row_sum = 0.0_f64;
        for j in 0..n {
            row_sum += qp.a_ineq[(ineq_idx, j)].abs();
        }
        a_inf = a_inf.max(row_sum);
    }
    if q_inf > 0.0 && a_inf > 0.0 {
        (q_inf / a_inf).sqrt()
    } else {
        1.0
    }
}

#[verified_engine::verified]
fn assemble_active_kkt(
    qp: &QuadraticProgram,
    x: &DVector<f64>,
    ws: &mut QpWorkspace,
    c_scale: f64,
    dual_reg: f64,
) {
    let n = qp.c.len();
    let m_eq = qp.b_eq.len();
    let dim = n + m_eq + ws.working_set.len();

    for r in 0..dim {
        ws.kkt_rhs[r] = 0.0;
        for c in 0..dim {
            ws.kkt_mat[(r, c)] = 0.0;
        }
    }
    for i in 0..n {
        let mut gx = qp.c[i];
        for j in 0..n {
            let qij = 0.5 * (qp.q[(i, j)] + qp.q[(j, i)]);
            ws.kkt_mat[(i, j)] = qij;
            gx += qij * x[j];
        }
        ws.kkt_rhs[i] = -gx;
    }
    for r in 0..m_eq {
        let row = n + r;
        let mut res = qp.b_eq[r];
        for j in 0..n {
            let a_rj = qp.a_eq[(r, j)];
            let scaled = c_scale * a_rj;
            ws.kkt_mat[(row, j)] = scaled;
            ws.kkt_mat[(j, row)] = scaled;
            res -= a_rj * x[j];
        }
        ws.kkt_rhs[row] = c_scale * res;
    }
    for (pos, &ineq_idx) in ws.working_set.iter().enumerate() {
        let row = n + m_eq + pos;
        let mut res = qp.b_ineq[ineq_idx];
        for j in 0..n {
            let a_ij = qp.a_ineq[(ineq_idx, j)];
            let scaled = c_scale * a_ij;
            ws.kkt_mat[(row, j)] = scaled;
            ws.kkt_mat[(j, row)] = scaled;
            res -= a_ij * x[j];
        }
        ws.kkt_rhs[row] = c_scale * res;
    }
    if dual_reg > 0.0 {
        for r in n..dim {
            ws.kkt_mat[(r, r)] = -dual_reg;
        }
    }
}

#[verified_engine::verified]
pub(super) fn solve_active_kkt(
    qp: &QuadraticProgram,
    x: &DVector<f64>,
    ws: &mut QpWorkspace,
    eq_mult_out: &mut DVector<f64>,
    ineq_mult_out: &mut DVector<f64>,
) {
    let n = qp.c.len();
    let m_eq = qp.b_eq.len();
    let dim = n + m_eq + ws.working_set.len();
    let c_scale = constraint_block_scale(qp, ws);

    assemble_active_kkt(qp, x, ws, c_scale, 0.0);
    let kkt_inf = kkt_matrix_inf_norm(&ws.kkt_mat, dim);
    let well_conditioned =
        solve_dense_gaussian_in_place(&mut ws.kkt_mat, &mut ws.kkt_rhs, &mut ws.kkt_sol, dim);
    if !well_conditioned && dim > n {
        let reg = if kkt_inf > 0.0 {
            (1e-10 * kkt_inf).max(f64::MIN_POSITIVE)
        } else {
            1e-10
        };
        assemble_active_kkt(qp, x, ws, c_scale, reg);
        let _ =
            solve_dense_gaussian_in_place(&mut ws.kkt_mat, &mut ws.kkt_rhs, &mut ws.kkt_sol, dim);
    }

    for j in 0..n {
        ws.step_p[j] = ws.kkt_sol[j];
    }
    for r in 0..m_eq {
        eq_mult_out[r] = c_scale * ws.kkt_sol[n + r];
    }
    ineq_mult_out.fill(0.0);
    for (pos, &ineq_idx) in ws.working_set.iter().enumerate() {
        ineq_mult_out[ineq_idx] = c_scale * ws.kkt_sol[n + m_eq + pos];
    }
}

#[verified_engine::verified]
pub(super) fn compute_blocking_step(
    qp: &QuadraticProgram,
    x: &DVector<f64>,
    ws: &QpWorkspace,
    tol: f64,
    cap_at_one: bool,
) -> (f64, Option<usize>) {
    let n = qp.c.len();
    let m_ineq = qp.b_ineq.len();
    let mut alpha = if cap_at_one { 1.0_f64 } else { f64::INFINITY };
    let mut blocking: Option<usize> = None;

    for r in 0..m_ineq {
        if ws.is_active[r] {
            continue;
        }
        let mut ap = 0.0;
        let mut ax = 0.0;
        for j in 0..n {
            let a_rj = qp.a_ineq[(r, j)];
            ap += a_rj * ws.step_p[j];
            ax += a_rj * x[j];
        }
        if ap > tol {
            let slack = (qp.b_ineq[r] - ax).max(0.0);
            let step = slack / ap;
            if step < alpha {
                alpha = step;
                blocking = Some(r);
            }
        }
    }
    let clamped = if cap_at_one {
        alpha.clamp(0.0, 1.0)
    } else {
        alpha.max(0.0)
    };
    (clamped, blocking)
}

#[verified_engine::verified]
pub(super) fn step_curvature_and_slope(
    qp: &QuadraticProgram,
    x: &DVector<f64>,
    p: &DVector<f64>,
) -> (f64, f64) {
    let n = qp.c.len();
    let mut p_q_p = 0.0_f64;
    let mut g_dot_p = 0.0_f64;
    for i in 0..n {
        let mut qpi = 0.0_f64;
        let mut qxi = 0.0_f64;
        for j in 0..n {
            let qij = 0.5 * (qp.q[(i, j)] + qp.q[(j, i)]);
            qpi += qij * p[j];
            qxi += qij * x[j];
        }
        p_q_p += p[i] * qpi;
        g_dot_p += (qxi + qp.c[i]) * p[i];
    }
    (p_q_p, g_dot_p)
}

#[verified_engine::verified]
pub(super) fn evaluate_qp_objective(qp: &QuadraticProgram, x: &DVector<f64>) -> f64 {
    let n = qp.c.len();
    let mut quad = 0.0;
    let mut lin = 0.0;
    for i in 0..n {
        lin += qp.c[i] * x[i];
        let mut qxi = 0.0;
        for j in 0..n {
            qxi += qp.q[(i, j)] * x[j];
        }
        quad += x[i] * qxi;
    }
    0.5 * quad + lin
}

// [cite:pure_math]
