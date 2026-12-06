//! Internal zero-allocation KKT linear solver, blocking step computation, and objective
//! evaluation for [`super::QuadraticProgram`].

use super::{QpWorkspace, QuadraticProgram};
use nalgebra::{DMatrix, DVector};

#[verified_engine::verified]
fn solve_dense_gaussian_in_place(
    a: &mut DMatrix<f64>,
    b: &mut DVector<f64>,
    x: &mut DVector<f64>,
    dim: usize,
) {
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
        let piv = if a[(k, k)].abs() < 1e-12 {
            if a[(k, k)] >= 0.0 { 1e-12 } else { -1e-12 }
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
    let n_act = ws.working_set.len();
    let dim = n + m_eq + n_act;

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
        ws.kkt_mat[(i, i)] += 1e-11;
        ws.kkt_rhs[i] = -gx;
    }

    for r in 0..m_eq {
        let row = n + r;
        let mut res = qp.b_eq[r];
        for j in 0..n {
            let a_rj = qp.a_eq[(r, j)];
            ws.kkt_mat[(row, j)] = a_rj;
            ws.kkt_mat[(j, row)] = a_rj;
            res -= a_rj * x[j];
        }
        ws.kkt_mat[(row, row)] = -1e-12;
        ws.kkt_rhs[row] = res;
    }

    for (pos, &ineq_idx) in ws.working_set.iter().enumerate() {
        let row = n + m_eq + pos;
        for j in 0..n {
            let a_ij = qp.a_ineq[(ineq_idx, j)];
            ws.kkt_mat[(row, j)] = a_ij;
            ws.kkt_mat[(j, row)] = a_ij;
        }
        ws.kkt_mat[(row, row)] = -1e-12;
        ws.kkt_rhs[row] = 0.0;
    }

    solve_dense_gaussian_in_place(&mut ws.kkt_mat, &mut ws.kkt_rhs, &mut ws.kkt_sol, dim);

    for j in 0..n {
        ws.step_p[j] = ws.kkt_sol[j];
    }
    for r in 0..m_eq {
        eq_mult_out[r] = ws.kkt_sol[n + r];
    }
    ineq_mult_out.fill(0.0);
    for (pos, &ineq_idx) in ws.working_set.iter().enumerate() {
        ineq_mult_out[ineq_idx] = ws.kkt_sol[n + m_eq + pos];
    }
}

#[verified_engine::verified]
pub(super) fn compute_blocking_step(
    qp: &QuadraticProgram,
    x: &DVector<f64>,
    ws: &QpWorkspace,
    tol: f64,
) -> (f64, Option<usize>) {
    let n = qp.c.len();
    let m_ineq = qp.b_ineq.len();
    let mut alpha = 1.0_f64;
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
    (alpha.clamp(0.0, 1.0), blocking)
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
