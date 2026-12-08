//! Private input validation, Hessian symmetry/PSD checks, Phase-I feasibility start,
//! and KKT residual verification for [`super::QuadraticProgram`].

use super::super::lp::{LinearProgram, LpConstraintSense, LpStatus, SimplexConfig, SimplexSolver};
use super::{OptimizationError, QpWorkspace, QuadraticProgram};
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};

#[verified_engine::verified]
pub(super) fn matrix_inf_norm(m: &DMatrix<f64>) -> f64 {
    let mut max_row = 0.0_f64;
    for r in 0..m.nrows() {
        let mut row_sum = 0.0_f64;
        for c in 0..m.ncols() {
            row_sum += m[(r, c)].abs();
        }
        max_row = max_row.max(row_sum);
    }
    max_row
}

#[verified_engine::verified]
fn vector_inf_norm(v: &DVector<f64>) -> f64 {
    v.iter().fold(0.0_f64, |acc, val| acc.max(val.abs()))
}

#[verified_engine::verified(alloc_ok = "constructor")]
fn min_symmetric_eigenvalue_jacobi(mut a: DMatrix<f64>) -> f64 {
    let n = a.nrows();
    if n == 0 {
        return 0.0;
    }
    let max_sweeps = 64;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[(p, q)];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= 1e-14 {
                    continue;
                }
                let app = a[(p, p)];
                let aqq = a[(q, q)];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[(p, p)] = app - t * apq;
                a[(q, q)] = aqq + t * apq;
                a[(p, q)] = 0.0;
                a[(q, p)] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[(r, p)];
                        let arq = a[(r, q)];
                        let new_rp = c * arp - s * arq;
                        let new_rq = s * arp + c * arq;
                        a[(r, p)] = new_rp;
                        a[(p, r)] = new_rp;
                        a[(r, q)] = new_rq;
                        a[(q, r)] = new_rq;
                    }
                }
            }
        }
        if max_off <= 1e-13 {
            break;
        }
    }
    let mut min_ev = f64::INFINITY;
    for i in 0..n {
        let v = a[(i, i)];
        if !v.is_finite() {
            return f64::NAN;
        }
        min_ev = min_ev.min(v);
    }
    min_ev
}

#[verified_engine::verified(alloc_ok = "constructor")]
fn validate_hessian_sym_psd(q: &DMatrix<f64>) -> Result<(), OptimizationError> {
    let n = q.nrows();
    let q_inf = matrix_inf_norm(q);
    let tol = 1e-11 * (1.0 + q_inf);
    for i in 0..n {
        for j in (i + 1)..n {
            if (q[(i, j)] - q[(j, i)]).abs() > tol {
                return Err(OptimizationError::InvalidInput {
                    reason: "QP Hessian matrix Q must be symmetric".to_owned(),
                });
            }
        }
    }
    let mut q_sym = DMatrix::zeros(n, n);
    for i in 0..n {
        q_sym[(i, i)] = q[(i, i)];
        for j in (i + 1)..n {
            let avg = 0.5 * (q[(i, j)] + q[(j, i)]);
            q_sym[(i, j)] = avg;
            q_sym[(j, i)] = avg;
        }
    }
    let min_ev = min_symmetric_eigenvalue_jacobi(q_sym);
    if !min_ev.is_finite() || min_ev < -tol {
        return Err(OptimizationError::InvalidInput {
            reason: "QP Hessian matrix Q must be positive semidefinite".to_owned(),
        });
    }
    Ok(())
}

#[verified_engine::verified(alloc_ok = "constructor")]
pub(super) fn validate_qp_inputs(
    q: &DMatrix<f64>,
    c: &DVector<f64>,
    a_eq: &DMatrix<f64>,
    b_eq: &DVector<f64>,
    a_ineq: &DMatrix<f64>,
    b_ineq: &DVector<f64>,
) -> Result<(), OptimizationError> {
    let n = c.len();
    if q.nrows() != n || q.ncols() != n {
        return Err(OptimizationError::DimensionMismatch {
            expected: n,
            actual: if q.nrows() != n { q.nrows() } else { q.ncols() },
        });
    }
    if (!b_eq.is_empty() && a_eq.ncols() != n) || a_eq.nrows() != b_eq.len() {
        return Err(OptimizationError::DimensionMismatch {
            expected: n,
            actual: a_eq.ncols(),
        });
    }
    if (!b_ineq.is_empty() && a_ineq.ncols() != n) || a_ineq.nrows() != b_ineq.len() {
        return Err(OptimizationError::DimensionMismatch {
            expected: n,
            actual: a_ineq.ncols(),
        });
    }
    if n == 0
        || !q.iter().all(|v| v.is_finite())
        || !c.iter().all(|v| v.is_finite())
        || !a_eq.iter().all(|v| v.is_finite())
        || !b_eq.iter().all(|v| v.is_finite())
        || !a_ineq.iter().all(|v| v.is_finite())
        || !b_ineq.iter().all(|v| v.is_finite())
    {
        return Err(OptimizationError::InvalidInput {
            reason: "QP matrices and vectors must be non-empty and finite".to_owned(),
        });
    }
    validate_hessian_sym_psd(q)
}

#[verified_engine::verified]
pub(super) fn is_feasible_point(qp: &QuadraticProgram, x: &DVector<f64>, tol: f64) -> bool {
    let n = qp.c.len();
    let x_inf = vector_inf_norm(x);
    for r in 0..qp.b_eq.len() {
        let mut s = -qp.b_eq[r];
        let mut row_inf = 0.0_f64;
        for j in 0..n {
            let a_rj = qp.a_eq[(r, j)];
            s += a_rj * x[j];
            row_inf += a_rj.abs();
        }
        let scale = 1.0 + qp.b_eq[r].abs() + row_inf * x_inf;
        if s.abs() > 10.0 * tol * scale {
            return false;
        }
    }
    for r in 0..qp.b_ineq.len() {
        let mut s = -qp.b_ineq[r];
        let mut row_inf = 0.0_f64;
        for j in 0..n {
            let a_rj = qp.a_ineq[(r, j)];
            s += a_rj * x[j];
            row_inf += a_rj.abs();
        }
        let scale = 1.0 + qp.b_ineq[r].abs() + row_inf * x_inf;
        if s > 10.0 * tol * scale {
            return false;
        }
    }
    true
}

#[verified_engine::verified]
pub(super) fn find_feasible_start_zero_alloc(
    qp: &QuadraticProgram,
    ws: &mut QpWorkspace,
    x_out: &mut DVector<f64>,
    tol: f64,
) -> Result<bool, OptimizationError> {
    let n = qp.c.len();
    let m_eq = qp.b_eq.len();
    let m_ineq = qp.b_ineq.len();
    if m_eq + m_ineq == 0 {
        return Ok(true);
    }
    ws.lp_c.fill(1e-6);
    ws.lp_a.fill(0.0);
    for r in 0..m_eq {
        for j in 0..n {
            ws.lp_a[(r, j)] = qp.a_eq[(r, j)];
            ws.lp_a[(r, n + j)] = -qp.a_eq[(r, j)];
        }
        ws.lp_b[r] = qp.b_eq[r];
        ws.lp_senses[r] = LpConstraintSense::Equal;
    }
    for r in 0..m_ineq {
        let row = m_eq + r;
        for j in 0..n {
            ws.lp_a[(row, j)] = qp.a_ineq[(r, j)];
            ws.lp_a[(row, n + j)] = -qp.a_ineq[(r, j)];
        }
        ws.lp_b[row] = qp.b_ineq[r];
        ws.lp_senses[row] = LpConstraintSense::LessEqual;
    }
    let lp_ref = LinearProgram {
        c: std::mem::take(&mut ws.lp_c),
        a: std::mem::take(&mut ws.lp_a),
        b: std::mem::take(&mut ws.lp_b),
        senses: std::mem::take(&mut ws.lp_senses),
    };
    let solver = SimplexSolver::new(SimplexConfig {
        max_iterations: 2_000,
        tolerance: tol.min(1e-9),
    });
    let res = solver.solve_with_workspace(&lp_ref, &mut ws.lp_ws, &mut ws.lp_x, &mut ws.lp_shadow);
    ws.lp_c = lp_ref.c;
    ws.lp_a = lp_ref.a;
    ws.lp_b = lp_ref.b;
    ws.lp_senses = lp_ref.senses;
    let stats = res?;
    if stats.status == LpStatus::Infeasible {
        return Ok(false);
    }
    for j in 0..n {
        x_out[j] = ws.lp_x[j] - ws.lp_x[n + j];
    }
    Ok(true)
}

#[verified_engine::verified]
pub(super) fn verify_kkt_residuals(
    qp: &QuadraticProgram,
    x: &DVector<f64>,
    eq_mult: &DVector<f64>,
    ineq_mult: &DVector<f64>,
    tol: f64,
) -> bool {
    if !x.iter().all(|v| v.is_finite())
        || !eq_mult.iter().all(|v| v.is_finite())
        || !ineq_mult.iter().all(|v| v.is_finite())
        || !is_feasible_point(qp, x, tol)
    {
        return false;
    }
    let n = qp.c.len();
    let x_inf = vector_inf_norm(x);
    let q_inf = matrix_inf_norm(&qp.q);
    let c_inf = vector_inf_norm(&qp.c);
    let mut grad_scale = 1.0 + c_inf + q_inf * x_inf;
    for i in 0..n {
        let mut stationarity = qp.c[i];
        let mut col_dual = 0.0_f64;
        for j in 0..n {
            stationarity += 0.5 * (qp.q[(i, j)] + qp.q[(j, i)]) * x[j];
        }
        for r in 0..qp.b_eq.len() {
            let term = qp.a_eq[(r, i)] * eq_mult[r];
            stationarity += term;
            col_dual += term.abs();
        }
        for r in 0..qp.b_ineq.len() {
            let term = qp.a_ineq[(r, i)] * ineq_mult[r];
            stationarity += term;
            col_dual += term.abs();
        }
        let row_scale = grad_scale + col_dual;
        grad_scale = grad_scale.max(row_scale);
        if stationarity.abs() > 10.0 * tol * row_scale {
            return false;
        }
    }
    for r in 0..qp.b_ineq.len() {
        let mu = ineq_mult[r];
        if mu < -10.0 * tol * grad_scale {
            return false;
        }
        let mut res = -qp.b_ineq[r];
        let mut row_inf = 0.0_f64;
        for j in 0..n {
            let a_rj = qp.a_ineq[(r, j)];
            res += a_rj * x[j];
            row_inf += a_rj.abs();
        }
        let prim_scale = 1.0 + qp.b_ineq[r].abs() + row_inf * x_inf;
        if (mu * res).abs() > 10.0 * tol * grad_scale * prim_scale {
            return false;
        }
    }
    true
}

// [cite:pure_math]
