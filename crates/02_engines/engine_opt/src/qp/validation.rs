// [cite:engine_opt]
//! Private input validation, Hessian symmetry/PSD checks, Phase-I feasibility start,
//! and KKT residual verification for [`super::QuadraticProgram`].

use super::{QpRef, QpWorkspace};
use crate::error::OptError;
use crate::lp::{LinearProgram, LpConstraintSense, LpStatus, SimplexConfig, SimplexSolver};
use math_scalars::{ComplexField, DenseMatrix, DenseVector};

#[verified_engine::verified]
pub(super) fn matrix_inf_norm(m: &DenseMatrix<f64>) -> f64 {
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
fn vector_inf_norm(v: &DenseVector<f64>) -> f64 {
    v.iter().fold(0.0_f64, |acc, val| acc.max(val.abs()))
}

#[verified_engine::verified]
fn apply_jacobi_rotation(a: &mut DenseMatrix<f64>, p: usize, q: usize) {
    let n = a.nrows();
    let apq = a[(p, q)];
    let app = a[(p, p)];
    let aqq = a[(q, q)];
    let tau = (aqq - app) / (2.0 * apq);
    let root = ComplexField::sqrt(1.0 + tau * tau);
    let t = if tau >= 0.0 {
        1.0 / (tau + root)
    } else {
        -1.0 / (-tau + root)
    };
    let c = 1.0 / ComplexField::sqrt(1.0 + t * t);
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

#[verified_engine::verified(alloc_ok = "constructor")]
fn min_symmetric_eigenvalue_jacobi(mut a: DenseMatrix<f64>) -> f64 {
    let n = a.nrows();
    if n == 0 {
        return 0.0;
    }
    for _ in 0..64 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let abs_apq = a[(p, q)].abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq > 1e-14 {
                    apply_jacobi_rotation(&mut a, p, q);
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
fn validate_hessian_sym_psd(q: &DenseMatrix<f64>) -> Result<(), OptError> {
    let n = q.nrows();
    let q_inf = matrix_inf_norm(q);
    let tol = 1e-11 * (1.0 + q_inf);
    for i in 0..n {
        for j in (i + 1)..n {
            if (q[(i, j)] - q[(j, i)]).abs() > tol {
                return Err(OptError::InvalidParameter);
            }
        }
    }
    let mut q_sym = DenseMatrix::zeros(n, n);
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
        return Err(OptError::InvalidParameter);
    }
    Ok(())
}

#[verified_engine::verified(alloc_ok = "constructor")]
pub(super) fn validate_qp_inputs(
    q: &DenseMatrix<f64>,
    c: &DenseVector<f64>,
    a_eq: &DenseMatrix<f64>,
    b_eq: &DenseVector<f64>,
    a_ineq: &DenseMatrix<f64>,
    b_ineq: &DenseVector<f64>,
) -> Result<(), OptError> {
    let n = c.len();
    if q.nrows() != n
        || q.ncols() != n
        || (!b_eq.is_empty() && a_eq.ncols() != n)
        || a_eq.nrows() != b_eq.len()
        || (!b_ineq.is_empty() && a_ineq.ncols() != n)
        || a_ineq.nrows() != b_ineq.len()
    {
        return Err(OptError::InvalidDimension);
    }
    if n == 0
        || !q.iter().all(|v| v.is_finite())
        || !c.iter().all(|v| v.is_finite())
        || !a_eq.iter().all(|v| v.is_finite())
        || !b_eq.iter().all(|v| v.is_finite())
        || !a_ineq.iter().all(|v| v.is_finite())
        || !b_ineq.iter().all(|v| v.is_finite())
    {
        return Err(OptError::NonFiniteInput);
    }
    validate_hessian_sym_psd(q)
}

#[verified_engine::verified]
pub(super) fn is_feasible_point(qp: QpRef<'_>, x: &DenseVector<f64>, tol: f64) -> bool {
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
    qp: QpRef<'_>,
    ws: &mut QpWorkspace,
    x_out: &mut DenseVector<f64>,
    tol: f64,
) -> Result<bool, OptError> {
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
        c: core::mem::take(&mut ws.lp_c),
        a: core::mem::take(&mut ws.lp_a),
        b: core::mem::take(&mut ws.lp_b),
        senses: core::mem::take(&mut ws.lp_senses),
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
    qp: QpRef<'_>,
    x: &DenseVector<f64>,
    eq_mult: &DenseVector<f64>,
    ineq_mult: &DenseVector<f64>,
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
    let q_inf = matrix_inf_norm(qp.q);
    let c_inf = vector_inf_norm(qp.c);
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
