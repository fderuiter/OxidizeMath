//! Internal zero-allocation tableau assembly, Bland anti-cycling pivot rules,
//! Phase I artificial basis cleanup, and primal/dual extraction for [`super::SimplexSolver`].

use super::{LinearProgram, LpConstraintSense, LpPivotStep, OptimizationError, SimplexWorkspace};
use math_scalars::DenseVector as DVector;

#[derive(Clone, Copy)]
pub(super) struct TableauDims {
    pub num_orig: usize,
    pub num_constraints: usize,
    pub num_real: usize,
    pub num_artificial: usize,
    pub total_vars: usize,
    pub rhs_col: usize,
}

#[derive(Clone, Copy)]
pub(super) struct PivotLoopStats {
    pub iterations: usize,
    pub unbounded: bool,
}

#[verified_engine::verified]
pub(super) fn assemble_tableau(
    lp: &LinearProgram,
    ws: &mut SimplexWorkspace,
    tol: f64,
) -> TableauDims {
    let n = lp.c.len();
    let m = lp.b.len();
    ws.tableau.fill(0.0);

    let mut num_slack_surplus = 0;
    let mut num_artificial = 0;
    for r in 0..m {
        let flip = lp.b[r] < -tol;
        ws.row_flipped[r] = flip;
        let effective_sense = match (lp.senses[r], flip) {
            (LpConstraintSense::LessEqual, false) => LpConstraintSense::LessEqual,
            (LpConstraintSense::LessEqual, true) => LpConstraintSense::GreaterEqual,
            (LpConstraintSense::GreaterEqual, false) => LpConstraintSense::GreaterEqual,
            (LpConstraintSense::GreaterEqual, true) => LpConstraintSense::LessEqual,
            (LpConstraintSense::Equal, _) => LpConstraintSense::Equal,
        };
        match effective_sense {
            LpConstraintSense::LessEqual => num_slack_surplus += 1,
            LpConstraintSense::GreaterEqual => {
                num_slack_surplus += 1;
                num_artificial += 1;
            }
            LpConstraintSense::Equal => num_artificial += 1,
        }
    }

    let num_real = n + num_slack_surplus;
    let total_vars = num_real + num_artificial;
    let rhs_col = total_vars;
    let mut next_slack = n;
    let mut next_art = num_real;

    for r in 0..m {
        let sign = if ws.row_flipped[r] { -1.0 } else { 1.0 };
        for c in 0..n {
            ws.tableau[(r, c)] = sign * lp.a[(r, c)];
        }
        ws.tableau[(r, rhs_col)] = (sign * lp.b[r]).max(0.0);
        let effective_sense = match (lp.senses[r], ws.row_flipped[r]) {
            (LpConstraintSense::LessEqual, false) | (LpConstraintSense::GreaterEqual, true) => {
                LpConstraintSense::LessEqual
            }
            (LpConstraintSense::GreaterEqual, false) | (LpConstraintSense::LessEqual, true) => {
                LpConstraintSense::GreaterEqual
            }
            (LpConstraintSense::Equal, _) => LpConstraintSense::Equal,
        };
        match effective_sense {
            LpConstraintSense::LessEqual => {
                ws.tableau[(r, next_slack)] = 1.0;
                ws.basis[r] = next_slack;
                ws.unit_cols[r] = next_slack;
                next_slack += 1;
            }
            LpConstraintSense::GreaterEqual => {
                ws.tableau[(r, next_slack)] = -1.0;
                next_slack += 1;
                ws.tableau[(r, next_art)] = 1.0;
                ws.basis[r] = next_art;
                ws.unit_cols[r] = next_art;
                next_art += 1;
            }
            LpConstraintSense::Equal => {
                ws.tableau[(r, next_art)] = 1.0;
                ws.basis[r] = next_art;
                ws.unit_cols[r] = next_art;
                next_art += 1;
            }
        }
    }

    TableauDims {
        num_orig: n,
        num_constraints: m,
        num_real,
        num_artificial,
        total_vars,
        rhs_col,
    }
}

#[verified_engine::verified]
pub(super) fn init_phase_one_costs(dims: &TableauDims, ws: &mut SimplexWorkspace) {
    let m = dims.num_constraints;
    for c in 0..=dims.rhs_col {
        ws.tableau[(m, c)] = if c >= dims.num_real && c < dims.total_vars {
            1.0
        } else {
            0.0
        };
    }
    for r in 0..m {
        if ws.basis[r] >= dims.num_real {
            for c in 0..=dims.rhs_col {
                ws.tableau[(m, c)] -= ws.tableau[(r, c)];
            }
        }
    }
}

#[verified_engine::verified]
pub(super) fn init_phase_two_costs(
    dims: &TableauDims,
    orig_c: &DVector<f64>,
    ws: &mut SimplexWorkspace,
) {
    let m = dims.num_constraints;
    for c in 0..=dims.rhs_col {
        ws.tableau[(m, c)] = if c < dims.num_orig { orig_c[c] } else { 0.0 };
    }
    for r in 0..m {
        let basic_col = ws.basis[r];
        let cb = if basic_col < dims.num_orig {
            orig_c[basic_col]
        } else {
            0.0
        };
        if cb != 0.0 {
            for c in 0..=dims.rhs_col {
                ws.tableau[(m, c)] -= cb * ws.tableau[(r, c)];
            }
        }
    }
}

#[verified_engine::verified]
fn pivot_tableau_in_place(dims: &TableauDims, ws: &mut SimplexWorkspace, row: usize, col: usize) {
    let m = dims.num_constraints;
    let inv_piv = 1.0 / ws.tableau[(row, col)];
    for c in 0..=dims.rhs_col {
        ws.tableau[(row, c)] *= inv_piv;
    }
    ws.tableau[(row, col)] = 1.0;

    for r in 0..=m {
        if r == row {
            continue;
        }
        let factor = ws.tableau[(r, col)];
        if factor != 0.0 {
            for c in 0..=dims.rhs_col {
                ws.tableau[(r, c)] -= factor * ws.tableau[(row, c)];
            }
            ws.tableau[(r, col)] = 0.0;
        }
    }
    ws.basis[row] = col;
}

#[verified_engine::verified]
fn record_phase_two_snapshot(
    dims: &TableauDims,
    ws: &mut SimplexWorkspace,
    orig_c: &DVector<f64>,
    iteration: usize,
    entering_col: usize,
    leaving_row: usize,
) {
    if ws.pivot_history.len() >= ws.max_pivot_history {
        return;
    }
    let mut v2d = [0.0, 0.0];
    let mut obj = 0.0;
    for r in 0..dims.num_constraints {
        let bcol = ws.basis[r];
        let val = ws.tableau[(r, dims.rhs_col)].max(0.0);
        if bcol < 2 {
            v2d[bcol] = val;
        }
        if bcol < dims.num_orig {
            obj += orig_c[bcol] * val;
        }
    }
    ws.pivot_history.push(LpPivotStep {
        iteration,
        phase: 2,
        entering_col,
        leaving_row,
        vertex_2d: v2d,
        objective: obj,
    });
}

#[verified_engine::verified]
fn select_bland_leaving_row(
    dims: &TableauDims,
    ws: &SimplexWorkspace,
    enter_col: usize,
    tol: f64,
) -> Option<usize> {
    let mut min_ratio = f64::INFINITY;
    let mut found = false;
    for r in 0..dims.num_constraints {
        let a_rc = ws.tableau[(r, enter_col)];
        if a_rc <= tol {
            continue;
        }
        let ratio = ws.tableau[(r, dims.rhs_col)] / a_rc;
        if !found || ratio < min_ratio {
            min_ratio = ratio;
            found = true;
        }
    }
    if !found {
        return None;
    }
    let tie_tol = 16.0 * f64::EPSILON * (1.0 + min_ratio.abs());
    let mut best_row: Option<usize> = None;
    let mut best_basic = usize::MAX;
    for r in 0..dims.num_constraints {
        let a_rc = ws.tableau[(r, enter_col)];
        if a_rc <= tol {
            continue;
        }
        let ratio = ws.tableau[(r, dims.rhs_col)] / a_rc;
        if ratio <= min_ratio + tie_tol && ws.basis[r] < best_basic {
            best_basic = ws.basis[r];
            best_row = Some(r);
        }
    }
    best_row
}

#[verified_engine::verified]
pub(super) fn run_simplex_pivots(
    dims: &TableauDims,
    ws: &mut SimplexWorkspace,
    scan_cols: usize,
    phase: u8,
    max_iters: usize,
    tol: f64,
    orig_c: &DVector<f64>,
) -> Result<PivotLoopStats, OptimizationError> {
    let m = dims.num_constraints;
    if phase == 2 {
        record_phase_two_snapshot(dims, ws, orig_c, 0, usize::MAX, usize::MAX);
    }
    for iter in 0..max_iters {
        let mut enter_col: Option<usize> = None;
        for c in 0..scan_cols {
            if ws.tableau[(m, c)] < -tol {
                enter_col = Some(c);
                break;
            }
        }
        let Some(ecol) = enter_col else {
            return Ok(PivotLoopStats {
                iterations: iter,
                unbounded: false,
            });
        };
        let Some(lrow) = select_bland_leaving_row(dims, ws, ecol, tol) else {
            return Ok(PivotLoopStats {
                iterations: iter,
                unbounded: true,
            });
        };
        pivot_tableau_in_place(dims, ws, lrow, ecol);
        if phase == 2 {
            record_phase_two_snapshot(dims, ws, orig_c, iter + 1, ecol, lrow);
        }
    }
    Err(OptimizationError::InvalidInput {
        reason: "Simplex solver exceeded max_iterations".to_owned(),
    })
}

#[verified_engine::verified]
pub(super) fn has_positive_basic_artificial(
    dims: &TableauDims,
    ws: &SimplexWorkspace,
    cutoff: f64,
) -> bool {
    for r in 0..dims.num_constraints {
        if ws.basis[r] >= dims.num_real && ws.tableau[(r, dims.rhs_col)] > cutoff {
            return true;
        }
    }
    false
}

#[verified_engine::verified]
fn pivot_preserves_nonneg_rhs(
    dims: &TableauDims,
    ws: &SimplexWorkspace,
    row: usize,
    col: usize,
    tol: f64,
) -> bool {
    let piv = ws.tableau[(row, col)];
    if piv <= tol {
        return false;
    }
    let rhs_row = ws.tableau[(row, dims.rhs_col)];
    for i in 0..dims.num_constraints {
        if i == row {
            continue;
        }
        let updated = ws.tableau[(i, dims.rhs_col)] - (ws.tableau[(i, col)] / piv) * rhs_row;
        if updated < -tol {
            return false;
        }
    }
    true
}

#[verified_engine::verified]
pub(super) fn drive_artificials_from_basis(
    dims: &TableauDims,
    ws: &mut SimplexWorkspace,
    tol: f64,
) {
    for r in 0..dims.num_constraints {
        if ws.basis[r] < dims.num_real {
            continue;
        }
        let rhs = ws.tableau[(r, dims.rhs_col)];
        if rhs.abs() <= tol {
            ws.tableau[(r, dims.rhs_col)] = 0.0;
            let mut best_col: Option<usize> = None;
            let mut best_mag = tol;
            for c in 0..dims.num_real {
                let mag = ws.tableau[(r, c)].abs();
                if mag > best_mag {
                    best_mag = mag;
                    best_col = Some(c);
                }
            }
            if let Some(col) = best_col {
                pivot_tableau_in_place(dims, ws, r, col);
            }
        } else if rhs > tol {
            let mut best_col: Option<usize> = None;
            let mut best_piv = tol;
            for c in 0..dims.num_real {
                let piv = ws.tableau[(r, c)];
                if piv > best_piv && pivot_preserves_nonneg_rhs(dims, ws, r, c, tol) {
                    best_piv = piv;
                    best_col = Some(c);
                }
            }
            if let Some(col) = best_col {
                pivot_tableau_in_place(dims, ws, r, col);
            }
        }
    }
}

#[verified_engine::verified]
pub(super) fn verify_lp_primal_feasibility(
    lp: &LinearProgram,
    dims: &TableauDims,
    ws: &SimplexWorkspace,
    x_out: &DVector<f64>,
    tol: f64,
) -> bool {
    if !x_out.iter().all(|v| v.is_finite()) {
        return false;
    }
    let x_inf = x_out.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let nonneg_tol = 10.0 * tol * (1.0 + x_inf);
    for r in 0..dims.num_constraints {
        if ws.tableau[(r, dims.rhs_col)] < -nonneg_tol {
            return false;
        }
    }
    if x_out.iter().any(|&v| v < -nonneg_tol) {
        return false;
    }
    for r in 0..lp.b.len() {
        let mut lhs = 0.0_f64;
        let mut row_inf = 0.0_f64;
        for c in 0..lp.c.len() {
            let a_rc = lp.a[(r, c)];
            lhs += a_rc * x_out[c];
            row_inf += a_rc.abs();
        }
        let ctol = 100.0 * tol * (1.0 + lp.b[r].abs() + row_inf * x_inf);
        let ok = match lp.senses[r] {
            LpConstraintSense::LessEqual => lhs <= lp.b[r] + ctol,
            LpConstraintSense::GreaterEqual => lhs >= lp.b[r] - ctol,
            LpConstraintSense::Equal => (lhs - lp.b[r]).abs() <= ctol,
        };
        if !ok {
            return false;
        }
    }
    true
}

#[verified_engine::verified]
pub(super) fn extract_lp_outputs(
    dims: &TableauDims,
    orig_c: &DVector<f64>,
    ws: &SimplexWorkspace,
    x_out: &mut DVector<f64>,
    shadow_out: &mut DVector<f64>,
) -> f64 {
    x_out.fill(0.0);
    let m = dims.num_constraints;
    for r in 0..m {
        let bcol = ws.basis[r];
        if bcol < dims.num_orig {
            x_out[bcol] = ws.tableau[(r, dims.rhs_col)].max(0.0);
        }
    }
    for r in 0..m {
        let sign = if ws.row_flipped[r] { -1.0 } else { 1.0 };
        let ucol = ws.unit_cols[r];
        shadow_out[r] = -sign * ws.tableau[(m, ucol)];
    }
    let mut obj = 0.0;
    for i in 0..dims.num_orig {
        obj += orig_c[i] * x_out[i];
    }
    obj
}

// [cite:pure_math]
