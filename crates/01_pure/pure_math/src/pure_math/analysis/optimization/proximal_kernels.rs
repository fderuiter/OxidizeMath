//! Private zero-allocation linear-algebra, Lipschitz estimation, Beck-Teboulle
//! backtracking, and proximal-gradient stopping kernels for [`super::L1RegularizedLeastSquares`].

use super::{OptimizationError, ProximalConfig, ProximalWorkspace, soft_threshold};
use nalgebra::{DMatrix, DVector};

#[verified_engine::verified]
pub(super) fn compute_ax_minus_y_and_grad(
    a: &DMatrix<f64>,
    x: &[f64],
    y: &[f64],
    residual: &mut [f64],
    grad: &mut [f64],
) -> f64 {
    for (r, res) in residual.iter_mut().enumerate() {
        *res = -y[r];
    }
    for (c, &xc) in x.iter().enumerate() {
        if xc != 0.0 {
            let col = a.column(c);
            for (r, res) in residual.iter_mut().enumerate() {
                *res += col[r] * xc;
            }
        }
    }
    let mut l2_sq = 0.0_f64;
    for &res in residual.iter() {
        l2_sq += res * res;
    }
    for (c, g) in grad.iter_mut().enumerate() {
        let col = a.column(c);
        let mut acc = 0.0;
        for (r, &res) in residual.iter().enumerate() {
            acc += col[r] * res;
        }
        *g = acc;
    }
    0.5 * l2_sq
}

#[verified_engine::verified]
pub(super) fn evaluate_smooth_lsq(
    a: &DMatrix<f64>,
    x: &[f64],
    y: &[f64],
    residual: &mut [f64],
) -> f64 {
    for (r, res) in residual.iter_mut().enumerate() {
        *res = -y[r];
    }
    for (c, &xc) in x.iter().enumerate() {
        if xc != 0.0 {
            let col = a.column(c);
            for (r, res) in residual.iter_mut().enumerate() {
                *res += col[r] * xc;
            }
        }
    }
    0.5 * residual.iter().map(|v| v * v).sum::<f64>()
}

#[verified_engine::verified]
fn power_iterate_gram(a: &DMatrix<f64>, ws: &mut ProximalWorkspace, iters: usize) -> f64 {
    let ncols = a.ncols();
    let nrows = a.nrows();
    let mut rayleigh = 0.0_f64;
    for _ in 0..iters {
        ws.residual.fill(0.0);
        for c in 0..ncols {
            let vc = ws.power_v[c];
            if vc != 0.0 {
                let col = a.column(c);
                for r in 0..nrows {
                    ws.residual[r] += col[r] * vc;
                }
            }
        }
        for c in 0..ncols {
            let col = a.column(c);
            let mut acc = 0.0;
            for r in 0..nrows {
                acc += col[r] * ws.residual[r];
            }
            ws.grad[c] = acc;
        }
        let norm = ws.grad.norm();
        if norm <= 1e-15 || !norm.is_finite() {
            break;
        }
        rayleigh = norm;
        for c in 0..ncols {
            ws.power_v[c] = ws.grad[c] / norm;
        }
    }
    rayleigh
}

#[verified_engine::verified]
pub(super) fn estimate_lipschitz_bound(a: &DMatrix<f64>, ws: &mut ProximalWorkspace) -> f64 {
    let ncols = a.ncols();
    let nrows = a.nrows();
    if ncols == 0 || nrows == 0 {
        return 1.0;
    }
    let mut v_norm_sq = 0.0_f64;
    for c in 0..ncols {
        let sign = if c % 2 == 0 { 1.0 } else { -1.0 };
        let val = sign * (0.5 + (((c + 1) as f64) * 0.618_033_988_749_894_9).fract());
        ws.power_v[c] = val;
        v_norm_sq += val * val;
    }
    let inv_norm = 1.0 / v_norm_sq.sqrt().max(1e-15);
    for c in 0..ncols {
        ws.power_v[c] *= inv_norm;
    }
    let rayleigh_signed = power_iterate_gram(a, ws, 24);

    let mut max_col = 0usize;
    let mut max_col_sq = -1.0_f64;
    for c in 0..ncols {
        let col = a.column(c);
        let col_sq: f64 = col.iter().map(|v| v * v).sum();
        if col_sq > max_col_sq {
            max_col_sq = col_sq;
            max_col = c;
        }
    }
    ws.power_v.fill(0.0);
    ws.power_v[max_col] = 1.0;
    let rayleigh_col = power_iterate_gram(a, ws, 16);

    let rayleigh = rayleigh_signed.max(rayleigh_col).max(max_col_sq);
    let frob_sq: f64 = a.iter().map(|v| v * v).sum();
    let base = if rayleigh > 1e-15 {
        (1.02 * rayleigh).min(frob_sq.max(rayleigh))
    } else {
        frob_sq
    };
    base.max(1e-12)
}

#[verified_engine::verified]
pub(super) fn validate_proximal_inputs(
    lambda: f64,
    a: &DMatrix<f64>,
    y: &DVector<f64>,
    x0: &DVector<f64>,
    config: &ProximalConfig,
    ws: &ProximalWorkspace,
    x_out: &DVector<f64>,
) -> Result<(), OptimizationError> {
    if a.nrows() != y.len() {
        return Err(OptimizationError::DimensionMismatch {
            expected: a.nrows(),
            actual: y.len(),
        });
    }
    if a.ncols() != x0.len() || x_out.len() != a.ncols() {
        return Err(OptimizationError::DimensionMismatch {
            expected: a.ncols(),
            actual: if a.ncols() != x0.len() {
                x0.len()
            } else {
                x_out.len()
            },
        });
    }
    if ws.residual.len() != a.nrows() || ws.grad.len() != a.ncols() || ws.x_cand.len() != a.ncols()
    {
        return Err(OptimizationError::DimensionMismatch {
            expected: a.ncols(),
            actual: ws.grad.len(),
        });
    }
    if !lambda.is_finite()
        || lambda < 0.0
        || !config.tolerance.is_finite()
        || config.tolerance <= 0.0
        || !a.iter().all(|v| v.is_finite())
        || !y.iter().all(|v| v.is_finite())
        || !x0.iter().all(|v| v.is_finite())
    {
        return Err(OptimizationError::InvalidInput {
            reason: "proximal inputs must be finite with lambda >= 0 and tolerance > 0".to_owned(),
        });
    }
    if let Some(eta) = config.step_size
        && (!eta.is_finite() || eta <= 0.0)
    {
        return Err(OptimizationError::InvalidInput {
            reason: "explicit proximal step_size must be finite and strictly positive".to_owned(),
        });
    }
    Ok(())
}

#[verified_engine::verified]
pub(super) fn evaluate_lasso_cost_in_place(
    lambda: f64,
    a: &DMatrix<f64>,
    x: &[f64],
    y: &[f64],
    residual: &mut [f64],
) -> f64 {
    let smooth = evaluate_smooth_lsq(a, x, y, residual);
    let l1: f64 = x.iter().map(|v| v.abs()).sum();
    smooth + lambda * l1
}

pub(super) struct ProximalStepInput<'a> {
    pub lambda: f64,
    pub a: &'a DMatrix<f64>,
    pub y: &'a [f64],
    pub z: &'a [f64],
    pub f_z: f64,
    pub grad_z: &'a [f64],
    pub backtrack: bool,
}

#[verified_engine::verified]
pub(super) fn proximal_step_with_backtracking(
    input: &ProximalStepInput<'_>,
    l_curr: &mut f64,
    residual: &mut [f64],
    x_cand: &mut [f64],
) -> Option<f64> {
    let max_bt = if input.backtrack { 60 } else { 1 };
    for _ in 0..max_bt {
        let eta = 1.0 / *l_curr;
        if !eta.is_finite() || eta <= 0.0 {
            return None;
        }
        let thresh = eta * input.lambda;
        let mut finite = true;
        let mut quad_lin = 0.0_f64;
        let mut diff_sq = 0.0_f64;
        for (i, slot) in x_cand.iter_mut().enumerate().take(input.z.len()) {
            let cand = soft_threshold(input.z[i] - eta * input.grad_z[i], thresh);
            if !cand.is_finite() {
                finite = false;
                break;
            }
            *slot = cand;
            let d = cand - input.z[i];
            quad_lin += input.grad_z[i] * d;
            diff_sq += d * d;
        }
        if !input.backtrack {
            return finite.then_some(eta);
        }
        if finite {
            let f_cand = evaluate_smooth_lsq(input.a, x_cand, input.y, residual);
            let q_upper = input.f_z + quad_lin + 0.5 * (*l_curr) * diff_sq;
            if f_cand.is_finite() && f_cand <= q_upper + 1e-12 * (1.0 + input.f_z) {
                return Some(eta);
            }
        }
        *l_curr *= 2.0;
        if !l_curr.is_finite() {
            return None;
        }
    }
    None
}

#[verified_engine::verified]
pub(super) fn proximal_grad_inf_norm(
    lambda: f64,
    a: &DMatrix<f64>,
    y: &[f64],
    x: &[f64],
    eta: f64,
    residual: &mut [f64],
    grad: &mut [f64],
) -> f64 {
    let _ = compute_ax_minus_y_and_grad(a, x, y, residual, grad);
    let thresh = eta * lambda;
    let inv_eta = 1.0 / eta;
    let mut max_pg = 0.0_f64;
    for i in 0..x.len() {
        let prox = soft_threshold(x[i] - eta * grad[i], thresh);
        max_pg = max_pg.max((x[i] - prox).abs() * inv_eta);
    }
    max_pg
}

// [cite:pure_math]
