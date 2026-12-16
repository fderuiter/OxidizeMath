// [cite:engine_opt]
//! Private zero-allocation linear-algebra, Lipschitz estimation, Beck-Teboulle
//! backtracking, and proximal-gradient stopping kernels for [`super::L1RegularizedLeastSquares`].

use super::{ProximalConfig, ProximalWorkspace, soft_threshold};
use crate::error::OptError;
use math_scalars::{ComplexField, DenseMatrix, DenseVector, RealField};

#[verified_engine::verified]
pub(super) fn compute_ax_minus_y_and_grad(
    a: &DenseMatrix<f64>,
    x: &[f64],
    y: &[f64],
    residual: &mut [f64],
    grad: &mut [f64],
) -> f64 {
    debug_assert_eq!(a.nrows(), y.len());
    debug_assert_eq!(a.nrows(), residual.len());
    debug_assert_eq!(a.ncols(), x.len());
    debug_assert_eq!(a.ncols(), grad.len());
    for (r, res) in residual.iter_mut().enumerate() {
        *res = -y[r];
    }
    for (c, &xc) in x.iter().enumerate() {
        if xc != 0.0 {
            for (r, res) in residual.iter_mut().enumerate() {
                *res += a[(r, c)] * xc;
            }
        }
    }
    let mut l2_sq = 0.0_f64;
    for &res in residual.iter() {
        l2_sq += res * res;
    }
    for (c, g) in grad.iter_mut().enumerate() {
        let mut acc = 0.0;
        for (r, &res) in residual.iter().enumerate() {
            acc += a[(r, c)] * res;
        }
        *g = acc;
    }
    0.5 * l2_sq
}

#[verified_engine::verified]
pub(super) fn evaluate_smooth_lsq(
    a: &DenseMatrix<f64>,
    x: &[f64],
    y: &[f64],
    residual: &mut [f64],
) -> f64 {
    debug_assert_eq!(a.nrows(), y.len());
    debug_assert_eq!(a.nrows(), residual.len());
    debug_assert_eq!(a.ncols(), x.len());
    for (r, res) in residual.iter_mut().enumerate() {
        *res = -y[r];
    }
    for (c, &xc) in x.iter().enumerate() {
        if xc != 0.0 {
            for (r, res) in residual.iter_mut().enumerate() {
                *res += a[(r, c)] * xc;
            }
        }
    }
    0.5 * residual.iter().map(|v| v * v).sum::<f64>()
}

#[verified_engine::verified]
fn power_iterate_gram(a: &DenseMatrix<f64>, ws: &mut ProximalWorkspace, iters: usize) -> f64 {
    let ncols = a.ncols();
    let nrows = a.nrows();
    debug_assert_eq!(ws.residual.len(), nrows);
    debug_assert_eq!(ws.grad.len(), ncols);
    debug_assert_eq!(ws.power_v.len(), ncols);
    let mut rayleigh = 0.0_f64;
    for _ in 0..iters {
        ws.residual.fill(0.0);
        for c in 0..ncols {
            let vc = ws.power_v[c];
            if vc != 0.0 {
                for r in 0..nrows {
                    ws.residual[r] += a[(r, c)] * vc;
                }
            }
        }
        for c in 0..ncols {
            let mut acc = 0.0;
            for r in 0..nrows {
                acc += a[(r, c)] * ws.residual[r];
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
pub(super) fn estimate_lipschitz_bound(a: &DenseMatrix<f64>, ws: &mut ProximalWorkspace) -> f64 {
    let ncols = a.ncols();
    let nrows = a.nrows();
    if ncols == 0 || nrows == 0 {
        return 1.0;
    }
    let mut v_norm_sq = 0.0_f64;
    for c in 0..ncols {
        let sign = if c % 2 == 0 { 1.0 } else { -1.0 };
        let prod = ((c + 1) as f64) * 0.618_033_988_749_894_9;
        let frac = prod - RealField::floor(prod);
        let val = sign * (0.5 + frac);
        ws.power_v[c] = val;
        v_norm_sq += val * val;
    }
    let inv_norm = 1.0 / ComplexField::sqrt(v_norm_sq).max(1e-15);
    for c in 0..ncols {
        ws.power_v[c] *= inv_norm;
    }
    let rayleigh_signed = power_iterate_gram(a, ws, 24);

    let mut max_col = 0usize;
    let mut max_col_sq = -1.0_f64;
    for c in 0..ncols {
        let col_sq: f64 = (0..nrows).map(|r| a[(r, c)] * a[(r, c)]).sum();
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
    let bound = base.max(1e-12);
    debug_assert!(bound > 0.0 && bound.is_finite());
    bound
}

#[verified_engine::verified]
pub(super) fn validate_proximal_inputs(
    lambda: f64,
    a: &DenseMatrix<f64>,
    y: &DenseVector<f64>,
    x0: &DenseVector<f64>,
    config: &ProximalConfig,
    ws: &ProximalWorkspace,
    x_out: &DenseVector<f64>,
) -> Result<(), OptError> {
    if a.nrows() != y.len()
        || a.ncols() != x0.len()
        || x_out.len() != a.ncols()
        || ws.residual.len() != a.nrows()
        || ws.grad.len() != a.ncols()
        || ws.x_cand.len() != a.ncols()
    {
        return Err(OptError::InvalidDimension);
    }
    if !lambda.is_finite()
        || lambda < 0.0
        || !config.tolerance.is_finite()
        || config.tolerance <= 0.0
        || !a.iter().all(|v| v.is_finite())
        || !y.iter().all(|v| v.is_finite())
        || !x0.iter().all(|v| v.is_finite())
    {
        return Err(OptError::InvalidParameter);
    }
    if let Some(eta) = config.step_size
        && (!eta.is_finite() || eta <= 0.0)
    {
        return Err(OptError::InvalidParameter);
    }
    Ok(())
}

#[verified_engine::verified]
pub(super) fn evaluate_lasso_cost_in_place(
    lambda: f64,
    a: &DenseMatrix<f64>,
    x: &[f64],
    y: &[f64],
    residual: &mut [f64],
) -> f64 {
    debug_assert!(lambda >= 0.0);
    let smooth = evaluate_smooth_lsq(a, x, y, residual);
    let l1: f64 = x.iter().map(|v| v.abs()).sum();
    smooth + lambda * l1
}

pub(super) struct ProximalStepInput<'a> {
    pub lambda: f64,
    pub a: &'a DenseMatrix<f64>,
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
    a: &DenseMatrix<f64>,
    y: &[f64],
    x: &[f64],
    eta: f64,
    residual: &mut [f64],
    grad: &mut [f64],
) -> f64 {
    debug_assert!(eta > 0.0 && eta.is_finite());
    debug_assert_eq!(x.len(), grad.len());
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
