//! Stack-allocated damped Levenberg-Marquardt nonlinear least-squares solvers (`k <= 6`).
// [cite:engine_opt]

#[path = "lm_system.rs"]
mod lm_system;

use crate::error::FitError;
use lm_system::{accumulate_normal_system, solve_lm_damped_step};
use math_scalars::series::PointSeries;
use math_scalars::{CompensatedDot, CompensatedSum, RealField};

/// Maximum outer Levenberg-Marquardt iterations before returning [`FitError::NonConvergence`].
pub const MAX_LM_ITERATIONS: usize = 80;

/// Maximum number of free parameters supported by stack-backed Levenberg-Marquardt regression.
pub const MAX_FIT_PARAMS: usize = 6;

const MAX_DAMPING_SUBSTEPS: usize = 12;

/// Minimizes $\sum_i (y_i - \hat{f}(x_i; \theta))^2$ via damped normal equations $(J^\top J + \lambda \operatorname{diag}(J^\top J))\delta = J^\top r$.
///
/// Reference: Levenberg (1944), DOI: 10.1090/qam/10666; Marquardt (1963), DOI: 10.1137/0111030;
/// [math_commons specification](../../../../../docs/math_specs/math_commons.md).
///
/// # Stability
/// Diagonal Marquardt damping $\lambda > 0$ regularizes rank-deficient Jacobians up to [`MAX_LM_ITERATIONS`] outer steps.
///
/// # Domain of Validity
/// Requires `1 <= initial_params.len() <= 4`, at least `initial_params.len()` finite `(x, y)` pairs, and finite `eval_jac` outputs.
#[cfg_attr(feature = "std", verified_engine::verified)]
pub fn levenberg_marquardt<P, F>(
    points: &P,
    initial_params: &[f64],
    eval_jac: F,
) -> Result<[f64; 4], FitError>
where
    P: PointSeries + ?Sized,
    F: Fn(f64, &[f64; 4]) -> (f64, [f64; 4]),
{
    lm_core::<4, P, _, _>(
        points,
        initial_params,
        finite_xy,
        false,
        &|x, th| eval_jac(x, th).0,
        &eval_jac,
    )
}

/// Minimizes $\sum_{i:\,\mathrm{domain\_ok}(x_i,y_i)} (y_i - \hat{f}(x_i; \theta))^2$ via damped Levenberg-Marquardt updates.
///
/// Reference: Marquardt (1963), DOI: 10.1137/0111030; [math_commons specification](../../../../../docs/math_specs/math_commons.md).
///
/// # Stability
/// Rejects steps producing non-finite residuals and increases damping $\lambda$ across up to `12` substeps per outer iteration.
///
/// # Domain of Validity
/// Requires `1 <= initial_params.len() <= 4` and at least `initial_params.len()` observations satisfying `domain_ok(x, y)`.
#[cfg_attr(feature = "std", verified_engine::verified)]
pub fn levenberg_marquardt_filtered<P, F>(
    points: &P,
    initial_params: &[f64],
    domain_ok: fn(f64, f64) -> bool,
    eval_jac: F,
) -> Result<[f64; 4], FitError>
where
    P: PointSeries + ?Sized,
    F: Fn(f64, &[f64; 4]) -> (f64, [f64; 4]),
{
    lm_core::<4, P, _, _>(
        points,
        initial_params,
        domain_ok,
        false,
        &|x, th| eval_jac(x, th).0,
        &eval_jac,
    )
}

/// Minimizes $\sum_i (y_i - \hat{f}(x_i; \theta))^2$ ($1 \le k \le 6$) using central finite-difference Jacobians $\partial_j \hat{f} \approx (\hat{f}(\theta + h_j e_j) - \hat{f}(\theta - h_j e_j)) / (2 h_j)$.
///
/// Reference: Moré (1978), DOI: 10.1007/BFb0067700; [math_commons specification](../../../../../docs/math_specs/math_commons.md).
///
/// # Stability
/// Step sizes scale with parameter magnitude $h_j = \epsilon^{1/3}\max(1, |\theta_j|)$ to balance truncation and cancellation error.
///
/// # Domain of Validity
/// Requires `1 <= initial_params.len() <= 6`, at least `initial_params.len()` finite points, and smooth finite `eval_fn` values near $\theta$.
#[cfg_attr(feature = "std", verified_engine::verified)]
pub fn levenberg_marquardt_numeric<P, F>(
    points: &P,
    initial_params: &[f64],
    eval_fn: F,
) -> Result<[f64; MAX_FIT_PARAMS], FitError>
where
    P: PointSeries + ?Sized,
    F: Fn(f64, &[f64]) -> Option<f64>,
{
    let k = initial_params.len();
    let eval_val = |x: f64, theta: &[f64; MAX_FIT_PARAMS]| -> f64 {
        eval_fn(x, &theta[..k]).unwrap_or(f64::NAN)
    };
    let eval_jac = |x: f64, theta: &[f64; MAX_FIT_PARAMS]| -> (f64, [f64; MAX_FIT_PARAMS]) {
        numeric_central_jacobian(x, theta, k, &eval_fn)
    };
    lm_core::<MAX_FIT_PARAMS, P, _, _>(
        points,
        initial_params,
        finite_xy,
        true,
        &eval_val,
        &eval_jac,
    )
}

/// Evaluates $\sum_i (y_i - \hat{f}(x_i; \theta))^2$ over finite points in `points`, returning
/// `None` if no finite points exist or any evaluation produces a non-finite residual.
#[cfg_attr(feature = "std", verified_engine::verified)]
pub fn sum_squared_errors_numeric<P, F>(points: &P, params: &[f64], eval_fn: F) -> Option<f64>
where
    P: PointSeries + ?Sized,
    F: Fn(f64, &[f64]) -> Option<f64>,
{
    let mut sse = CompensatedSum::<f64>::new();
    let mut any = false;
    for idx in 0..points.len() {
        let p = points.point_at(idx);
        if !finite_xy(p[0], p[1]) {
            continue;
        }
        let y_hat = eval_fn(p[0], params)?;
        if !y_hat.is_finite() {
            return None;
        }
        let r = p[1] - y_hat;
        sse.push(r * r);
        if !sse.total().is_finite() {
            return None;
        }
        any = true;
    }
    any.then_some(sse.total().max(0.0))
}

fn numeric_central_jacobian<F>(
    x: f64,
    theta: &[f64; MAX_FIT_PARAMS],
    k: usize,
    eval_fn: &F,
) -> (f64, [f64; MAX_FIT_PARAMS])
where
    F: Fn(f64, &[f64]) -> Option<f64>,
{
    let Some(y0) = eval_fn(x, &theta[..k]) else {
        return (f64::NAN, [0.0; MAX_FIT_PARAMS]);
    };
    if !y0.is_finite() {
        return (f64::NAN, [0.0; MAX_FIT_PARAMS]);
    }
    let mut work = *theta;
    let mut jac = [0.0_f64; MAX_FIT_PARAMS];
    for j in 0..k {
        let scale = if theta[j] != 0.0 { theta[j].abs() } else { 1.0 };
        let h = (6.055_454_452_393_34e-6 * scale).max(f64::MIN_POSITIVE);
        work[j] = theta[j] + h;
        let Some(yp) = eval_fn(x, &work[..k]) else {
            return (f64::NAN, [0.0; MAX_FIT_PARAMS]);
        };
        work[j] = theta[j] - h;
        let Some(ym) = eval_fn(x, &work[..k]) else {
            return (f64::NAN, [0.0; MAX_FIT_PARAMS]);
        };
        work[j] = theta[j];
        jac[j] = (yp - ym) / (2.0 * h);
    }
    (y0, jac)
}

pub(super) fn lm_core<const M: usize, P, V, J>(
    points: &P,
    initial_params: &[f64],
    domain_ok: fn(f64, f64) -> bool,
    allow_improved: bool,
    eval_val: &V,
    eval_jac: &J,
) -> Result<[f64; M], FitError>
where
    P: PointSeries + ?Sized,
    V: Fn(f64, &[f64; M]) -> f64,
    J: Fn(f64, &[f64; M]) -> (f64, [f64; M]),
{
    let (k, mut theta, initial_sse, y_norm) =
        init_lm_state(points, initial_params, domain_ok, eval_val)?;
    let (sse_zero, sse_accept) = lm_sse_thresholds(y_norm);
    if initial_sse <= sse_zero {
        return Ok(theta);
    }

    let (mut current_sse, mut lambda) = (initial_sse, 1e-3_f64);
    for _ in 0..MAX_LM_ITERATIONS {
        let (jtj, jtr, scaled_grad) = accumulate_normal_system(
            points,
            domain_ok,
            &theta,
            k,
            (current_sse, y_norm),
            eval_jac,
        )?;
        if scaled_grad <= 1e-6 || current_sse <= sse_zero {
            return Ok(theta);
        }
        let prev_sse = current_sse;
        let sys = LmLinearSystem {
            k,
            jtj: &jtj,
            jtr: &jtr,
        };
        let (accepted, rel_step) = try_lm_step(
            points,
            domain_ok,
            &mut theta,
            &mut current_sse,
            &mut lambda,
            &sys,
            eval_val,
        );
        if !accepted {
            return finish_lm(
                theta,
                scaled_grad,
                (current_sse, initial_sse, sse_accept),
                allow_improved,
            );
        }
        if lm_step_converged(lambda, rel_step, prev_sse, current_sse, sse_zero) {
            return Ok(theta);
        }
    }

    let (_, _, g_end) = accumulate_normal_system(
        points,
        domain_ok,
        &theta,
        k,
        (current_sse, y_norm),
        eval_jac,
    )?;
    finish_lm(
        theta,
        g_end,
        (current_sse, initial_sse, sse_accept),
        allow_improved,
    )
}

#[inline]
fn lm_step_converged(lambda: f64, rel_step: f64, prev: f64, curr: f64, sse_zero: f64) -> bool {
    lambda <= 1e4 && (rel_step <= 1e-8 || (prev - curr).abs() <= 1e-12 * prev.max(sse_zero))
}

#[inline]
fn lm_sse_thresholds(y_norm: f64) -> (f64, f64) {
    if y_norm > 0.0 {
        let y_tol = y_norm.rel_tol();
        let acc = 1e-12 * y_norm;
        (y_tol * y_tol, acc * acc)
    } else {
        (0.0, 0.0)
    }
}

fn finish_lm<const M: usize>(
    theta: [f64; M],
    grad: f64,
    sse_state: (f64, f64, f64),
    allow_improved: bool,
) -> Result<[f64; M], FitError> {
    let (current_sse, initial_sse, sse_accept) = sse_state;
    if grad <= 1e-4 || current_sse <= sse_accept || (allow_improved && current_sse < initial_sse) {
        Ok(theta)
    } else {
        Err(FitError::NonConvergence {
            iterations: MAX_LM_ITERATIONS,
        })
    }
}

fn init_lm_state<const M: usize, P, V>(
    points: &P,
    initial_params: &[f64],
    domain_ok: fn(f64, f64) -> bool,
    eval_val: &V,
) -> Result<(usize, [f64; M], f64, f64), FitError>
where
    P: PointSeries + ?Sized,
    V: Fn(f64, &[f64; M]) -> f64,
{
    let k = initial_params.len();
    if k == 0 || k > M {
        return Err(FitError::UnsupportedDegree { degree: k });
    }
    let mut theta = [0.0_f64; M];
    theta[..k].copy_from_slice(initial_params);
    let mut valid_n = 0usize;
    let mut y_sq = CompensatedDot::<f64>::new();
    let mut sse = CompensatedSum::<f64>::new();
    let mut sse_ok = true;
    for i in 0..points.len() {
        let p = points.point_at(i);
        if domain_ok(p[0], p[1]) {
            valid_n += 1;
            y_sq.push(p[1], p[1]);
            if sse_ok {
                let f_hat = eval_val(p[0], &theta);
                if f_hat.is_finite() {
                    let r = p[1] - f_hat;
                    sse.push(r * r);
                } else {
                    sse_ok = false;
                }
            }
        }
    }
    if valid_n < k {
        return Err(FitError::InsufficientPoints {
            required: k,
            actual: valid_n,
        });
    }
    let current_sse = if sse_ok {
        sse.total().max(0.0)
    } else {
        f64::NAN
    };
    if !current_sse.is_finite() {
        return Err(FitError::InvalidDomain {
            reason: "non-finite initial residual sum of squares",
        });
    }
    Ok((k, theta, current_sse, y_sq.sqrt_nonneg()))
}

#[inline]
fn finite_xy(x: f64, y: f64) -> bool {
    x.is_finite() && y.is_finite()
}

struct LmLinearSystem<'a, const M: usize> {
    k: usize,
    jtj: &'a [[f64; M]; M],
    jtr: &'a [f64; M],
}

fn try_lm_step<const M: usize, P, V>(
    points: &P,
    domain_ok: fn(f64, f64) -> bool,
    theta: &mut [f64; M],
    current_sse: &mut f64,
    lambda: &mut f64,
    sys: &LmLinearSystem<'_, M>,
    eval_val: &V,
) -> (bool, f64)
where
    P: PointSeries + ?Sized,
    V: Fn(f64, &[f64; M]) -> f64,
{
    let mut rel_step = 0.0_f64;
    for _ in 0..MAX_DAMPING_SUBSTEPS {
        let Ok(delta) = solve_lm_damped_step(sys.jtj, sys.jtr, sys.k, *lambda) else {
            *lambda *= 10.0;
            continue;
        };
        let mut candidate = *theta;
        rel_step = 0.0;
        for c in 0..sys.k {
            candidate[c] += delta[c];
            let scale = theta[c]
                .abs()
                .max(candidate[c].abs())
                .max(f64::MIN_POSITIVE);
            rel_step = rel_step.max(delta[c].abs() / scale);
        }
        let new_sse = sum_squared_errors(points, domain_ok, &candidate, eval_val);
        if new_sse.is_finite() && new_sse < *current_sse {
            *theta = candidate;
            *current_sse = new_sse;
            *lambda = (*lambda * 0.25).max(1e-12);
            return (true, rel_step);
        }
        *lambda *= 10.0;
        if *lambda > 1e12 || !lambda.is_finite() {
            break;
        }
    }
    (false, rel_step)
}

fn sum_squared_errors<const M: usize, P, V>(
    points: &P,
    domain_ok: fn(f64, f64) -> bool,
    theta: &[f64; M],
    eval_val: &V,
) -> f64
where
    P: PointSeries + ?Sized,
    V: Fn(f64, &[f64; M]) -> f64,
{
    let mut sse = CompensatedSum::<f64>::new();
    for idx in 0..points.len() {
        let p = points.point_at(idx);
        if !domain_ok(p[0], p[1]) {
            continue;
        }
        let f_hat = eval_val(p[0], theta);
        if !f_hat.is_finite() {
            return f64::NAN;
        }
        let r = p[1] - f_hat;
        sse.push(r * r);
    }
    let total = sse.total();
    if total.is_finite() {
        total.max(0.0)
    } else {
        f64::NAN
    }
}
