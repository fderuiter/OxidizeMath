//! Nonlinear parametric curve-fitting dispatch and metrics (`Exponential`, `PowerLaw`,
//! `Logarithmic`, `Logistic`, and `Sinusoidal`).
// [cite:engine_opt]

#[cfg(feature = "alloc")]
pub use super::format::format_nonlinear_formula;
use super::lm::{levenberg_marquardt, levenberg_marquardt_filtered, lm_core};
use super::seeds::{
    WeightedOlsAccum, scan_positive_xy_bounds, seed_exponential_shifted, seed_logarithmic,
    seed_logistic, seed_power_law, seed_sinusoidal,
};
use super::{CurveFit, FitModel};
use crate::error::FitError;
use math_scalars::series::PointSeries;
use math_scalars::{CompensatedSum, ComplexField, RealField, WeightedMoments};

/// Fits a nonlinear [`FitModel`] to `points` on the stack, returning [`FitError`] on failure.
#[cfg_attr(feature = "std", verified_engine::verified)]
pub fn fit_nonlinear<P: PointSeries + ?Sized>(
    points: &P,
    model: FitModel,
    log_mode: bool,
) -> Result<CurveFit, FitError> {
    match model {
        FitModel::Exponential => fit_exponential(points, log_mode),
        FitModel::PowerLaw => fit_power_law(points, log_mode),
        FitModel::Logarithmic => fit_logarithmic(points),
        FitModel::Logistic => fit_logistic(points),
        FitModel::Sinusoidal => fit_sinusoidal(points),
        FitModel::Linear | FitModel::Quadratic | FitModel::Cubic | FitModel::Quartic => {
            Err(FitError::InvalidDomain {
                reason: "polynomial FitModel passed to fit_nonlinear",
            })
        }
    }
}

fn pack_exponential_coeffs(a_u: f64, b: f64, x0: f64) -> ([f64; 5], usize) {
    if x0 == 0.0 || (x0.abs() <= 50.0 && (-b * x0).abs() <= 20.0) {
        let a = a_u * ComplexField::exp(-b * x0);
        if a.is_finite() && a > 0.0 {
            return ([a, b, 0.0, 0.0, 0.0], 2);
        }
    }
    ([a_u, b, x0, 0.0, 0.0], 3)
}

fn fit_exponential<P: PointSeries + ?Sized>(
    points: &P,
    log_mode: bool,
) -> Result<CurveFit, FitError> {
    if log_mode {
        return fit_exponential_log_mode(points);
    }
    let [a0, b0, x0] = seed_exponential_shifted(points)?;
    let refined = levenberg_marquardt(points, &[a0, b0], |x, p| {
        let u = x - x0;
        let arg = (p[1] * u).clamp(-700.0, 700.0);
        let e = ComplexField::exp(arg);
        (p[0] * e, [e, p[0] * u * e, 0.0, 0.0])
    })?;
    let (coeffs, coeff_len) = pack_exponential_coeffs(refined[0], refined[1], x0);
    let (r_squared, rmse, valid_n) = compute_nonlinear_metrics(
        points,
        FitModel::Exponential,
        &coeffs[..coeff_len],
        finite_xy,
    );
    Ok(CurveFit::new(
        FitModel::Exponential,
        coeffs,
        coeff_len,
        r_squared,
        rmse,
        0,
        valid_n,
        false,
        false,
        false,
    ))
}

fn fit_exponential_log_mode<P: PointSeries + ?Sized>(points: &P) -> Result<CurveFit, FitError> {
    let mut finite_n = 0usize;
    let mut x_min = f64::INFINITY;
    let mut y_min = f64::INFINITY;
    for i in 0..points.len() {
        let p = points.point_at(i);
        if p[0].is_finite() && p[1].is_finite() {
            finite_n += 1;
            x_min = x_min.min(p[0]);
            if p[1] > 0.0 {
                y_min = y_min.min(p[1]);
            }
        }
    }
    if finite_n < 2 {
        return Err(FitError::InsufficientPoints {
            required: 2,
            actual: finite_n,
        });
    }
    if !y_min.is_finite() {
        return Err(FitError::InvalidDomain {
            reason: "exponential log-space fit requires at least 2 points with y > 0",
        });
    }
    let x0 = if x_min.is_finite() { x_min } else { 0.0 };
    let mut acc = WeightedOlsAccum::default();
    for i in 0..points.len() {
        let p = points.point_at(i);
        if p[0].is_finite() && p[1].is_finite() && p[1] > 0.0 {
            acc.push(p[0] - x0, RealField::ln_1p((p[1] - y_min) / y_min), 1.0);
        }
    }
    if acc.sample_count() < 2 {
        return Err(FitError::InvalidDomain {
            reason: "exponential log-space fit requires at least 2 points with y > 0",
        });
    }
    let (alpha, b) = acc.solve()?;
    let (coeffs, coeff_len) = pack_exponential_coeffs(y_min * ComplexField::exp(alpha), b, x0);
    let (r_squared, rmse, valid_n) = compute_nonlinear_metrics(
        points,
        FitModel::Exponential,
        &coeffs[..coeff_len],
        finite_xy,
    );
    Ok(CurveFit::new(
        FitModel::Exponential,
        coeffs,
        coeff_len,
        r_squared,
        rmse,
        0,
        valid_n,
        false,
        false,
        true,
    ))
}

fn fit_power_law<P: PointSeries + ?Sized>(
    points: &P,
    log_mode: bool,
) -> Result<CurveFit, FitError> {
    if log_mode {
        return fit_power_law_log_mode(points);
    }
    let seed = seed_power_law(points)?;
    let refined = levenberg_marquardt_filtered(points, &seed, positive_x_xy, |x, p| {
        let xb = ComplexField::powf(x, p[1]);
        let f_hat = p[0] * xb;
        (f_hat, [xb, f_hat * ComplexField::ln(x), 0.0, 0.0])
    })?;
    let coeffs = [refined[0], refined[1], 0.0, 0.0, 0.0];
    let (r_squared, rmse, valid_n) =
        compute_nonlinear_metrics(points, FitModel::PowerLaw, &coeffs[..2], positive_x_xy);
    Ok(CurveFit::new(
        FitModel::PowerLaw,
        coeffs,
        2,
        r_squared,
        rmse,
        0,
        valid_n,
        false,
        false,
        false,
    ))
}

fn fit_power_law_log_mode<P: PointSeries + ?Sized>(points: &P) -> Result<CurveFit, FitError> {
    let (finite_n, pos_n, x_min, y_min, _) = scan_positive_xy_bounds(points);
    if finite_n < 2 {
        return Err(FitError::InsufficientPoints {
            required: 2,
            actual: finite_n,
        });
    }
    if pos_n < 2 || !x_min.is_finite() || !y_min.is_finite() {
        return Err(FitError::InvalidDomain {
            reason: "power-law log-space fit requires at least 2 points with x > 0 and y > 0",
        });
    }
    let mut acc = WeightedOlsAccum::default();
    for i in 0..points.len() {
        let p = points.point_at(i);
        if p[0].is_finite() && p[1].is_finite() && p[0] > 0.0 && p[1] > 0.0 {
            let u = RealField::ln_1p((p[0] - x_min) / x_min);
            let v = RealField::ln_1p((p[1] - y_min) / y_min);
            acc.push(u, v, 1.0);
        }
    }
    if acc.sample_count() < 2 {
        return Err(FitError::InvalidDomain {
            reason: "power-law log-space fit requires at least 2 points with x > 0 and y > 0",
        });
    }
    let (alpha, b) = acc.solve()?;
    let (s0, e0) = alpha.two_sum(ComplexField::ln(y_min));
    let (prod, prod_err) = b.two_prod(ComplexField::ln(x_min));
    let (s1, e1) = s0.two_sum(-prod);
    let ln_a = s1 + (e0 + e1 - prod_err);
    let coeffs = [ComplexField::exp(ln_a), b, 0.0, 0.0, 0.0];
    let (r_squared, rmse, valid_n) =
        compute_nonlinear_metrics(points, FitModel::PowerLaw, &coeffs[..2], positive_x_xy);
    Ok(CurveFit::new(
        FitModel::PowerLaw,
        coeffs,
        2,
        r_squared,
        rmse,
        0,
        valid_n,
        false,
        false,
        true,
    ))
}

fn fit_logarithmic<P: PointSeries + ?Sized>(points: &P) -> Result<CurveFit, FitError> {
    let [a, b] = seed_logarithmic(points)?;
    let coeffs = [a, b, 0.0, 0.0, 0.0];
    let (r_squared, rmse, valid_n) =
        compute_nonlinear_metrics(points, FitModel::Logarithmic, &coeffs[..2], positive_x_xy);
    Ok(CurveFit::new(
        FitModel::Logarithmic,
        coeffs,
        2,
        r_squared,
        rmse,
        0,
        valid_n,
        false,
        false,
        false,
    ))
}

fn fit_logistic<P: PointSeries + ?Sized>(points: &P) -> Result<CurveFit, FitError> {
    let seed = seed_logistic(points)?;
    let refined = levenberg_marquardt(points, &seed, |x, p| {
        let z = (-p[1] * (x - p[2])).clamp(-500.0, 500.0);
        let ez = ComplexField::exp(z);
        let denom = 1.0 + ez;
        let inv = 1.0 / denom;
        let factor = p[0] * ez * inv * inv;
        (p[0] * inv, [inv, factor * (x - p[2]), -factor * p[1], 0.0])
    })?;
    let coeffs = [refined[0], refined[1], refined[2], 0.0, 0.0];
    let (r_squared, rmse, valid_n) =
        compute_nonlinear_metrics(points, FitModel::Logistic, &coeffs[..3], finite_xy);
    Ok(CurveFit::new(
        FitModel::Logistic,
        coeffs,
        3,
        r_squared,
        rmse,
        0,
        valid_n,
        false,
        false,
        false,
    ))
}

fn min_finite_x<P: PointSeries + ?Sized>(points: &P) -> f64 {
    let mut x_min = f64::INFINITY;
    for i in 0..points.len() {
        let p = points.point_at(i);
        if p[0].is_finite() && p[1].is_finite() {
            x_min = x_min.min(p[0]);
        }
    }
    if x_min.is_finite() { x_min } else { 0.0 }
}

fn fit_sinusoidal<P: PointSeries + ?Sized>(points: &P) -> Result<CurveFit, FitError> {
    let seed = seed_sinusoidal(points)?;
    let x0 = min_finite_x(points);
    let mut phase_u = RealField::rem_euclid(seed[2] + seed[1] * x0, core::f64::consts::TAU);
    if phase_u > core::f64::consts::PI {
        phase_u -= core::f64::consts::TAU;
    }
    let shifted_seed = [seed[0], seed[1], phase_u, seed[3]];
    let refined = lm_core::<4, P, _, _>(
        points,
        &shifted_seed,
        finite_xy,
        false,
        &|x, p| p[0] * ComplexField::sin(p[1] * (x - x0) + p[2]) + p[3],
        &|x, p| {
            let u = x - x0;
            let (s, c) = ComplexField::sin_cos(p[1] * u + p[2]);
            (p[0] * s + p[3], [s, p[0] * u * c, p[0] * c, 1.0])
        },
    )?;
    let mut amp = refined[0];
    let mut phase = refined[2] - refined[1] * x0;
    if amp < 0.0 {
        amp = -amp;
        phase += core::f64::consts::PI;
    }
    phase = RealField::rem_euclid(phase, core::f64::consts::TAU);
    if phase > core::f64::consts::PI {
        phase -= core::f64::consts::TAU;
    }
    let coeffs = [amp, refined[1], phase, refined[3], 0.0];
    let (r_squared, rmse, valid_n) =
        compute_nonlinear_metrics(points, FitModel::Sinusoidal, &coeffs[..4], finite_xy);
    Ok(CurveFit::new(
        FitModel::Sinusoidal,
        coeffs,
        4,
        r_squared,
        rmse,
        0,
        valid_n,
        false,
        false,
        false,
    ))
}

#[inline]
fn finite_xy(x: f64, y: f64) -> bool {
    x.is_finite() && y.is_finite()
}

#[inline]
fn positive_x_xy(x: f64, y: f64) -> bool {
    x.is_finite() && y.is_finite() && x > 0.0
}

fn compute_nonlinear_metrics<P: PointSeries + ?Sized>(
    points: &P,
    model: FitModel,
    params: &[f64],
    domain_ok: fn(f64, f64) -> bool,
) -> (f64, f64, usize) {
    let mut moments = WeightedMoments::<f64>::new();
    let mut ss_res_acc = CompensatedSum::<f64>::new();
    let mut max_abs_y = 0.0_f64;
    for i in 0..points.len() {
        let p = points.point_at(i);
        if !domain_ok(p[0], p[1]) {
            continue;
        }
        let y_hat = eval_nonlinear_raw(model, params, p[0]);
        if y_hat.is_finite() {
            moments.push_value(p[1]);
            max_abs_y = max_abs_y.max(p[1].abs());
            let diff = p[1] - y_hat;
            ss_res_acc.push(diff * diff);
        }
    }
    let count = moments.count();
    if count == 0 {
        return (0.0, f64::NAN, 0);
    }
    let ss_tot = moments.sum_sq_x();
    let ss_res = ss_res_acc.total().max(0.0);
    let y_tol = max_abs_y.rel_tol();
    let ss_floor = (count as f64) * y_tol * y_tol;
    let r_squared = if ss_tot > ss_floor {
        (1.0 - ss_res / ss_tot).clamp(-10.0, 1.0)
    } else if ss_res <= ss_floor {
        1.0
    } else {
        0.0
    };
    (
        r_squared,
        ComplexField::sqrt(ss_res / (count as f64)),
        count,
    )
}

/// Evaluates nonlinear [`FitModel`] `model` with `params` at horizontal coordinate `x`.
#[inline]
#[must_use]
#[cfg_attr(feature = "std", verified_engine::verified)]
pub fn eval_nonlinear(model: FitModel, params: &[f64], x: f64) -> f64 {
    eval_nonlinear_raw(model, params, x)
}

#[inline]
pub(super) fn eval_nonlinear_raw(model: FitModel, params: &[f64], x: f64) -> f64 {
    match model {
        FitModel::Exponential if params.len() >= 2 => {
            let x0 = params.get(2).copied().unwrap_or(0.0);
            let arg = params[1] * (x - x0);
            if arg < -745.0 {
                0.0
            } else if arg > 709.0 {
                f64::NAN
            } else {
                params[0] * ComplexField::exp(arg)
            }
        }
        FitModel::PowerLaw if params.len() >= 2 => {
            if x <= 0.0 {
                f64::NAN
            } else {
                params[0] * ComplexField::powf(x, params[1])
            }
        }
        FitModel::Logarithmic if params.len() >= 2 => {
            if x <= 0.0 {
                f64::NAN
            } else {
                params[0] + params[1] * ComplexField::ln(x)
            }
        }
        FitModel::Logistic if params.len() >= 3 => {
            let z = (-params[1] * (x - params[2])).clamp(-500.0, 500.0);
            params[0] / (1.0 + ComplexField::exp(z))
        }
        FitModel::Sinusoidal if params.len() >= 4 => {
            params[0] * ComplexField::sin(params[1] * x + params[2]) + params[3]
        }
        _ => f64::NAN,
    }
}
