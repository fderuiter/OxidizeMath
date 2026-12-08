//! Pure-Rust continuous probability distribution evaluators (`Normal`, `ChiSquared`, `StudentsT`).
// [cite:attention_is_all_you_need_rust]

use super::gamma_beta::{erfc, erfc_inv, reg_incomplete_beta, reg_lower_incomplete_gamma};
use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

/// Probability density function of $\mathcal{N}(\mu, \sigma^2)$.
#[must_use]
#[verified_engine::verified]
pub fn normal_pdf(x: f64, mean: f64, std_dev: f64) -> f64 {
    if !x.is_finite() || !mean.is_finite() || !std_dev.is_finite() || std_dev <= 0.0 {
        return f64::NAN;
    }
    let z = (x - mean) / std_dev;
    let pdf = (-0.5 * z * z).exp() / (std_dev * (2.0 * PI).sqrt());
    debug_assert!(pdf >= 0.0);
    pdf
}

/// Cumulative distribution function of $\mathcal{N}(\mu, \sigma^2)$.
#[must_use]
#[verified_engine::verified]
pub fn normal_cdf(x: f64, mean: f64, std_dev: f64) -> f64 {
    if !x.is_finite() || !mean.is_finite() || !std_dev.is_finite() || std_dev <= 0.0 {
        return f64::NAN;
    }
    let z = (x - mean) / std_dev;
    let cdf = 0.5 * erfc(-z * FRAC_1_SQRT_2);
    debug_assert!((0.0..=1.0).contains(&cdf));
    cdf
}

/// Inverse CDF (quantile function) of $\mathcal{N}(\mu, \sigma^2)$ for $p \in (0, 1)$.
#[must_use]
#[verified_engine::verified]
pub fn normal_inverse_cdf(p: f64, mean: f64, std_dev: f64) -> f64 {
    if !p.is_finite() || !mean.is_finite() || !std_dev.is_finite() || std_dev <= 0.0 {
        return f64::NAN;
    }
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    let q = mean - SQRT_2 * std_dev * erfc_inv(2.0 * p);
    debug_assert!(q.is_finite());
    q
}

/// Cumulative distribution function of $\chi^2_\nu$ at `x`.
#[must_use]
#[verified_engine::verified]
pub fn chi_squared_cdf(x: f64, dof: f64) -> f64 {
    if !x.is_finite() || !dof.is_finite() || dof <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    let cdf = reg_lower_incomplete_gamma(0.5 * dof, 0.5 * x);
    debug_assert!((0.0..=1.0).contains(&cdf));
    cdf
}

/// Cumulative distribution function of Student's $t_\nu$ distribution at `t`.
#[must_use]
#[verified_engine::verified]
pub fn students_t_cdf(t: f64, dof: f64) -> f64 {
    if !t.is_finite() || !dof.is_finite() || dof <= 0.0 {
        return f64::NAN;
    }
    let x = dof / (t * t + dof);
    let ib = reg_incomplete_beta(0.5 * dof, 0.5, x);
    let cdf = if t >= 0.0 { 1.0 - 0.5 * ib } else { 0.5 * ib };
    debug_assert!((0.0..=1.0).contains(&cdf));
    cdf
}

/// Inverse CDF (quantile function) of Student's $t_\nu$ distribution via bracketed bisection.
#[must_use]
#[verified_engine::verified]
pub fn students_t_inverse_cdf(p: f64, dof: f64) -> f64 {
    if !p.is_finite() || !dof.is_finite() || dof <= 0.0 || p <= 0.0 || p >= 1.0 {
        return f64::NAN;
    }
    if (p - 0.5).abs() < 1e-16 {
        return 0.0;
    }
    let neg = p < 0.5;
    let target = if neg { 1.0 - p } else { p };
    let mut lo = 0.0_f64;
    let mut hi = normal_inverse_cdf(target, 0.0, 1.0).max(1.0);
    while students_t_cdf(hi, dof) < target && hi < 1e8 {
        hi *= 2.0;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if students_t_cdf(mid, dof) < target {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo) <= 1e-13 * hi.abs().max(1.0) {
            break;
        }
    }
    let val = 0.5 * (lo + hi);
    debug_assert!(val >= 0.0 && val.is_finite());
    if neg { -val } else { val }
}
