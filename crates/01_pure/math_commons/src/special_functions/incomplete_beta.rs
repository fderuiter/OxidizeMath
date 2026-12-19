// [cite:math_commons]
//! Private `#![no_std]` regularized incomplete Beta solvers: adaptive modified Lentz
//! continued fraction and 18-point Gauss-Legendre logit-quadrature for large parameters.

use super::ln_gamma;
use core::f64::consts::PI;
use libm::{exp, expm1, fabs, log, log1p, sqrt};

/// Positive abscissae of the 18-point Gauss-Legendre quadrature rule on $[-1, 1]$.
const GL18_NODES: [f64; 9] = [
    9.915_651_684_209_31e-1,
    9.558_239_495_713_977e-1,
    8.926_024_664_975_557e-1,
    8.037_049_589_725_231e-1,
    6.916_870_430_603_532e-1,
    5.597_708_310_739_475e-1,
    4.117_511_614_628_426e-1,
    2.518_862_256_915_055e-1,
    8.477_501_304_173_53e-2,
];

/// Weights corresponding to [`GL18_NODES`] on $[-1, 1]$.
const GL18_WEIGHTS: [f64; 9] = [
    2.161_601_352_648_314_5e-2,
    4.971_454_889_496_984e-2,
    7.642_573_025_488_918e-2,
    1.009_420_441_062_872_2e-1,
    1.225_552_067_114_783_6e-1,
    1.406_429_146_706_506_2e-1,
    1.546_846_751_262_653e-1,
    1.642_764_837_458_326_7e-1,
    1.691_423_829_631_435_4e-1,
];

/// Stirling asymptotic correction $\Delta(z) = \ln\Gamma(z) - (z - \tfrac{1}{2})\ln z + z - \tfrac{1}{2}\ln(2\pi)$.
#[verified_engine::verified]
fn stirling_delta(z: f64) -> f64 {
    let inv = 1.0 / z;
    let inv2 = inv * inv;
    inv * (1.0 / 12.0
        - inv2 * (1.0 / 360.0 - inv2 * (1.0 / 1260.0 - inv2 * (1.0 / 1680.0 - inv2 / 1188.0))))
}

/// Evaluates $e^z - 1 - z$ without catastrophic cancellation for small $|z|$.
#[verified_engine::verified]
fn expm1_minus_x(z: f64) -> f64 {
    if fabs(z) < 0.05 {
        z * z
            * (0.5
                + z * (1.0 / 6.0
                    + z * (1.0 / 24.0 + z * (1.0 / 120.0 + z * (1.0 / 720.0 + z / 5040.0)))))
    } else {
        expm1(z) - z
    }
}

/// Log-density of the logit-shifted Beta variable $u = \ln\frac{t}{1-t} - \ln\frac{a}{b}$.
#[verified_engine::verified]
fn logit_beta_log_density(a_plus_b: f64, p: f64, q: f64, log_norm: f64, u: f64) -> f64 {
    let arg = q * expm1_minus_x(-p * u) + p * expm1_minus_x(q * u);
    log_norm - a_plus_b * log1p(arg)
}

/// Integrates the logit-shifted Beta density on `[lo, hi]` with the 18-point Gauss-Legendre rule.
#[verified_engine::verified]
fn gl18_logit_panel(a_plus_b: f64, p: f64, q: f64, log_norm: f64, lo: f64, hi: f64) -> f64 {
    let mid = 0.5 * (lo + hi);
    let half = 0.5 * (hi - lo);
    let mut acc = 0.0;
    for i in 0..9 {
        let dx = half * GL18_NODES[i];
        let v_lo = logit_beta_log_density(a_plus_b, p, q, log_norm, mid - dx);
        let v_hi = logit_beta_log_density(a_plus_b, p, q, log_norm, mid + dx);
        let f_lo = if v_lo > -745.0 { exp(v_lo) } else { 0.0 };
        let f_hi = if v_hi > -745.0 { exp(v_hi) } else { 0.0 };
        acc += GL18_WEIGHTS[i] * (f_lo + f_hi);
    }
    half * acc
}

/// Evaluates $I_x(a, b)$ for large $a, b \ge 3000$ via 2-panel 18-point Gauss-Legendre logit
/// quadrature in the bulk, or cancellation-free Stirling prefactor + `betacf` in far tails.
#[verified_engine::verified]
fn reg_beta_large(a: f64, b: f64, x: f64) -> f64 {
    let a_plus_b = a + b;
    let p = a / a_plus_b;
    let q = b / a_plus_b;
    let sigma = sqrt(1.0 / a + 1.0 / b);
    let ux = log(x) - log1p(-x) + log(b) - log(a);
    let log_norm = 0.5 * (-log(1.0 / a + 1.0 / b) - log(2.0 * PI)) + stirling_delta(a_plus_b)
        - stirling_delta(a)
        - stirling_delta(b);
    if fabs(ux) <= 10.0 * sigma {
        if ux > 0.0 {
            let tail = gl18_logit_panel(a_plus_b, p, q, log_norm, ux, ux + 4.5 * sigma)
                + gl18_logit_panel(
                    a_plus_b,
                    p,
                    q,
                    log_norm,
                    ux + 4.5 * sigma,
                    ux + 10.0 * sigma,
                );
            return (1.0 - tail).clamp(0.0, 1.0);
        }
        let tail = gl18_logit_panel(
            a_plus_b,
            p,
            q,
            log_norm,
            ux - 10.0 * sigma,
            ux - 4.5 * sigma,
        ) + gl18_logit_panel(a_plus_b, p, q, log_norm, ux - 4.5 * sigma, ux);
        return tail.clamp(0.0, 1.0);
    }
    let log_bt = logit_beta_log_density(a_plus_b, p, q, log_norm, ux);
    let bt = if log_bt > -745.0 { exp(log_bt) } else { 0.0 };
    if x < (a + 1.0) / (a_plus_b + 2.0) {
        (bt * betacf(a, b, x) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - bt * betacf(b, a, 1.0 - x) / b).clamp(0.0, 1.0)
    }
}

/// Evaluates $\ln\bigl(x^a (1 - x)^b / B(a, b)\bigr)$ without cancellation for $a, b \ge 20$.
#[verified_engine::verified]
fn beta_log_prefactor(a: f64, b: f64, x: f64) -> f64 {
    if a >= 20.0 && b >= 20.0 {
        let a_plus_b = a + b;
        let p = a / a_plus_b;
        let q = b / a_plus_b;
        let ux = log(x) - log1p(-x) + log(b) - log(a);
        let log_norm = 0.5 * (-log(1.0 / a + 1.0 / b) - log(2.0 * PI)) + stirling_delta(a_plus_b)
            - stirling_delta(a)
            - stirling_delta(b);
        logit_beta_log_density(a_plus_b, p, q, log_norm, ux)
    } else {
        ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * log(x) + b * log1p(-x)
    }
}

/// Modified Lentz continued fraction for $I_x(a, b)$ with scaled iteration budget.
#[verified_engine::verified]
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    let max_iter = (400.0 + 16.0 * sqrt(a.max(b))).min(100_000.0) as usize;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if fabs(d) < 1e-300 {
        d = 1e-300;
    }
    d = 1.0 / d;
    let mut h = d;
    let mut converged = false;
    for m in 1..=max_iter {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if fabs(d) < 1e-300 {
            d = 1e-300;
        }
        c = 1.0 + aa / c;
        if fabs(c) < 1e-300 {
            c = 1e-300;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if fabs(d) < 1e-300 {
            d = 1e-300;
        }
        c = 1.0 + aa2 / c;
        if fabs(c) < 1e-300 {
            c = 1e-300;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if fabs(del - 1.0) <= 1e-15 {
            converged = true;
            break;
        }
    }
    debug_assert!(converged);
    h
}

/// Evaluates regularized incomplete Beta function $I_x(a, b)$.
#[verified_engine::verified]
pub(super) fn reg_beta(a: f64, b: f64, x: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || !x.is_finite() || a <= 0.0 || b <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    if a >= 3000.0 && b >= 3000.0 {
        return reg_beta_large(a, b, x);
    }
    let log_bt = beta_log_prefactor(a, b, x);
    let bt = if log_bt > -745.0 { exp(log_bt) } else { 0.0 };
    let out = if x < (a + 1.0) / (a + b + 2.0) {
        (bt * betacf(a, b, x) / a).clamp(0.0, 1.0)
    } else {
        (1.0_f64 - bt * betacf(b, a, 1.0 - x) / b).clamp(0.0, 1.0)
    };
    debug_assert!((0.0..=1.0).contains(&out));
    out
}
