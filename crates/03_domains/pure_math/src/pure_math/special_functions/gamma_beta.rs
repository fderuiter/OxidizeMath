// [cite:press2007numerical]
use super::exp_subnormal_signed;
use statrs::function::gamma::{gamma, ln_gamma};
use std::f64::consts::PI;

#[inline]
#[verified_engine::verified]
fn is_gamma_pole(x: f64) -> bool {
    x <= 0.0 && x == x.floor()
}

/// Returns `(ln(|Gamma(x)|), sign(Gamma(x)))` for finite non-pole `x` using Euler reflection for `x < 0`.
#[verified_engine::verified]
fn signed_ln_gamma(x: f64) -> (f64, f64) {
    if x > 0.0 {
        if x < 1e-8 {
            return (ln_gamma(1.0 + x) - x.ln(), 1.0);
        }
        return (ln_gamma(x), 1.0);
    }
    let u = (-x).rem_euclid(2.0);
    let sin_pi_x = if u == 0.5 {
        -1.0
    } else if u == 1.5 {
        1.0
    } else {
        -(u * PI).sin()
    };
    let sign = if sin_pi_x < 0.0 { -1.0 } else { 1.0 };
    let ln_abs = PI.ln() - sin_pi_x.abs().ln() - ln_gamma(1.0 - x);
    (ln_abs, sign)
}

/// Gamma Function $\Gamma(x) = \int_0^\infty t^{x-1} e^{-t} dt$ with Euler reflection and pole guards.
#[verified_engine::verified]
pub fn gamma_function(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY || is_gamma_pole(x) {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if (1e-8..=140.0).contains(&x) {
        return gamma(x);
    }
    let (ln_abs, sign) = signed_ln_gamma(x);
    exp_subnormal_signed(sign, ln_abs)
}

/// Beta Function $B(m, n) = \frac{\Gamma(m)\Gamma(n)}{\Gamma(m + n)}$ via signed `ln_gamma` and Euler reflection.
#[verified_engine::verified]
pub fn beta_function(m: f64, n: f64) -> f64 {
    if !m.is_finite() || !n.is_finite() || is_gamma_pole(m) || is_gamma_pole(n) {
        return f64::NAN;
    }
    let sum = m + n;
    if !sum.is_finite() || is_gamma_pole(sum) {
        return 0.0;
    }
    let (ln_m, sign_m) = signed_ln_gamma(m);
    let (ln_n, sign_n) = signed_ln_gamma(n);
    let (ln_sum, sign_sum) = signed_ln_gamma(sum);
    exp_subnormal_signed(sign_m * sign_n * sign_sum, ln_m + ln_n - ln_sum)
}

/// Computes $n!$ via iterative `f64` products through $n = 170$ (`f64::INFINITY` for $n > 170$).
#[verified_engine::verified]
pub fn factorial(n: u64) -> f64 {
    if n > 170 {
        return f64::INFINITY;
    }
    let mut prod = 1.0_f64;
    for k in 2..=n {
        prod *= k as f64;
    }
    prod
}
