// [cite:math_commons]
//! `#![no_std]` Gamma, Beta, Digamma, error function (`erf`/`erfc`/`erfc_inv`), and regularized
//! incomplete Gamma/Beta special functions powered by `libm`.

use core::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, PI};
use libm::{exp, fabs, floor, log, sin, sqrt};

/// Lanczos coefficients ($g = 7$, $n = 9$) for double-precision $\ln\Gamma(z)$ and $\Gamma(z)$.
const LANCZOS_COEFFS: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

#[verified_engine::verified]
fn ln_gamma_ge_half(x: f64) -> f64 {
    let z = x - 1.0;
    let mut sum = LANCZOS_COEFFS[0];
    for (i, &c) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + i as f64);
    }
    let t = z + 7.5;
    let out = 0.5 * log(2.0 * PI) + (z + 0.5) * log(t) - t + log(sum);
    debug_assert!(t > 0.0 && out.is_finite());
    out
}

/// Natural logarithm of the Gamma function $\ln\Gamma(x)$ for $x > 0$ via the Lanczos approximation.
///
/// # Example
///
/// ```rust
/// use math_commons::special_functions::ln_gamma;
///
/// assert!((ln_gamma(5.0) - 24.0_f64.ln()).abs() < 1e-12);
/// ```
#[must_use]
#[verified_engine::verified]
pub fn ln_gamma(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return f64::NAN;
    }
    if x < 0.5 {
        let s = sin(PI * x);
        if s == 0.0 {
            return f64::INFINITY;
        }
        return log(PI) - log(fabs(s)) - ln_gamma_ge_half(1.0 - x);
    }
    let out = ln_gamma_ge_half(x);
    debug_assert!(x >= 0.5 && out.is_finite());
    out
}

/// Gamma function $\Gamma(x) = \int_0^\infty t^{x-1} e^{-t}\,dt$.
#[must_use]
#[verified_engine::verified]
pub fn gamma_function(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    if x <= 0.0 {
        if x == floor(x) {
            return f64::NAN;
        }
        let s = sin(PI * x);
        return PI / (s * exp(ln_gamma_ge_half(1.0 - x)));
    }
    let out = exp(ln_gamma(x));
    debug_assert!(out >= 0.0);
    out
}

/// Natural logarithm of the Beta function $\ln B(a, b) = \ln\Gamma(a) + \ln\Gamma(b) - \ln\Gamma(a + b)$.
#[must_use]
#[verified_engine::verified]
pub fn ln_beta(a: f64, b: f64) -> f64 {
    let out = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);
    debug_assert!(a <= 0.0 || b <= 0.0 || !out.is_nan());
    out
}

/// Beta function $B(m, n) = \int_0^1 t^{m-1} (1-t)^{n-1}\,dt$.
#[must_use]
#[verified_engine::verified]
pub fn beta_function(m: f64, n: f64) -> f64 {
    let out = exp(ln_beta(m, n));
    debug_assert!(out.is_nan() || out >= 0.0);
    out
}

/// Computes factorial using the Gamma function: $n! = \Gamma(n + 1)$.
#[must_use]
#[verified_engine::verified]
pub fn factorial(n: u64) -> f64 {
    let out = gamma_function(n as f64 + 1.0);
    debug_assert!(out >= 1.0);
    out
}

/// Digamma function $\psi(x) = \frac{d}{dx}\ln\Gamma(x)$ for $x > 0$ using recurrence and
/// Bernoulli asymptotic expansion.
#[must_use]
#[verified_engine::verified]
pub fn digamma(mut x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return f64::NAN;
    }
    let mut result = 0.0;
    while x < 7.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    result += log(x)
        - 0.5 * inv
        - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 / 240.0)));
    debug_assert!(result.is_finite());
    result
}

#[verified_engine::verified]
fn erfc_nonneg(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    if x > 27.5 {
        return 0.0;
    }
    if x < 2.2 {
        let x2 = x * x;
        let mut term = x;
        let mut sum = term;
        for k in 1..=80_usize {
            term *= -x2 / (k as f64);
            let contrib = term / ((2 * k + 1) as f64);
            sum += contrib;
            if fabs(contrib) <= fabs(sum) * 1e-16 {
                break;
            }
        }
        return (1.0 - FRAC_2_SQRT_PI * sum).clamp(0.0, 2.0);
    }
    let x2 = x * x;
    let mut b = x2 + 0.5;
    let mut c = 1.0e30;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=200_usize {
        let an = -(i as f64) * ((i as f64) - 0.5);
        b += 2.0;
        d = an * d + b;
        if fabs(d) < 1e-300 {
            d = 1e-300;
        }
        c = b + an / c;
        if fabs(c) < 1e-300 {
            c = 1e-300;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if fabs(del - 1.0) < 1e-15 {
            break;
        }
    }
    let out = (exp(-x2) * x / sqrt(PI) * h).clamp(0.0, 2.0);
    debug_assert!((0.0..=2.0).contains(&out));
    out
}

/// Error function $\operatorname{erf}(x) = \frac{2}{\sqrt{\pi}} \int_0^x e^{-t^2}\,dt = 1 - \operatorname{erfc}(x)$.
#[must_use]
#[verified_engine::verified]
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let out = (1.0 - erfc(x)).clamp(-1.0, 1.0);
    debug_assert!((-1.0..=1.0).contains(&out));
    out
}

/// Complementary error function $\operatorname{erfc}(x) = \frac{2}{\sqrt{\pi}} \int_x^\infty e^{-t^2}\,dt$.
#[must_use]
#[verified_engine::verified]
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let out = if x < 0.0 {
        2.0 - erfc_nonneg(-x)
    } else {
        erfc_nonneg(x)
    };
    debug_assert!((0.0..=2.0).contains(&out));
    out
}

#[verified_engine::verified]
fn erfc_inv_unit(y: f64) -> f64 {
    let mut x = if y < 0.05 {
        let t = sqrt(-2.0 * log(0.5 * y));
        let num = 2.515_517 + t * (0.802_853 + t * 0.010_328);
        let den = 1.0 + t * (1.432_788 + t * (0.189_269 + t * 0.001_308));
        (t - num / den) * FRAC_1_SQRT_2
    } else {
        let p = 1.0 - y;
        let q = p * (sqrt(PI) * 0.5);
        q * (1.0 + q * q / 3.0)
    };
    for _ in 0..8 {
        let err = erfc_nonneg(x) - y;
        if fabs(err) <= 1e-15 * y.max(1e-300) {
            break;
        }
        let deriv = -FRAC_2_SQRT_PI * exp(-x * x);
        if deriv == 0.0 {
            break;
        }
        let u = err / deriv;
        let step = u / (1.0 + x * u);
        x -= step;
        if fabs(step) <= 1e-15 * fabs(x).max(1.0) {
            break;
        }
    }
    x
}

/// Inverse complementary error function $\operatorname{erfc}^{-1}(y)$ for $y \in [0, 2]$.
#[must_use]
#[verified_engine::verified]
pub fn erfc_inv(y: f64) -> f64 {
    if !y.is_finite() || !(0.0..=2.0).contains(&y) {
        return f64::NAN;
    }
    if y == 0.0 {
        return f64::INFINITY;
    }
    if y == 2.0 {
        return f64::NEG_INFINITY;
    }
    if y == 1.0 {
        return 0.0;
    }
    let out = if y > 1.0 {
        -erfc_inv_unit(2.0 - y)
    } else {
        erfc_inv_unit(y)
    };
    debug_assert!(out.is_finite());
    out
}

/// Regularized lower incomplete gamma function $P(a, x) = \frac{1}{\Gamma(a)} \int_0^x t^{a-1} e^{-t}\,dt$.
#[must_use]
#[verified_engine::verified]
pub fn reg_lower_incomplete_gamma(a: f64, x: f64) -> f64 {
    if !a.is_finite() || !x.is_finite() || a <= 0.0 || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    let gln = ln_gamma(a);
    if x < a + 1.0 {
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..300 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if fabs(del) < fabs(sum) * 1e-15 {
                break;
            }
        }
        (sum * exp(-x + a * log(x) - gln)).clamp(0.0, 1.0)
    } else {
        let mut b = x + 1.0 - a;
        let mut c = 1.0e30;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=300_usize {
            let an = -(i as f64) * ((i as f64) - a);
            b += 2.0;
            d = an * d + b;
            if fabs(d) < 1e-300 {
                d = 1e-300;
            }
            c = b + an / c;
            if fabs(c) < 1e-300 {
                c = 1e-300;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if fabs(del - 1.0) < 1e-15 {
                break;
            }
        }
        let q = (exp(-x + a * log(x) - gln) * h).clamp(0.0, 1.0);
        (1.0 - q).clamp(0.0, 1.0)
    }
}

/// Regularized upper incomplete gamma function $Q(a, x) = 1 - P(a, x)$.
#[must_use]
#[verified_engine::verified]
pub fn reg_upper_incomplete_gamma(a: f64, x: f64) -> f64 {
    let p = reg_lower_incomplete_gamma(a, x);
    if p.is_nan() {
        f64::NAN
    } else {
        (1.0 - p).clamp(0.0, 1.0)
    }
}

#[verified_engine::verified]
fn betacf(a: f64, b: f64, x: f64) -> f64 {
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
    for m in 1..=300_usize {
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
        if fabs(del - 1.0) < 1e-15 {
            break;
        }
    }
    h
}

/// Regularized incomplete Beta function $I_x(a, b) = \frac{1}{B(a, b)} \int_0^x t^{a-1}(1-t)^{b-1}\,dt$.
#[must_use]
#[verified_engine::verified]
pub fn reg_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || !x.is_finite() || a <= 0.0 || b <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = exp(ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * log(x) + b * log(1.0 - x));
    let out = if x < (a + 1.0) / (a + b + 2.0) {
        (bt * betacf(a, b, x) / a).clamp(0.0, 1.0)
    } else {
        (1.0_f64 - bt * betacf(b, a, 1.0 - x) / b).clamp(0.0, 1.0)
    };
    debug_assert!((0.0..=1.0).contains(&out));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_special_functions_accuracy() {
        assert!((ln_gamma(5.0) - log(24.0)).abs() < 1e-12);
        assert!((gamma_function(0.5) - sqrt(PI)).abs() < 1e-12);
        assert!((beta_function(2.0, 3.0) - 1.0 / 12.0).abs() < 1e-12);
        assert!((factorial(6) - 720.0).abs() < 1e-9);
        assert!((digamma(1.0) + core::f64::consts::EULER_GAMMA).abs() < 1e-10);
        assert!((erf(1.0) - 0.842_700_792_949_714_9).abs() < 1e-12);
        assert!((erfc(erfc_inv(0.3)) - 0.3).abs() < 1e-12);
        assert!((reg_lower_incomplete_gamma(1.0, 1.0) - (1.0 - exp(-1.0))).abs() < 1e-12);
        assert!((reg_upper_incomplete_gamma(1.0, 1.0) - exp(-1.0)).abs() < 1e-12);
        assert!((reg_incomplete_beta(2.0, 3.0, 0.4) - 0.5248).abs() < 1e-12);
    }
}
