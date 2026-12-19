// [cite:math_commons]
//! Private `#![no_std]` regularized incomplete Gamma solvers: direct series $P(a, x)$,
//! direct modified Lentz continued fraction $Q(a, x)$, and Temme uniform asymptotic expansion.

use super::{erfc, ln_gamma};
use core::f64::consts::PI;
use libm::{copysign, exp, fabs, log, log1p, sqrt};

/// Temme uniform asymptotic polynomial coefficients $c_0(\eta) \dots c_4(\eta)$ in powers of $\eta$.
const TEMME_COEFFS: [[f64; 12]; 5] = [
    [
        -3.333_333_333_333_333e-1,
        8.333_333_333_333_333e-2,
        -1.481_481_481_481_481_4e-2,
        1.157_407_407_407_407e-3,
        3.527_336_860_670_194e-4,
        -1.787_551_440_329_217_4e-4,
        3.919_263_178_522_434e-5,
        -2.185_448_510_679_984e-6,
        -1.854_062_210_715_161e-6,
        8.296_711_340_953_083e-7,
        -1.766_595_273_682_606e-7,
        6.707_853_543_401_448e-9,
    ],
    [
        -1.851_851_851_851_851e-3,
        -3.472_222_222_222_223e-3,
        2.645_502_645_502_645_4e-3,
        -9.902_263_374_485_592e-4,
        2.057_613_168_724_277_6e-4,
        -4.018_775_720_164_086e-7,
        -1.809_855_033_448_998_3e-5,
        7.649_160_916_081_106e-6,
        -1.612_090_089_456_342_5e-6,
        4.647_127_802_806_895e-9,
        1.378_633_446_915_721_2e-7,
        -5.752_545_603_517_701e-8,
    ],
    [
        4.133_597_883_597_883e-3,
        -2.681_327_160_493_826e-3,
        7.716_049_382_716_04e-4,
        2.009_387_860_082_564e-6,
        -1.073_665_322_636_516_4e-4,
        5.292_344_882_912_01e-5,
        -1.276_063_518_861_871_1e-5,
        3.423_578_734_095_655e-8,
        1.372_195_730_906_293_6e-6,
        -6.298_992_138_380_051e-7,
        1.428_061_420_606_422e-7,
        -2.047_709_842_198_573e-10,
    ],
    [
        6.494_341_563_785_99e-4,
        2.294_720_936_213_999_5e-4,
        -4.691_894_943_952_558_6e-4,
        2.677_206_320_628_387e-4,
        -7.561_801_671_883_967e-5,
        -2.396_505_113_867_632_4e-7,
        1.108_265_411_534_730_4e-5,
        -5.674_952_826_991_593e-6,
        1.423_090_073_243_586_4e-6,
        -2.786_108_029_096_388e-11,
        -1.695_840_409_193_027_8e-7,
        8.099_464_905_388_075e-8,
    ],
    [
        -8.618_882_909_167_12e-4,
        7.840_392_217_200_662e-4,
        -2.990_724_803_031_898e-4,
        -1.463_845_257_884_509_5e-6,
        6.641_498_215_465_123e-5,
        -3.968_365_047_179_432e-5,
        1.137_572_697_067_840_3e-5,
        2.507_497_226_288_297e-10,
        -1.695_414_953_655_830_8e-6,
        8.907_507_532_205_301e-7,
        -2.292_934_834_000_799_4e-7,
        2.956_794_137_528_555e-11,
    ],
];

/// Evaluates $\mu - \ln(1 + \mu)$ without catastrophic cancellation near $\mu = 0$.
#[verified_engine::verified]
fn mu_minus_log1p(mu: f64) -> f64 {
    if fabs(mu) < 1e-3 {
        mu * mu * (0.5 - mu * (1.0 / 3.0 - mu * (0.25 - mu * (0.2 - mu * (1.0 / 6.0 - mu / 7.0)))))
    } else {
        mu - log1p(mu)
    }
}

/// Temme uniform asymptotic expansion for $a \ge 100$ near $x = a$, returning $(P(a, x), Q(a, x))$.
#[verified_engine::verified]
fn temme_pq(a: f64, x: f64) -> (f64, f64) {
    let mu = (x - a) / a;
    let w = mu_minus_log1p(mu);
    let eta = copysign(sqrt(2.0 * w.max(0.0)), mu);
    let mut sum = 0.0;
    let inv_a = 1.0 / a;
    let mut a_pow = 1.0;
    for row in &TEMME_COEFFS {
        let mut poly = 0.0;
        for &coeff in row.iter().rev() {
            poly = poly * eta + coeff;
        }
        sum += poly * a_pow;
        a_pow *= inv_a;
    }
    let r_a = exp(-0.5 * a * eta * eta) / sqrt(2.0 * PI * a) * sum;
    if eta <= 0.0 {
        let p = (0.5 * erfc(-eta * sqrt(0.5 * a)) - r_a).clamp(0.0, 1.0);
        (p, (1.0 - p).clamp(0.0, 1.0))
    } else {
        let q = (0.5 * erfc(eta * sqrt(0.5 * a)) + r_a).clamp(0.0, 1.0);
        ((1.0 - q).clamp(0.0, 1.0), q)
    }
}

/// Adaptive iteration budget for incomplete gamma series and continued-fraction loops.
#[verified_engine::verified]
fn gamma_iter_budget(a: f64) -> usize {
    (400.0 + 10.0 * sqrt(a)).min(100_000.0) as usize
}

/// Power-series evaluation of $P(a, x)$ for $x < a + 1$.
#[verified_engine::verified]
fn gamma_series(a: f64, x: f64, gln: f64) -> f64 {
    let max_iter = gamma_iter_budget(a);
    let mut ap = a;
    let mut sum = 1.0 / a;
    let mut del = sum;
    let mut converged = false;
    for _ in 0..max_iter {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if fabs(del) <= fabs(sum) * 1e-15 {
            converged = true;
            break;
        }
    }
    debug_assert!(converged);
    (sum * exp(-x + a * log(x) - gln)).clamp(0.0, 1.0)
}

/// Modified Lentz continued-fraction evaluation of $Q(a, x)$ for $x \ge a + 1$.
#[verified_engine::verified]
fn gamma_cf(a: f64, x: f64, gln: f64) -> f64 {
    let max_iter = gamma_iter_budget(a);
    let mut b = x + 1.0 - a;
    let mut c = 1.0e30;
    let mut d = 1.0 / b;
    let mut h = d;
    let mut converged = false;
    for i in 1..=max_iter {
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
        if fabs(del - 1.0) <= 1e-15 {
            converged = true;
            break;
        }
    }
    debug_assert!(converged);
    (exp(-x + a * log(x) - gln) * h).clamp(0.0, 1.0)
}

/// Evaluates regularized lower incomplete gamma $P(a, x)$ directly in the lower region.
#[verified_engine::verified]
pub(super) fn reg_lower(a: f64, x: f64) -> f64 {
    if !a.is_finite() || !x.is_finite() || a <= 0.0 || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    if a >= 100.0 && fabs(x - a) <= 0.25 * a {
        return temme_pq(a, x).0;
    }
    let gln = ln_gamma(a);
    if x < a + 1.0 {
        gamma_series(a, x, gln)
    } else {
        (1.0 - gamma_cf(a, x, gln)).clamp(0.0, 1.0)
    }
}

/// Evaluates regularized upper incomplete gamma $Q(a, x)$ directly in the upper tail.
#[verified_engine::verified]
pub(super) fn reg_upper(a: f64, x: f64) -> f64 {
    if !a.is_finite() || !x.is_finite() || a <= 0.0 || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    if a >= 100.0 && fabs(x - a) <= 0.25 * a {
        return temme_pq(a, x).1;
    }
    let gln = ln_gamma(a);
    if x >= a + 1.0 {
        gamma_cf(a, x, gln)
    } else {
        (1.0 - gamma_series(a, x, gln)).clamp(0.0, 1.0)
    }
}
