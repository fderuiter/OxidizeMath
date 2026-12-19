// [cite:engine_prob]
//! Continuous `#![no_std]` univariate probability distributions.

pub mod beta_gamma;
pub mod evt;
pub mod normal;
pub mod student_chi;
pub mod uniform_weibull;

pub use beta_gamma::{Beta, Exponential, Gamma};
pub use evt::{Gev, Gpd};
pub use normal::{LogNormal, Normal};
pub use student_chi::{ChiSquared, StudentT};
pub use uniform_weibull::{Uniform, Weibull};

/// Shared bracketed bisection inverter for strictly increasing continuous CDFs on `[lo, hi]`.
pub(crate) fn bisect_cdf<F: Fn(f64) -> f64>(cdf: F, target: f64, mut lo: f64, mut hi: f64) -> f64 {
    for _ in 0..96 {
        let mid = 0.5 * (lo + hi);
        if cdf(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo) <= 1e-13 * hi.abs().max(lo.abs()).max(1.0) {
            break;
        }
    }
    0.5 * (lo + hi)
}

/// Evaluates $V(e) = (\Gamma(1 + 2e) - \Gamma(1 + e)^2) / e^2$ for $|e| < 10^{-4}$ via the
/// cumulant series of $\ln\Gamma(1 + 2e) - 2\ln\Gamma(1 + e)$ without catastrophic cancellation.
#[must_use]
pub(crate) fn gamma_variance_ratio(e: f64) -> f64 {
    const ZETA_2: f64 = core::f64::consts::PI * core::f64::consts::PI / 6.0;
    const ZETA_3: f64 = 1.202_056_903_159_594_2;
    const ZETA_4: f64 = 1.082_323_233_711_138_1;
    const ZETA_5: f64 = 1.036_927_755_143_37;
    const ZETA_6: f64 = 1.017_343_061_984_449;

    let s = ZETA_2
        + e * (-2.0 * ZETA_3
            + e * (3.5 * ZETA_4 + e * (-6.0 * ZETA_5 + e * (31.0 / 3.0) * ZETA_6)));
    let delta = e * e * s;
    let g1 = math_commons::special_functions::gamma_function(1.0 + e);
    g1 * g1 * s * (1.0 + 0.5 * delta + (delta * delta) / 6.0)
}
