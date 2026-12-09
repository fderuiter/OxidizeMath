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
