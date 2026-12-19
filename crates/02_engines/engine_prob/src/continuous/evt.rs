// [cite:engine_prob]
//! Extreme Value Theory continuous distributions: Generalized Pareto (`Gpd`) and
//! Generalized Extreme Value (`Gev`).

use crate::continuous::gamma_variance_ratio;
use crate::error::ProbError;
use crate::traits::{ContinuousDistribution, LogDensity, Quantile, SeededSampler};
use core::f64::consts::EULER_GAMMA;
use libm::{exp, expm1, log, log1p, pow};
use math_commons::math_kernel::types::sample_open_unit;
use math_commons::special_functions::gamma_function;
use rand_core::RngCore;

/// Generalized Pareto Distribution (`GPD`) with scale $\sigma > 0$ and shape $\xi$.
///
/// $$G_{\xi,\sigma}(y) = 1 - \left(1 + \frac{\xi y}{\sigma}\right)_+^{-1/\xi}, \quad y \ge 0$$
///
/// Reference: Pickands (1975); `docs/math_specs/engine_prob.md`.
///
/// # Stability
/// Transitions smoothly to the exponential limit $1 - \exp(-y/\sigma)$ for $|\xi| < 10^{-8}$.
///
/// # Domain of Validity
/// Requires finite $\sigma > 0$ and finite $\xi$. Mean exists for $\xi < 1$; variance for $\xi < 0.5$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Gpd {
    sigma: f64,
    xi: f64,
}

impl Gpd {
    /// Constructs a validated [`Gpd`] distribution.
    pub fn new(sigma: f64, xi: f64) -> Result<Self, ProbError> {
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "sigma",
                value: sigma,
            });
        }
        if !xi.is_finite() {
            return Err(ProbError::InvalidParameter {
                name: "xi",
                value: xi,
            });
        }
        Ok(Self { sigma, xi })
    }

    /// Returns scale parameter $\sigma$.
    #[must_use]
    pub const fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Returns shape parameter $\xi$.
    #[must_use]
    pub const fn xi(&self) -> f64 {
        self.xi
    }

    /// Evaluates the unconditional Peaks-Over-Threshold high-quantile $\mathrm{VaR}_p$ given
    /// threshold $u$, exceedance rate $\zeta_u \in (0, 1]$, and confidence $p \in (0, 1)$.
    pub fn pot_var(
        &self,
        threshold: f64,
        exceedance_rate: f64,
        confidence: f64,
    ) -> Result<f64, ProbError> {
        if !threshold.is_finite() {
            return Err(ProbError::InvalidParameter {
                name: "threshold",
                value: threshold,
            });
        }
        if !exceedance_rate.is_finite() || exceedance_rate <= 0.0 || exceedance_rate > 1.0 {
            return Err(ProbError::InvalidParameter {
                name: "exceedance_rate",
                value: exceedance_rate,
            });
        }
        if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
            return Err(ProbError::InvalidProbability { value: confidence });
        }
        let tail_ratio = (1.0 - confidence) / exceedance_rate;
        if self.xi.abs() < 1e-8 {
            Ok(threshold - self.sigma * log(tail_ratio))
        } else {
            Ok(threshold + (self.sigma / self.xi) * (pow(tail_ratio, -self.xi) - 1.0))
        }
    }
}

impl LogDensity<f64> for Gpd {
    fn log_density(&self, y: f64) -> f64 {
        if !y.is_finite() || y < 0.0 {
            return f64::NEG_INFINITY;
        }
        if self.xi.abs() < 1e-8 {
            return -log(self.sigma) - y / self.sigma;
        }
        let t = self.xi * y / self.sigma;
        if 1.0 + t <= 0.0 {
            return f64::NEG_INFINITY;
        }
        -log(self.sigma) - (1.0 + 1.0 / self.xi) * log1p(t)
    }
}

impl Quantile<f64> for Gpd {
    fn quantile(&self, p: f64) -> Result<f64, ProbError> {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(ProbError::InvalidProbability { value: p });
        }
        if p == 0.0 {
            return Ok(0.0);
        }
        if p == 1.0 {
            return Ok(if self.xi < 0.0 {
                -self.sigma / self.xi
            } else {
                f64::INFINITY
            });
        }
        if self.xi.abs() < 1e-8 {
            Ok(-self.sigma * log1p(-p))
        } else {
            Ok((self.sigma / self.xi) * (pow(1.0 - p, -self.xi) - 1.0))
        }
    }
}

impl SeededSampler<f64> for Gpd {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> f64 {
        let u = sample_open_unit::<f64, R>(rng);
        if self.xi.abs() < 1e-8 {
            -self.sigma * log(u)
        } else {
            (self.sigma / self.xi) * (pow(u, -self.xi) - 1.0)
        }
    }
}

impl ContinuousDistribution for Gpd {
    fn cdf(&self, y: f64) -> f64 {
        if y.is_nan() {
            return f64::NAN;
        }
        if y <= 0.0 {
            return 0.0;
        }
        if self.xi.abs() < 1e-8 {
            return (-expm1(-y / self.sigma)).clamp(0.0, 1.0);
        }
        let base = 1.0 + self.xi * y / self.sigma;
        if base <= 0.0 {
            return 1.0;
        }
        (1.0 - pow(base, -1.0 / self.xi)).clamp(0.0, 1.0)
    }

    fn mean(&self) -> Option<f64> {
        (self.xi < 1.0).then(|| self.sigma / (1.0 - self.xi))
    }

    fn variance(&self) -> Option<f64> {
        (self.xi < 0.5).then(|| {
            let d = 1.0 - self.xi;
            (self.sigma * self.sigma) / (d * d * (1.0 - 2.0 * self.xi))
        })
    }
}

/// Generalized Extreme Value (`GEV`) distribution with location $\mu$, scale $\sigma > 0$,
/// and shape $\xi$.
///
/// $$H_{\mu,\sigma,\xi}(x) = \exp\!\left(-\left[1 + \xi\frac{x - \mu}{\sigma}\right]_+^{-1/\xi}\right)$$
///
/// Reference: Fisher & Tippett (1928); Hosking, Wallis & Wood (1985); `docs/math_specs/engine_prob.md`.
///
/// # Stability
/// Switches smoothly to the Gumbel limit for $|\xi| < 10^{-8}$.
///
/// # Domain of Validity
/// Requires finite $\mu$, $\sigma > 0$, and finite $\xi$. Mean exists for $\xi < 1$; variance for $\xi < 0.5$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Gev {
    mu: f64,
    sigma: f64,
    xi: f64,
}

impl Gev {
    /// Constructs a validated [`Gev`] distribution.
    pub fn new(mu: f64, sigma: f64, xi: f64) -> Result<Self, ProbError> {
        if !mu.is_finite() {
            return Err(ProbError::InvalidParameter {
                name: "mu",
                value: mu,
            });
        }
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "sigma",
                value: sigma,
            });
        }
        if !xi.is_finite() {
            return Err(ProbError::InvalidParameter {
                name: "xi",
                value: xi,
            });
        }
        Ok(Self { mu, sigma, xi })
    }

    /// Returns location parameter $\mu$.
    #[must_use]
    pub const fn mu(&self) -> f64 {
        self.mu
    }

    /// Returns scale parameter $\sigma$.
    #[must_use]
    pub const fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Returns shape parameter $\xi$.
    #[must_use]
    pub const fn xi(&self) -> f64 {
        self.xi
    }
}

impl LogDensity<f64> for Gev {
    fn log_density(&self, x: f64) -> f64 {
        if !x.is_finite() {
            return f64::NEG_INFINITY;
        }
        let z = (x - self.mu) / self.sigma;
        if self.xi.abs() < 1e-8 {
            return -log(self.sigma) - z - exp(-z);
        }
        let base = 1.0 + self.xi * z;
        if base <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let inv_xi = 1.0 / self.xi;
        -log(self.sigma) - (1.0 + inv_xi) * log(base) - pow(base, -inv_xi)
    }
}

impl Quantile<f64> for Gev {
    fn quantile(&self, p: f64) -> Result<f64, ProbError> {
        if !p.is_finite() || p <= 0.0 || p >= 1.0 {
            return Err(ProbError::InvalidProbability { value: p });
        }
        let yp = -log(p);
        if self.xi.abs() < 1e-8 {
            Ok(self.mu - self.sigma * log(yp))
        } else {
            Ok(self.mu - (self.sigma / self.xi) * (1.0 - pow(yp, -self.xi)))
        }
    }
}

impl SeededSampler<f64> for Gev {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> f64 {
        let u = sample_open_unit::<f64, R>(rng);
        let yp = -log(u);
        if self.xi.abs() < 1e-8 {
            self.mu - self.sigma * log(yp)
        } else {
            self.mu - (self.sigma / self.xi) * (1.0 - pow(yp, -self.xi))
        }
    }
}

impl ContinuousDistribution for Gev {
    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let z = (x - self.mu) / self.sigma;
        if self.xi.abs() < 1e-8 {
            return exp(-exp(-z)).clamp(0.0, 1.0);
        }
        let base = 1.0 + self.xi * z;
        if base <= 0.0 {
            return if self.xi > 0.0 { 0.0 } else { 1.0 };
        }
        exp(-pow(base, -1.0 / self.xi)).clamp(0.0, 1.0)
    }

    fn mean(&self) -> Option<f64> {
        if self.xi >= 1.0 {
            return None;
        }
        if self.xi.abs() < 1e-8 {
            Some(self.mu + self.sigma * EULER_GAMMA)
        } else {
            let g1 = gamma_function(1.0 - self.xi);
            Some(self.mu + self.sigma * (g1 - 1.0) / self.xi)
        }
    }

    fn variance(&self) -> Option<f64> {
        if self.xi >= 0.5 {
            return None;
        }
        if self.xi.abs() < 1e-4 {
            Some(self.sigma * self.sigma * gamma_variance_ratio(-self.xi))
        } else {
            let g1 = gamma_function(1.0 - self.xi);
            let g2 = gamma_function(1.0 - 2.0 * self.xi);
            Some(self.sigma * self.sigma * (g2 - g1 * g1) / (self.xi * self.xi))
        }
    }
}
