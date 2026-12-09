// [cite:engine_prob]
//! Normal ($\mathcal{N}(\mu, \sigma^2)$) and Log-Normal ($\operatorname{LogNormal}(\mu, \sigma^2)$)
//! continuous distributions.

use crate::error::ProbError;
use crate::traits::{ContinuousDistribution, LogDensity, Quantile, SeededSampler};
use core::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};
use libm::{exp, log, sqrt};
use math_commons::math_kernel::types::sample_standard_normal;
use math_commons::special_functions::{erfc, erfc_inv};
use rand_core::RngCore;

/// Univariate Normal (Gaussian) distribution $\mathcal{N}(\mu, \sigma^2)$.
///
/// $$f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)$$
///
/// Reference: `docs/math_specs/engine_prob.md`.
///
/// # Stability
/// Evaluates log-PDF directly without underflow and computes CDF/quantile via `erfc` and `erfc_inv`.
///
/// # Domain of Validity
/// Requires finite $\mu$ and strictly positive finite $\sigma > 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Normal {
    mean: f64,
    std_dev: f64,
}

impl Normal {
    /// Constructs a validated $\mathcal{N}(\mu, \sigma^2)$ distribution.
    pub fn new(mean: f64, std_dev: f64) -> Result<Self, ProbError> {
        if !mean.is_finite() {
            return Err(ProbError::InvalidParameter {
                name: "mean",
                value: mean,
            });
        }
        if !std_dev.is_finite() || std_dev <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "std_dev",
                value: std_dev,
            });
        }
        Ok(Self { mean, std_dev })
    }

    /// Standard Normal distribution $\mathcal{N}(0, 1)$.
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            mean: 0.0,
            std_dev: 1.0,
        }
    }

    /// Returns the mean parameter $\mu$.
    #[must_use]
    pub const fn location(&self) -> f64 {
        self.mean
    }

    /// Returns the standard deviation parameter $\sigma$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.std_dev
    }
}

impl LogDensity<f64> for Normal {
    fn log_density(&self, x: f64) -> f64 {
        if !x.is_finite() {
            return f64::NEG_INFINITY;
        }
        let z = (x - self.mean) / self.std_dev;
        -0.5 * z * z - log(self.std_dev) - 0.5 * log(2.0 * PI)
    }
}

impl Quantile<f64> for Normal {
    fn quantile(&self, p: f64) -> Result<f64, ProbError> {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(ProbError::InvalidProbability { value: p });
        }
        if p == 0.0 {
            return Ok(f64::NEG_INFINITY);
        }
        if p == 1.0 {
            return Ok(f64::INFINITY);
        }
        Ok(self.mean - SQRT_2 * self.std_dev * erfc_inv(2.0 * p))
    }
}

impl SeededSampler<f64> for Normal {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> f64 {
        self.mean + self.std_dev * sample_standard_normal::<f64, R>(rng)
    }
}

impl ContinuousDistribution for Normal {
    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == f64::NEG_INFINITY {
            return 0.0;
        }
        if x == f64::INFINITY {
            return 1.0;
        }
        let z = (x - self.mean) / self.std_dev;
        (0.5 * erfc(-z * FRAC_1_SQRT_2)).clamp(0.0, 1.0)
    }

    fn mean(&self) -> Option<f64> {
        Some(self.mean)
    }

    fn variance(&self) -> Option<f64> {
        Some(self.std_dev * self.std_dev)
    }
}

/// Log-Normal distribution $\operatorname{LogNormal}(\mu, \sigma^2)$ where $\ln X \sim \mathcal{N}(\mu, \sigma^2)$.
///
/// $$f(x) = \frac{1}{x\sigma\sqrt{2\pi}} \exp\!\left(-\frac{(\ln x - \mu)^2}{2\sigma^2}\right), \quad x > 0$$
///
/// Reference: `docs/math_specs/engine_prob.md`.
///
/// # Stability
/// Delegates quantile and CDF transformations to [`Normal`], preserving log-scale accuracy.
///
/// # Domain of Validity
/// Requires finite $\mu$ and strictly positive finite $\sigma > 0$; support is $x \in (0, \infty)$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LogNormal {
    inner: Normal,
}

impl LogNormal {
    /// Constructs a validated $\operatorname{LogNormal}(\mu, \sigma^2)$ distribution.
    pub fn new(mu: f64, sigma: f64) -> Result<Self, ProbError> {
        Ok(Self {
            inner: Normal::new(mu, sigma)?,
        })
    }

    /// Returns the log-scale location parameter $\mu$.
    #[must_use]
    pub const fn mu(&self) -> f64 {
        self.inner.location()
    }

    /// Returns the log-scale standard deviation $\sigma$.
    #[must_use]
    pub const fn sigma(&self) -> f64 {
        self.inner.scale()
    }
}

impl LogDensity<f64> for LogNormal {
    fn log_density(&self, x: f64) -> f64 {
        if !x.is_finite() || x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let lx = log(x);
        self.inner.log_density(lx) - lx
    }
}

impl Quantile<f64> for LogNormal {
    fn quantile(&self, p: f64) -> Result<f64, ProbError> {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(ProbError::InvalidProbability { value: p });
        }
        if p == 0.0 {
            return Ok(0.0);
        }
        if p == 1.0 {
            return Ok(f64::INFINITY);
        }
        Ok(exp(self.inner.quantile(p)?))
    }
}

impl SeededSampler<f64> for LogNormal {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> f64 {
        exp(self.inner.sample_with_rng(rng))
    }
}

impl ContinuousDistribution for LogNormal {
    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x == f64::INFINITY {
            return 1.0;
        }
        self.inner.cdf(log(x))
    }

    fn mean(&self) -> Option<f64> {
        let s2 = self.sigma() * self.sigma();
        Some(exp(self.mu() + 0.5 * s2))
    }

    fn variance(&self) -> Option<f64> {
        let s2 = self.sigma() * self.sigma();
        Some(libm::expm1(s2) * exp(2.0 * self.mu() + s2))
    }

    fn std_dev(&self) -> Option<f64> {
        self.variance().map(sqrt)
    }
}
