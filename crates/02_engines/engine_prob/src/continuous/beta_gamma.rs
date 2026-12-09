// [cite:engine_prob]
//! Beta, Gamma, Exponential, Uniform, and Weibull `#![no_std]` continuous distributions.

use crate::continuous::bisect_cdf;
use crate::error::ProbError;
use crate::traits::{ContinuousDistribution, LogDensity, Quantile, SeededSampler};
use libm::{exp, expm1, log, log1p, pow, sqrt};
use math_commons::math_kernel::types::{sample_open_unit, sample_standard_normal};
use math_commons::special_functions::{
    ln_beta, ln_gamma, reg_incomplete_beta, reg_lower_incomplete_gamma,
};
use rand_core::RngCore;

/// Marsaglia-Tsang `#![no_std]` Gamma(shape, rate=1) sampler without recursion or heap allocation.
pub(crate) fn sample_gamma_unit<R: RngCore + ?Sized>(shape: f64, rng: &mut R) -> f64 {
    let (eff_shape, boost) = if shape < 1.0 {
        let u = sample_open_unit::<f64, R>(rng);
        (shape + 1.0, pow(u, 1.0 / shape))
    } else {
        (shape, 1.0)
    };
    let d = eff_shape - 1.0 / 3.0;
    let c = 1.0 / sqrt(9.0 * d);
    for _ in 0..1024 {
        let z = sample_standard_normal::<f64, R>(rng);
        let v_base = 1.0 + c * z;
        if v_base <= 0.0 {
            continue;
        }
        let v = v_base * v_base * v_base;
        let u = sample_open_unit::<f64, R>(rng);
        let z2 = z * z;
        if u < 1.0 - 0.0331 * z2 * z2 || log(u) < 0.5 * z2 + d * (1.0 - v + log(v)) {
            return d * v * boost;
        }
    }
    d * boost
}

/// Beta distribution $\operatorname{Beta}(\alpha, \beta)$ on $[0, 1]$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Beta {
    alpha: f64,
    beta: f64,
    ln_b: f64,
}

impl Beta {
    /// Constructs a validated $\operatorname{Beta}(\alpha, \beta)$ distribution.
    pub fn new(alpha: f64, beta: f64) -> Result<Self, ProbError> {
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "alpha",
                value: alpha,
            });
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "beta",
                value: beta,
            });
        }
        Ok(Self {
            alpha,
            beta,
            ln_b: ln_beta(alpha, beta),
        })
    }

    /// Returns shape parameter $\alpha$.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Returns shape parameter $\beta$.
    #[must_use]
    pub const fn beta(&self) -> f64 {
        self.beta
    }
}

impl LogDensity<f64> for Beta {
    fn log_density(&self, x: f64) -> f64 {
        if !x.is_finite() || x < 0.0 || x > 1.0 {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 {
            return if self.alpha > 1.0 {
                f64::NEG_INFINITY
            } else if (self.alpha - 1.0).abs() <= f64::EPSILON {
                log(self.beta)
            } else {
                f64::INFINITY
            };
        }
        if x == 1.0 {
            return if self.beta > 1.0 {
                f64::NEG_INFINITY
            } else if (self.beta - 1.0).abs() <= f64::EPSILON {
                log(self.alpha)
            } else {
                f64::INFINITY
            };
        }
        (self.alpha - 1.0) * log(x) + (self.beta - 1.0) * log1p(-x) - self.ln_b
    }
}

impl Quantile<f64> for Beta {
    fn quantile(&self, p: f64) -> Result<f64, ProbError> {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(ProbError::InvalidProbability { value: p });
        }
        if p == 0.0 {
            return Ok(0.0);
        }
        if p == 1.0 {
            return Ok(1.0);
        }
        Ok(bisect_cdf(|x| self.cdf(x), p, 0.0, 1.0))
    }
}

impl SeededSampler<f64> for Beta {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> f64 {
        let x = sample_gamma_unit(self.alpha, rng);
        let y = sample_gamma_unit(self.beta, rng);
        if x + y <= 0.0 { 0.5 } else { x / (x + y) }
    }
}

impl ContinuousDistribution for Beta {
    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            0.0
        } else if x >= 1.0 {
            1.0
        } else {
            reg_incomplete_beta(self.alpha, self.beta, x)
        }
    }

    fn mean(&self) -> Option<f64> {
        Some(self.alpha / (self.alpha + self.beta))
    }

    fn variance(&self) -> Option<f64> {
        let s = self.alpha + self.beta;
        Some((self.alpha * self.beta) / (s * s * (s + 1.0)))
    }
}

/// Gamma distribution $\operatorname{Gamma}(\alpha, \beta)$ parameterized by shape $\alpha > 0$
/// and rate $\beta > 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Gamma {
    shape: f64,
    rate: f64,
    log_norm: f64,
}

impl Gamma {
    /// Constructs a validated $\operatorname{Gamma}(\text{shape}, \text{rate})$ distribution.
    pub fn new(shape: f64, rate: f64) -> Result<Self, ProbError> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "shape",
                value: shape,
            });
        }
        if !rate.is_finite() || rate <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "rate",
                value: rate,
            });
        }
        let log_norm = shape * log(rate) - ln_gamma(shape);
        Ok(Self {
            shape,
            rate,
            log_norm,
        })
    }

    /// Returns shape parameter $\alpha$.
    #[must_use]
    pub const fn shape(&self) -> f64 {
        self.shape
    }

    /// Returns rate parameter $\beta$.
    #[must_use]
    pub const fn rate(&self) -> f64 {
        self.rate
    }
}

impl LogDensity<f64> for Gamma {
    fn log_density(&self, x: f64) -> f64 {
        if !x.is_finite() || x < 0.0 {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 {
            return if self.shape > 1.0 {
                f64::NEG_INFINITY
            } else if (self.shape - 1.0).abs() <= f64::EPSILON {
                log(self.rate)
            } else {
                f64::INFINITY
            };
        }
        self.log_norm + (self.shape - 1.0) * log(x) - self.rate * x
    }
}

impl Quantile<f64> for Gamma {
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
        let mean = self.shape / self.rate;
        let sd = sqrt(self.shape) / self.rate;
        let mut hi = (mean + 6.0 * sd).max(1.0 / self.rate);
        while self.cdf(hi) < p && hi < 1e12 {
            hi *= 2.0;
        }
        Ok(bisect_cdf(|x| self.cdf(x), p, 0.0, hi))
    }
}

impl SeededSampler<f64> for Gamma {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> f64 {
        sample_gamma_unit(self.shape, rng) / self.rate
    }
}

impl ContinuousDistribution for Gamma {
    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            0.0
        } else if x == f64::INFINITY {
            1.0
        } else {
            reg_lower_incomplete_gamma(self.shape, self.rate * x)
        }
    }

    fn mean(&self) -> Option<f64> {
        Some(self.shape / self.rate)
    }

    fn variance(&self) -> Option<f64> {
        Some(self.shape / (self.rate * self.rate))
    }
}

/// Exponential distribution $\operatorname{Exp}(\lambda)$ with rate $\lambda > 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Exponential {
    rate: f64,
}

impl Exponential {
    /// Constructs a validated $\operatorname{Exp}(\lambda)$ distribution.
    pub fn new(rate: f64) -> Result<Self, ProbError> {
        if !rate.is_finite() || rate <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "rate",
                value: rate,
            });
        }
        Ok(Self { rate })
    }

    /// Returns the rate parameter $\lambda$.
    #[must_use]
    pub const fn rate(&self) -> f64 {
        self.rate
    }
}

impl LogDensity<f64> for Exponential {
    fn log_density(&self, x: f64) -> f64 {
        if !x.is_finite() || x < 0.0 {
            f64::NEG_INFINITY
        } else {
            log(self.rate) - self.rate * x
        }
    }
}

impl Quantile<f64> for Exponential {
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
        Ok(-log1p(-p) / self.rate)
    }
}

impl SeededSampler<f64> for Exponential {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> f64 {
        -log(sample_open_unit::<f64, R>(rng)) / self.rate
    }
}

impl ContinuousDistribution for Exponential {
    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            0.0
        } else if x == f64::INFINITY {
            1.0
        } else {
            (-expm1(-self.rate * x)).clamp(0.0, 1.0)
        }
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            f64::NAN
        } else if x <= 0.0 {
            1.0
        } else {
            exp(-self.rate * x)
        }
    }

    fn mean(&self) -> Option<f64> {
        Some(1.0 / self.rate)
    }

    fn variance(&self) -> Option<f64> {
        Some(1.0 / (self.rate * self.rate))
    }
}
