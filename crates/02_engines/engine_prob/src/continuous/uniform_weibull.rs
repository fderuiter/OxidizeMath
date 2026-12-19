// [cite:engine_prob]
//! Continuous Uniform and Weibull `#![no_std]` probability distributions.

use crate::continuous::gamma_variance_ratio;
use crate::error::ProbError;
use crate::traits::{ContinuousDistribution, LogDensity, Quantile, SeededSampler};
use libm::{expm1, log, log1p, pow};
use math_commons::math_kernel::types::sample_open_unit;
use math_commons::special_functions::gamma_function;
use rand_core::RngCore;

/// Continuous Uniform distribution $\mathcal{U}(a, b)$ on $[a, b]$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Uniform {
    min: f64,
    max: f64,
}

impl Uniform {
    /// Constructs a validated $\mathcal{U}(\text{min}, \text{max})$ distribution with $\text{min} < \text{max}$.
    pub fn new(min: f64, max: f64) -> Result<Self, ProbError> {
        if !min.is_finite() {
            return Err(ProbError::InvalidParameter {
                name: "min",
                value: min,
            });
        }
        if !max.is_finite() || max <= min {
            return Err(ProbError::InvalidParameter {
                name: "max",
                value: max,
            });
        }
        Ok(Self { min, max })
    }

    /// Returns lower bound $a$.
    #[must_use]
    pub const fn min(&self) -> f64 {
        self.min
    }

    /// Returns upper bound $b$.
    #[must_use]
    pub const fn max(&self) -> f64 {
        self.max
    }
}

impl LogDensity<f64> for Uniform {
    fn log_density(&self, x: f64) -> f64 {
        if !x.is_finite() || x < self.min || x > self.max {
            f64::NEG_INFINITY
        } else {
            -log(self.max - self.min)
        }
    }
}

impl Quantile<f64> for Uniform {
    fn quantile(&self, p: f64) -> Result<f64, ProbError> {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(ProbError::InvalidProbability { value: p });
        }
        Ok(self.min + p * (self.max - self.min))
    }
}

impl SeededSampler<f64> for Uniform {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> f64 {
        self.min + sample_open_unit::<f64, R>(rng) * (self.max - self.min)
    }
}

impl ContinuousDistribution for Uniform {
    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            f64::NAN
        } else if x <= self.min {
            0.0
        } else if x >= self.max {
            1.0
        } else {
            (x - self.min) / (self.max - self.min)
        }
    }

    fn mean(&self) -> Option<f64> {
        Some(0.5 * (self.min + self.max))
    }

    fn variance(&self) -> Option<f64> {
        let w = self.max - self.min;
        Some(w * w / 12.0)
    }
}

/// Weibull distribution $\operatorname{Weibull}(k, \lambda)$ with shape $k > 0$ and scale $\lambda > 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Weibull {
    shape: f64,
    scale: f64,
}

impl Weibull {
    /// Constructs a validated $\operatorname{Weibull}(\text{shape}, \text{scale})$ distribution.
    pub fn new(shape: f64, scale: f64) -> Result<Self, ProbError> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "shape",
                value: shape,
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "scale",
                value: scale,
            });
        }
        Ok(Self { shape, scale })
    }

    /// Returns shape parameter $k$.
    #[must_use]
    pub const fn shape(&self) -> f64 {
        self.shape
    }

    /// Returns scale parameter $\lambda$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }
}

impl LogDensity<f64> for Weibull {
    fn log_density(&self, x: f64) -> f64 {
        if !x.is_finite() || x < 0.0 {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 {
            return if self.shape > 1.0 {
                f64::NEG_INFINITY
            } else if (self.shape - 1.0).abs() <= f64::EPSILON {
                -log(self.scale)
            } else {
                f64::INFINITY
            };
        }
        let r = x / self.scale;
        log(self.shape / self.scale) + (self.shape - 1.0) * log(r) - pow(r, self.shape)
    }
}

impl Quantile<f64> for Weibull {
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
        Ok(self.scale * pow(-log1p(-p), 1.0 / self.shape))
    }
}

impl SeededSampler<f64> for Weibull {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> f64 {
        let u = sample_open_unit::<f64, R>(rng);
        self.scale * pow(-log(u), 1.0 / self.shape)
    }
}

impl ContinuousDistribution for Weibull {
    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            f64::NAN
        } else if x <= 0.0 {
            0.0
        } else if x == f64::INFINITY {
            1.0
        } else {
            (-expm1(-pow(x / self.scale, self.shape))).clamp(0.0, 1.0)
        }
    }

    fn mean(&self) -> Option<f64> {
        Some(self.scale * gamma_function(1.0 + 1.0 / self.shape))
    }

    fn variance(&self) -> Option<f64> {
        if self.shape > 1e4 {
            let e = 1.0 / self.shape;
            let s = self.scale * e;
            Some(s * s * gamma_variance_ratio(e))
        } else {
            let g1 = gamma_function(1.0 + 1.0 / self.shape);
            let g2 = gamma_function(1.0 + 2.0 / self.shape);
            Some(self.scale * self.scale * (g2 - g1 * g1))
        }
    }
}
