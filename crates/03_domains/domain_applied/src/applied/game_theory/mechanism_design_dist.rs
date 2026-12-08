//! Pure-Rust continuous valuation distributions (`Uniform`, `Exp`, `Beta`) for mechanism design,
//! replacing the external `statrs` dependency.

use pure_math::pure_math::special_functions::gamma_beta::{ln_beta, reg_incomplete_beta};
use rand::Rng;
use rand::distributions::Distribution as RandDistribution;

/// Probability density trait matching the continuous valuation interface.
pub trait Continuous<K, T> {
    /// Evaluates the probability density function $f(x)$.
    fn pdf(&self, x: K) -> T;
    /// Evaluates the log probability density function $\ln f(x)$.
    fn ln_pdf(&self, x: K) -> T;
}

/// Cumulative distribution trait matching the continuous valuation interface.
pub trait ContinuousCDF<K, T> {
    /// Evaluates the cumulative distribution function $F(x)$.
    fn cdf(&self, x: K) -> T;
    /// Evaluates the survival function $1 - F(x)$.
    fn sf(&self, x: K) -> T;
}

/// Moments trait for valuation distributions.
pub trait Distribution<T> {
    /// Returns the distribution mean if finite.
    fn mean(&self) -> Option<T>;
}

/// Error returned when constructing a continuous valuation distribution with invalid parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistributionError {
    /// Lower bound is not strictly less than upper bound, or non-finite.
    InvalidBounds,
    /// Rate parameter is not strictly positive or non-finite.
    InvalidRate,
    /// Shape parameter is not strictly positive or non-finite.
    InvalidShape,
}

impl core::fmt::Display for DistributionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidBounds => write!(f, "distribution bounds must be finite with min < max"),
            Self::InvalidRate => write!(f, "rate parameter must be finite and strictly positive"),
            Self::InvalidShape => {
                write!(f, "shape parameters must be finite and strictly positive")
            }
        }
    }
}

impl std::error::Error for DistributionError {}

/// Continuous uniform distribution on `[min, max]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Uniform {
    min: f64,
    max: f64,
}

impl Uniform {
    /// Constructs a validated `Uniform(min, max)` distribution.
    #[verified_engine::verified]
    pub fn new(min: f64, max: f64) -> Result<Self, DistributionError> {
        if !min.is_finite() || !max.is_finite() || min >= max {
            return Err(DistributionError::InvalidBounds);
        }
        Ok(Self { min, max })
    }
}

impl Continuous<f64, f64> for Uniform {
    fn pdf(&self, x: f64) -> f64 {
        if x < self.min || x > self.max {
            0.0
        } else {
            1.0 / (self.max - self.min)
        }
    }

    fn ln_pdf(&self, x: f64) -> f64 {
        let p = self.pdf(x);
        if p <= 0.0 { f64::NEG_INFINITY } else { p.ln() }
    }
}

impl ContinuousCDF<f64, f64> for Uniform {
    fn cdf(&self, x: f64) -> f64 {
        if x <= self.min {
            0.0
        } else if x >= self.max {
            1.0
        } else {
            (x - self.min) / (self.max - self.min)
        }
    }

    fn sf(&self, x: f64) -> f64 {
        1.0 - self.cdf(x)
    }
}

impl Distribution<f64> for Uniform {
    fn mean(&self) -> Option<f64> {
        Some(0.5 * (self.min + self.max))
    }
}

impl RandDistribution<f64> for Uniform {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let u: f64 = rng.r#gen();
        self.min + u * (self.max - self.min)
    }
}

/// Exponential distribution with rate $\lambda > 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Exp {
    rate: f64,
}

impl Exp {
    /// Constructs a validated `Exp(rate)` distribution.
    #[verified_engine::verified]
    pub fn new(rate: f64) -> Result<Self, DistributionError> {
        if !rate.is_finite() || rate <= 0.0 {
            return Err(DistributionError::InvalidRate);
        }
        Ok(Self { rate })
    }
}

impl Continuous<f64, f64> for Exp {
    fn pdf(&self, x: f64) -> f64 {
        if x < 0.0 {
            0.0
        } else {
            self.rate * (-self.rate * x).exp()
        }
    }

    fn ln_pdf(&self, x: f64) -> f64 {
        if x < 0.0 {
            f64::NEG_INFINITY
        } else {
            self.rate.ln() - self.rate * x
        }
    }
}

impl ContinuousCDF<f64, f64> for Exp {
    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            0.0
        } else {
            1.0 - (-self.rate * x).exp()
        }
    }

    fn sf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            1.0
        } else {
            (-self.rate * x).exp()
        }
    }
}

impl Distribution<f64> for Exp {
    fn mean(&self) -> Option<f64> {
        Some(1.0 / self.rate)
    }
}

impl RandDistribution<f64> for Exp {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let u: f64 = rng
            .r#gen::<f64>()
            .clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
        -u.ln() / self.rate
    }
}

/// Beta distribution with shape parameters $\alpha > 0, \beta > 0$ on `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beta {
    alpha: f64,
    beta: f64,
    ln_b: f64,
}

impl Beta {
    /// Constructs a validated `Beta(alpha, beta)` distribution.
    #[verified_engine::verified]
    pub fn new(alpha: f64, beta: f64) -> Result<Self, DistributionError> {
        if !alpha.is_finite() || !beta.is_finite() || alpha <= 0.0 || beta <= 0.0 {
            return Err(DistributionError::InvalidShape);
        }
        Ok(Self {
            alpha,
            beta,
            ln_b: ln_beta(alpha, beta),
        })
    }
}

impl Continuous<f64, f64> for Beta {
    fn pdf(&self, x: f64) -> f64 {
        if x < 0.0 || x > 1.0 {
            return 0.0;
        }
        if x == 0.0 {
            if self.alpha > 1.0 {
                return 0.0;
            }
            if (self.alpha - 1.0).abs() <= f64::EPSILON {
                return self.beta;
            }
            return f64::INFINITY;
        }
        if x == 1.0 {
            if self.beta > 1.0 {
                return 0.0;
            }
            if (self.beta - 1.0).abs() <= f64::EPSILON {
                return self.alpha;
            }
            return f64::INFINITY;
        }
        self.ln_pdf(x).exp()
    }

    fn ln_pdf(&self, x: f64) -> f64 {
        if x <= 0.0 || x >= 1.0 {
            return f64::NEG_INFINITY;
        }
        (self.alpha - 1.0) * x.ln() + (self.beta - 1.0) * (1.0 - x).ln() - self.ln_b
    }
}

impl ContinuousCDF<f64, f64> for Beta {
    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            0.0
        } else if x >= 1.0 {
            1.0
        } else {
            reg_incomplete_beta(self.alpha, self.beta, x)
        }
    }

    fn sf(&self, x: f64) -> f64 {
        1.0 - self.cdf(x)
    }
}

impl Distribution<f64> for Beta {
    fn mean(&self) -> Option<f64> {
        Some(self.alpha / (self.alpha + self.beta))
    }
}

fn sample_gamma_mt<R: Rng + ?Sized>(shape: f64, rng: &mut R) -> f64 {
    if shape < 1.0 {
        let u: f64 = rng
            .r#gen::<f64>()
            .clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
        return sample_gamma_mt(shape + 1.0, rng) * u.powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    for _ in 0..1024 {
        let u1: f64 = rng
            .r#gen::<f64>()
            .clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
        let u2: f64 = rng.r#gen::<f64>();
        let z = (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos();
        let v_base = 1.0 + c * z;
        if v_base <= 0.0 {
            continue;
        }
        let v = v_base * v_base * v_base;
        let u: f64 = rng.r#gen::<f64>().clamp(f64::MIN_POSITIVE, 1.0);
        if u < 1.0 - 0.0331 * (z * z) * (z * z) || u.ln() < 0.5 * z * z + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
    d
}

impl RandDistribution<f64> for Beta {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let x = sample_gamma_mt(self.alpha, rng);
        let y = sample_gamma_mt(self.beta, rng);
        if x + y <= 0.0 { 0.5 } else { x / (x + y) }
    }
}
