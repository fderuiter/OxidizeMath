//! Pure-Rust continuous valuation distributions (`Uniform`, `Exp`, `Beta`) for mechanism design,
//! delegating to Tier 2 `engine_prob`.

use engine_prob::{ContinuousDistribution, SeededSampler};
use math_rng::RngCore;

/// Deterministic sampling trait replacing `rand::distributions::Distribution`.
pub trait RandDistribution<T> {
    /// Draws a single variate from `rng`.
    fn sample<R: RngCore + ?Sized>(&self, rng: &mut R) -> T;
}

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
    inner: engine_prob::Uniform,
}

impl Uniform {
    /// Constructs a validated `Uniform(min, max)` distribution.
    #[verified_engine::verified]
    pub fn new(min: f64, max: f64) -> Result<Self, DistributionError> {
        let inner =
            engine_prob::Uniform::new(min, max).map_err(|_| DistributionError::InvalidBounds)?;
        Ok(Self { inner })
    }
}

impl Continuous<f64, f64> for Uniform {
    fn pdf(&self, x: f64) -> f64 {
        self.inner.pdf(x)
    }

    fn ln_pdf(&self, x: f64) -> f64 {
        self.inner.log_pdf(x)
    }
}

impl ContinuousCDF<f64, f64> for Uniform {
    fn cdf(&self, x: f64) -> f64 {
        self.inner.cdf(x)
    }

    fn sf(&self, x: f64) -> f64 {
        self.inner.sf(x)
    }
}

impl Distribution<f64> for Uniform {
    fn mean(&self) -> Option<f64> {
        self.inner.mean()
    }
}

impl RandDistribution<f64> for Uniform {
    fn sample<R: RngCore + ?Sized>(&self, rng: &mut R) -> f64 {
        self.inner.sample_with_rng(rng)
    }
}

/// Exponential distribution with rate $\lambda > 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Exp {
    inner: engine_prob::Exponential,
}

impl Exp {
    /// Constructs a validated `Exp(rate)` distribution.
    #[verified_engine::verified]
    pub fn new(rate: f64) -> Result<Self, DistributionError> {
        let inner =
            engine_prob::Exponential::new(rate).map_err(|_| DistributionError::InvalidRate)?;
        Ok(Self { inner })
    }
}

impl Continuous<f64, f64> for Exp {
    fn pdf(&self, x: f64) -> f64 {
        self.inner.pdf(x)
    }

    fn ln_pdf(&self, x: f64) -> f64 {
        self.inner.log_pdf(x)
    }
}

impl ContinuousCDF<f64, f64> for Exp {
    fn cdf(&self, x: f64) -> f64 {
        self.inner.cdf(x)
    }

    fn sf(&self, x: f64) -> f64 {
        self.inner.sf(x)
    }
}

impl Distribution<f64> for Exp {
    fn mean(&self) -> Option<f64> {
        self.inner.mean()
    }
}

impl RandDistribution<f64> for Exp {
    fn sample<R: RngCore + ?Sized>(&self, rng: &mut R) -> f64 {
        self.inner.sample_with_rng(rng)
    }
}

/// Beta distribution with shape parameters $\alpha > 0, \beta > 0$ on `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beta {
    inner: engine_prob::Beta,
}

impl Beta {
    /// Constructs a validated `Beta(alpha, beta)` distribution.
    #[verified_engine::verified]
    pub fn new(alpha: f64, beta: f64) -> Result<Self, DistributionError> {
        let inner =
            engine_prob::Beta::new(alpha, beta).map_err(|_| DistributionError::InvalidShape)?;
        Ok(Self { inner })
    }
}

impl Continuous<f64, f64> for Beta {
    fn pdf(&self, x: f64) -> f64 {
        self.inner.pdf(x)
    }

    fn ln_pdf(&self, x: f64) -> f64 {
        self.inner.log_pdf(x)
    }
}

impl ContinuousCDF<f64, f64> for Beta {
    fn cdf(&self, x: f64) -> f64 {
        self.inner.cdf(x)
    }

    fn sf(&self, x: f64) -> f64 {
        self.inner.sf(x)
    }
}

impl Distribution<f64> for Beta {
    fn mean(&self) -> Option<f64> {
        self.inner.mean()
    }
}

impl RandDistribution<f64> for Beta {
    fn sample<R: RngCore + ?Sized>(&self, rng: &mut R) -> f64 {
        self.inner.sample_with_rng(rng)
    }
}
