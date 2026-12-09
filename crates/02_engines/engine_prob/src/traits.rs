// [cite:engine_prob]
//! Core `#![no_std]` probability distribution, quantile, log-density, and seeded sampling traits.

use crate::error::ProbError;
use math_rng::OxidizeRng;
use rand_core::RngCore;

/// Evaluates log-density $\ln f(x)$ (or log-PMF $\ln P(X = k)$) and density $f(x)$.
pub trait LogDensity<X> {
    /// Evaluates the natural logarithm of the density or probability mass at `x`.
    fn log_density(&self, x: X) -> f64;

    /// Evaluates the density or probability mass $\exp(\ln f(x))$ at `x`.
    fn density(&self, x: X) -> f64 {
        let lp = self.log_density(x);
        if lp.is_infinite() && lp.is_sign_negative() {
            0.0
        } else {
            libm::exp(lp)
        }
    }
}

/// Evaluates the inverse cumulative distribution function (quantile function) $F^{-1}(p)$.
pub trait Quantile<X> {
    /// Returns the quantile at probability $p \in [0, 1]$, or [`ProbError::InvalidProbability`]
    /// if $p$ is non-finite or outside the valid domain.
    fn quantile(&self, p: f64) -> Result<X, ProbError>;
}

/// Deterministic `#![no_std]` sampler accepting any [`RngCore`] or an explicit `u64` seed.
pub trait SeededSampler<X> {
    /// Draws a single variate from `rng` with zero heap allocation.
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> X;

    /// Draws a single deterministic variate using an explicit [`OxidizeRng`] seed.
    fn sample_seeded(&self, seed: u64) -> X {
        let mut rng = OxidizeRng::new(seed);
        self.sample_with_rng(&mut rng)
    }

    /// Fills `out` in-place with independent draws from `rng` with zero heap allocation.
    fn sample_slice_into<R: RngCore + ?Sized>(&self, out: &mut [X], rng: &mut R) {
        for slot in out.iter_mut() {
            *slot = self.sample_with_rng(rng);
        }
    }
}

/// Unified trait for continuous univariate probability distributions on $\mathbb{R}$.
pub trait ContinuousDistribution:
    LogDensity<f64> + Quantile<f64> + SeededSampler<f64>
{
    /// Probability density function $f(x)$.
    fn pdf(&self, x: f64) -> f64 {
        self.density(x)
    }

    /// Log probability density function $\ln f(x)$.
    fn log_pdf(&self, x: f64) -> f64 {
        self.log_density(x)
    }

    /// Cumulative distribution function $F(x) = P(X \le x)$.
    fn cdf(&self, x: f64) -> f64;

    /// Survival function $S(x) = 1 - F(x) = P(X > x)$.
    fn sf(&self, x: f64) -> f64 {
        let c = self.cdf(x);
        if c.is_nan() {
            f64::NAN
        } else {
            (1.0 - c).clamp(0.0, 1.0)
        }
    }

    /// Analytical mean $\mathbb{E}[X]$, or `None` if undefined/infinite.
    fn mean(&self) -> Option<f64>;

    /// Analytical variance $\operatorname{Var}(X)$, or `None` if undefined/infinite.
    fn variance(&self) -> Option<f64>;

    /// Analytical standard deviation $\sqrt{\operatorname{Var}(X)}$, or `None` if undefined/infinite.
    fn std_dev(&self) -> Option<f64> {
        self.variance().map(libm::sqrt)
    }
}

/// Unified trait for discrete probability distributions over non-negative integers $\mathbb{N}_0$.
pub trait DiscreteDistribution:
    LogDensity<u64> + Quantile<u64> + SeededSampler<u64>
{
    /// Probability mass function $P(X = k)$.
    fn pmf(&self, k: u64) -> f64 {
        self.density(k)
    }

    /// Log probability mass function $\ln P(X = k)$.
    fn log_pmf(&self, k: u64) -> f64 {
        self.log_density(k)
    }

    /// Cumulative distribution function $F(k) = P(X \le k)$.
    fn cdf(&self, k: u64) -> f64;

    /// Survival function $S(k) = P(X > k) = 1 - F(k)$.
    fn sf(&self, k: u64) -> f64 {
        let c = self.cdf(k);
        if c.is_nan() {
            f64::NAN
        } else {
            (1.0 - c).clamp(0.0, 1.0)
        }
    }

    /// Analytical mean $\mathbb{E}[X]$, or `None` if undefined/infinite.
    fn mean(&self) -> Option<f64>;

    /// Analytical variance $\operatorname{Var}(X)$, or `None` if undefined/infinite.
    fn variance(&self) -> Option<f64>;

    /// Analytical standard deviation $\sqrt{\operatorname{Var}(X)}$, or `None` if undefined/infinite.
    fn std_dev(&self) -> Option<f64> {
        self.variance().map(libm::sqrt)
    }
}
