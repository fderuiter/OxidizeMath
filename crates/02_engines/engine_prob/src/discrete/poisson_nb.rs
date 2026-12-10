// [cite:engine_prob]
//! Poisson, Negative Binomial, and Zero-Inflated Poisson (`Zip`) `#![no_std]` discrete distributions.

use crate::continuous::beta_gamma::sample_gamma_unit;
use crate::error::ProbError;
use crate::traits::{DiscreteDistribution, LogDensity, Quantile, SeededSampler};
use libm::{exp, log, log1p, sqrt};
use math_commons::math_kernel::types::sample_open_unit;
use math_commons::special_functions::{ln_gamma, reg_incomplete_beta, reg_upper_incomplete_gamma};
use rand_core::RngCore;

fn sample_poisson_knuth<R: RngCore + ?Sized>(lambda: f64, rng: &mut R) -> u64 {
    let limit = exp(-lambda);
    let mut k = 0_u64;
    let mut prod = 1.0;
    loop {
        prod *= sample_open_unit::<f64, R>(rng);
        if prod <= limit {
            return k;
        }
        k += 1;
    }
}

fn invert_discrete_cdf<F: Fn(u64) -> f64>(cdf: F, q: f64, mean: f64, std_dev: f64) -> u64 {
    let mut hi = ((mean + 6.0 * std_dev).max(8.0)) as u64;
    while cdf(hi) < q && hi < (u64::MAX / 4) {
        hi = hi.saturating_mul(2);
    }
    let mut lo = 0_u64;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if cdf(mid) < q {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Poisson distribution $\operatorname{Poisson}(\lambda)$ with rate $\lambda > 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Poisson {
    lambda: f64,
}

impl Poisson {
    /// Constructs a validated $\operatorname{Poisson}(\lambda)$ distribution.
    pub fn new(lambda: f64) -> Result<Self, ProbError> {
        if !lambda.is_finite() || lambda <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "lambda",
                value: lambda,
            });
        }
        Ok(Self { lambda })
    }

    /// Returns rate parameter $\lambda$.
    #[must_use]
    pub const fn lambda(&self) -> f64 {
        self.lambda
    }
}

impl LogDensity<u64> for Poisson {
    fn log_density(&self, k: u64) -> f64 {
        let kf = k as f64;
        kf * log(self.lambda) - self.lambda - ln_gamma(kf + 1.0)
    }
}

impl Quantile<u64> for Poisson {
    fn quantile(&self, q: f64) -> Result<u64, ProbError> {
        if !q.is_finite() || !(0.0..=1.0).contains(&q) {
            return Err(ProbError::InvalidProbability { value: q });
        }
        if q == 0.0 {
            return Ok(0);
        }
        if q == 1.0 {
            return Ok(u64::MAX);
        }
        Ok(invert_discrete_cdf(
            |k| self.cdf(k),
            q,
            self.lambda,
            sqrt(self.lambda),
        ))
    }
}

impl SeededSampler<u64> for Poisson {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> u64 {
        if self.lambda < 30.0 {
            sample_poisson_knuth(self.lambda, rng)
        } else {
            let u = sample_open_unit::<f64, R>(rng);
            self.quantile(u).unwrap_or(0)
        }
    }
}

impl DiscreteDistribution for Poisson {
    fn cdf(&self, k: u64) -> f64 {
        reg_upper_incomplete_gamma((k as f64) + 1.0, self.lambda).clamp(0.0, 1.0)
    }

    fn mean(&self) -> Option<f64> {
        Some(self.lambda)
    }

    fn variance(&self) -> Option<f64> {
        Some(self.lambda)
    }
}

/// Negative Binomial distribution $\operatorname{NegBin}(r, p)$ counting failures $k \ge 0$
/// before $r > 0$ successes with success probability $p \in (0, 1]$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NegativeBinomial {
    r: f64,
    p: f64,
}

impl NegativeBinomial {
    /// Constructs a validated $\operatorname{NegBin}(r, p)$ distribution.
    pub fn new(r: f64, p: f64) -> Result<Self, ProbError> {
        if !r.is_finite() || r <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "r",
                value: r,
            });
        }
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(ProbError::InvalidProbability { value: p });
        }
        Ok(Self { r, p })
    }

    /// Returns stopping parameter $r$.
    #[must_use]
    pub const fn r(&self) -> f64 {
        self.r
    }

    /// Returns success probability $p$.
    #[must_use]
    pub const fn p(&self) -> f64 {
        self.p
    }
}

impl LogDensity<u64> for NegativeBinomial {
    fn log_density(&self, k: u64) -> f64 {
        if self.p == 1.0 {
            return if k == 0 { 0.0 } else { f64::NEG_INFINITY };
        }
        let kf = k as f64;
        ln_gamma(kf + self.r) - ln_gamma(self.r) - ln_gamma(kf + 1.0)
            + self.r * log(self.p)
            + kf * log1p(-self.p)
    }
}

impl Quantile<u64> for NegativeBinomial {
    fn quantile(&self, q: f64) -> Result<u64, ProbError> {
        if !q.is_finite() || !(0.0..=1.0).contains(&q) {
            return Err(ProbError::InvalidProbability { value: q });
        }
        if q == 0.0 || self.p == 1.0 {
            return Ok(0);
        }
        if q == 1.0 {
            return Ok(u64::MAX);
        }
        let mean = self.r * (1.0 - self.p) / self.p;
        let sd = sqrt(mean / self.p);
        Ok(invert_discrete_cdf(|k| self.cdf(k), q, mean, sd))
    }
}

impl SeededSampler<u64> for NegativeBinomial {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> u64 {
        if self.p == 1.0 {
            return 0;
        }
        let scale = (1.0 - self.p) / self.p;
        let lambda = sample_gamma_unit(self.r, rng) * scale;
        if lambda <= 0.0 {
            return 0;
        }
        if lambda < 30.0 {
            sample_poisson_knuth(lambda, rng)
        } else {
            Poisson::new(lambda)
                .map(|p| p.sample_with_rng(rng))
                .unwrap_or(0)
        }
    }
}

impl DiscreteDistribution for NegativeBinomial {
    fn cdf(&self, k: u64) -> f64 {
        if self.p == 1.0 {
            return 1.0;
        }
        reg_incomplete_beta(self.r, (k as f64) + 1.0, self.p).clamp(0.0, 1.0)
    }

    fn mean(&self) -> Option<f64> {
        Some(self.r * (1.0 - self.p) / self.p)
    }

    fn variance(&self) -> Option<f64> {
        Some(self.r * (1.0 - self.p) / (self.p * self.p))
    }
}

/// Zero-Inflated Poisson (`ZIP`) distribution with structural-zero probability $\pi \in [0, 1)$
/// and Poisson rate $\lambda > 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Zip {
    pi: f64,
    poisson: Poisson,
}

impl Zip {
    /// Constructs a validated $\operatorname{ZIP}(\pi, \lambda)$ distribution.
    pub fn new(pi: f64, lambda: f64) -> Result<Self, ProbError> {
        if !pi.is_finite() || !(0.0..1.0).contains(&pi) {
            return Err(ProbError::InvalidProbability { value: pi });
        }
        Ok(Self {
            pi,
            poisson: Poisson::new(lambda)?,
        })
    }

    /// Returns structural-zero probability $\pi$.
    #[must_use]
    pub const fn pi(&self) -> f64 {
        self.pi
    }

    /// Returns Poisson rate parameter $\lambda$.
    #[must_use]
    pub const fn lambda(&self) -> f64 {
        self.poisson.lambda()
    }
}

impl LogDensity<u64> for Zip {
    fn log_density(&self, k: u64) -> f64 {
        if k == 0 {
            log(self.pi + (1.0 - self.pi) * exp(-self.poisson.lambda()))
        } else {
            log1p(-self.pi) + self.poisson.log_density(k)
        }
    }
}

impl Quantile<u64> for Zip {
    fn quantile(&self, q: f64) -> Result<u64, ProbError> {
        if !q.is_finite() || !(0.0..=1.0).contains(&q) {
            return Err(ProbError::InvalidProbability { value: q });
        }
        if q <= self.cdf(0) {
            return Ok(0);
        }
        if q == 1.0 {
            return Ok(u64::MAX);
        }
        let mean = self.mean().unwrap_or(1.0);
        let sd = self.std_dev().unwrap_or(1.0);
        Ok(invert_discrete_cdf(|k| self.cdf(k), q, mean, sd))
    }
}

impl SeededSampler<u64> for Zip {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> u64 {
        if sample_open_unit::<f64, R>(rng) < self.pi {
            0
        } else {
            self.poisson.sample_with_rng(rng)
        }
    }
}

impl DiscreteDistribution for Zip {
    fn cdf(&self, k: u64) -> f64 {
        (self.pi + (1.0 - self.pi) * self.poisson.cdf(k)).clamp(0.0, 1.0)
    }

    fn mean(&self) -> Option<f64> {
        Some((1.0 - self.pi) * self.poisson.lambda())
    }

    fn variance(&self) -> Option<f64> {
        let lam = self.poisson.lambda();
        Some((1.0 - self.pi) * lam * (1.0 + self.pi * lam))
    }
}
