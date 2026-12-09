// [cite:engine_prob]
//! Bernoulli, Binomial, and Geometric `#![no_std]` discrete probability distributions.

use crate::discrete::ln_choose;
use crate::error::ProbError;
use crate::traits::{DiscreteDistribution, LogDensity, Quantile, SeededSampler};
use libm::{ceil, exp, log, log1p};
use math_commons::math_kernel::types::sample_open_unit;
use math_commons::special_functions::reg_incomplete_beta;
use rand_core::RngCore;

/// Bernoulli distribution $\operatorname{Bernoulli}(p)$ over $\{0, 1\}$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Bernoulli {
    p: f64,
}

impl Bernoulli {
    /// Constructs a validated $\operatorname{Bernoulli}(p)$ distribution with $p \in [0, 1]$.
    pub fn new(p: f64) -> Result<Self, ProbError> {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(ProbError::InvalidProbability { value: p });
        }
        Ok(Self { p })
    }

    /// Returns success probability $p$.
    #[must_use]
    pub const fn p(&self) -> f64 {
        self.p
    }
}

impl LogDensity<u64> for Bernoulli {
    fn log_density(&self, k: u64) -> f64 {
        match k {
            0 => {
                if self.p >= 1.0 {
                    f64::NEG_INFINITY
                } else {
                    log1p(-self.p)
                }
            }
            1 => {
                if self.p <= 0.0 {
                    f64::NEG_INFINITY
                } else {
                    log(self.p)
                }
            }
            _ => f64::NEG_INFINITY,
        }
    }
}

impl Quantile<u64> for Bernoulli {
    fn quantile(&self, q: f64) -> Result<u64, ProbError> {
        if !q.is_finite() || !(0.0..=1.0).contains(&q) {
            return Err(ProbError::InvalidProbability { value: q });
        }
        Ok(u64::from(q > 1.0 - self.p))
    }
}

impl SeededSampler<u64> for Bernoulli {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> u64 {
        u64::from(sample_open_unit::<f64, R>(rng) < self.p)
    }
}

impl DiscreteDistribution for Bernoulli {
    fn cdf(&self, k: u64) -> f64 {
        if k == 0 { 1.0 - self.p } else { 1.0 }
    }

    fn mean(&self) -> Option<f64> {
        Some(self.p)
    }

    fn variance(&self) -> Option<f64> {
        Some(self.p * (1.0 - self.p))
    }
}

/// Binomial distribution $\operatorname{Binomial}(n, p)$ over $\{0, \dots, n\}$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Binomial {
    n: u64,
    p: f64,
}

impl Binomial {
    /// Constructs a validated $\operatorname{Binomial}(n, p)$ distribution.
    pub fn new(n: u64, p: f64) -> Result<Self, ProbError> {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(ProbError::InvalidProbability { value: p });
        }
        Ok(Self { n, p })
    }

    /// Returns number of trials $n$.
    #[must_use]
    pub const fn n(&self) -> u64 {
        self.n
    }

    /// Returns success probability $p$.
    #[must_use]
    pub const fn p(&self) -> f64 {
        self.p
    }
}

impl LogDensity<u64> for Binomial {
    fn log_density(&self, k: u64) -> f64 {
        if k > self.n {
            return f64::NEG_INFINITY;
        }
        if self.p == 0.0 {
            return if k == 0 { 0.0 } else { f64::NEG_INFINITY };
        }
        if self.p == 1.0 {
            return if k == self.n { 0.0 } else { f64::NEG_INFINITY };
        }
        ln_choose(self.n, k) + (k as f64) * log(self.p) + ((self.n - k) as f64) * log1p(-self.p)
    }
}

impl Quantile<u64> for Binomial {
    fn quantile(&self, q: f64) -> Result<u64, ProbError> {
        if !q.is_finite() || !(0.0..=1.0).contains(&q) {
            return Err(ProbError::InvalidProbability { value: q });
        }
        if q == 0.0 {
            return Ok(0);
        }
        if q == 1.0 {
            return Ok(self.n);
        }
        let mut lo = 0_u64;
        let mut hi = self.n;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.cdf(mid) < q {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Ok(lo)
    }
}

impl SeededSampler<u64> for Binomial {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> u64 {
        if self.p == 0.0 || self.n == 0 {
            return 0;
        }
        if self.p == 1.0 {
            return self.n;
        }
        if self.n <= 64 {
            let mut count = 0_u64;
            for _ in 0..self.n {
                if sample_open_unit::<f64, R>(rng) < self.p {
                    count += 1;
                }
            }
            return count;
        }
        let u = sample_open_unit::<f64, R>(rng);
        self.quantile(u).unwrap_or(self.n)
    }
}

impl DiscreteDistribution for Binomial {
    fn cdf(&self, k: u64) -> f64 {
        if k >= self.n {
            return 1.0;
        }
        if self.p == 0.0 {
            return 1.0;
        }
        if self.p == 1.0 {
            return 0.0;
        }
        reg_incomplete_beta((self.n - k) as f64, (k + 1) as f64, 1.0 - self.p).clamp(0.0, 1.0)
    }

    fn mean(&self) -> Option<f64> {
        Some((self.n as f64) * self.p)
    }

    fn variance(&self) -> Option<f64> {
        Some((self.n as f64) * self.p * (1.0 - self.p))
    }
}

/// Geometric distribution $\operatorname{Geometric}(p)$ counting failures $k \in \{0, 1, 2, \dots\}$
/// before the first success, with $P(X = k) = (1 - p)^k p$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Geometric {
    p: f64,
}

impl Geometric {
    /// Constructs a validated $\operatorname{Geometric}(p)$ distribution with $p \in (0, 1]$.
    pub fn new(p: f64) -> Result<Self, ProbError> {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(ProbError::InvalidProbability { value: p });
        }
        Ok(Self { p })
    }

    /// Returns success probability $p$.
    #[must_use]
    pub const fn p(&self) -> f64 {
        self.p
    }
}

impl LogDensity<u64> for Geometric {
    fn log_density(&self, k: u64) -> f64 {
        if self.p == 1.0 {
            return if k == 0 { 0.0 } else { f64::NEG_INFINITY };
        }
        (k as f64) * log1p(-self.p) + log(self.p)
    }
}

impl Quantile<u64> for Geometric {
    fn quantile(&self, q: f64) -> Result<u64, ProbError> {
        if !q.is_finite() || !(0.0..=1.0).contains(&q) {
            return Err(ProbError::InvalidProbability { value: q });
        }
        if q <= self.p || self.p == 1.0 {
            return Ok(0);
        }
        if q >= 1.0 {
            return Ok(u64::MAX);
        }
        let k = ceil(log1p(-q) / log1p(-self.p) - 1.0).max(0.0);
        Ok(k as u64)
    }
}

impl SeededSampler<u64> for Geometric {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> u64 {
        if self.p == 1.0 {
            return 0;
        }
        let u = sample_open_unit::<f64, R>(rng);
        let k = libm::floor(log(u) / log1p(-self.p));
        k.max(0.0) as u64
    }
}

impl DiscreteDistribution for Geometric {
    fn cdf(&self, k: u64) -> f64 {
        if self.p == 1.0 {
            return 1.0;
        }
        (1.0 - exp(((k as f64) + 1.0) * log1p(-self.p))).clamp(0.0, 1.0)
    }

    fn mean(&self) -> Option<f64> {
        Some((1.0 - self.p) / self.p)
    }

    fn variance(&self) -> Option<f64> {
        Some((1.0 - self.p) / (self.p * self.p))
    }
}
