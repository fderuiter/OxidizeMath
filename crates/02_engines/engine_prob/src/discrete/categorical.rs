// [cite:engine_prob]
//! `#![no_std]` zero-allocation slice-backed [`Categorical`] distribution and optional
//! `alloc`-backed [`CategoricalOwned`] convenience wrapper.

use crate::error::ProbError;
use crate::traits::{DiscreteDistribution, LogDensity, Quantile, SeededSampler};
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use libm::log;
use math_commons::math_kernel::types::sample_categorical_index;
use rand_core::RngCore;

fn validate_weights(weights: &[f64]) -> Result<f64, ProbError> {
    if weights.is_empty() {
        return Err(ProbError::InvalidWeights {
            reason: "categorical weights must be non-empty",
        });
    }
    let mut sum = 0.0;
    for &w in weights {
        if !w.is_finite() || w < 0.0 {
            return Err(ProbError::InvalidWeights {
                reason: "categorical weights must be finite and non-negative",
            });
        }
        sum += w;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(ProbError::InvalidWeights {
            reason: "categorical weights must have strictly positive total mass",
        });
    }
    Ok(sum)
}

/// Zero-allocation slice-backed Categorical distribution over $\{0, \dots, K-1\}$.
///
/// Accepts unnormalized non-negative finite weights and normalizes lazily via `total_weight`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Categorical<'a> {
    weights: &'a [f64],
    total_weight: f64,
}

impl<'a> Categorical<'a> {
    /// Constructs a validated slice-backed [`Categorical`] distribution.
    pub fn new(weights: &'a [f64]) -> Result<Self, ProbError> {
        let total_weight = validate_weights(weights)?;
        Ok(Self {
            weights,
            total_weight,
        })
    }

    /// Returns the number of categories $K$.
    #[must_use]
    pub const fn num_categories(&self) -> usize {
        self.weights.len()
    }

    /// Returns the underlying weights slice.
    #[must_use]
    pub const fn weights(&self) -> &'a [f64] {
        self.weights
    }

    /// Returns the normalized probability of category `k`.
    #[must_use]
    pub fn prob(&self, k: usize) -> f64 {
        self.weights
            .get(k)
            .map_or(0.0, |&w| (w / self.total_weight).clamp(0.0, 1.0))
    }
}

impl LogDensity<u64> for Categorical<'_> {
    fn log_density(&self, k: u64) -> f64 {
        let Ok(idx) = usize::try_from(k) else {
            return f64::NEG_INFINITY;
        };
        let p = self.prob(idx);
        if p <= 0.0 { f64::NEG_INFINITY } else { log(p) }
    }
}

impl Quantile<u64> for Categorical<'_> {
    fn quantile(&self, q: f64) -> Result<u64, ProbError> {
        if !q.is_finite() || !(0.0..=1.0).contains(&q) {
            return Err(ProbError::InvalidProbability { value: q });
        }
        let target = q * self.total_weight;
        let mut cum = 0.0;
        let mut last_pos = 0_usize;
        for (i, &w) in self.weights.iter().enumerate() {
            if w > 0.0 {
                last_pos = i;
                cum += w;
                if cum >= target {
                    return Ok(i as u64);
                }
            }
        }
        Ok(last_pos as u64)
    }
}

impl SeededSampler<u64> for Categorical<'_> {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> u64 {
        sample_categorical_index(self.weights, rng).unwrap_or(0) as u64
    }
}

impl DiscreteDistribution for Categorical<'_> {
    fn cdf(&self, k: u64) -> f64 {
        let max_idx = usize::try_from(k).unwrap_or(usize::MAX);
        if max_idx >= self.weights.len().saturating_sub(1) {
            return 1.0;
        }
        let mut cum = 0.0;
        for &w in &self.weights[..=max_idx] {
            cum += w;
        }
        (cum / self.total_weight).clamp(0.0, 1.0)
    }

    fn mean(&self) -> Option<f64> {
        let mut m = 0.0;
        for (i, &w) in self.weights.iter().enumerate() {
            m += (i as f64) * (w / self.total_weight);
        }
        Some(m)
    }

    fn variance(&self) -> Option<f64> {
        let mu = self.mean()?;
        let mut var = 0.0;
        for (i, &w) in self.weights.iter().enumerate() {
            let d = (i as f64) - mu;
            var += d * d * (w / self.total_weight);
        }
        Some(var)
    }
}

/// Owned `alloc`-backed Categorical distribution supporting `serde` serialization.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CategoricalOwned {
    weights: Vec<f64>,
    total_weight: f64,
}

#[cfg(feature = "alloc")]
impl CategoricalOwned {
    /// Constructs a validated owned [`CategoricalOwned`] distribution.
    pub fn new(weights: Vec<f64>) -> Result<Self, ProbError> {
        let total_weight = validate_weights(&weights)?;
        Ok(Self {
            weights,
            total_weight,
        })
    }

    /// Borrows this distribution as a zero-allocation [`Categorical`] view.
    #[must_use]
    pub fn as_view(&self) -> Categorical<'_> {
        Categorical {
            weights: &self.weights,
            total_weight: self.total_weight,
        }
    }
}

#[cfg(feature = "alloc")]
impl LogDensity<u64> for CategoricalOwned {
    fn log_density(&self, k: u64) -> f64 {
        self.as_view().log_density(k)
    }
}

#[cfg(feature = "alloc")]
impl Quantile<u64> for CategoricalOwned {
    fn quantile(&self, q: f64) -> Result<u64, ProbError> {
        self.as_view().quantile(q)
    }
}

#[cfg(feature = "alloc")]
impl SeededSampler<u64> for CategoricalOwned {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> u64 {
        self.as_view().sample_with_rng(rng)
    }
}

#[cfg(feature = "alloc")]
impl DiscreteDistribution for CategoricalOwned {
    fn cdf(&self, k: u64) -> f64 {
        self.as_view().cdf(k)
    }

    fn mean(&self) -> Option<f64> {
        self.as_view().mean()
    }

    fn variance(&self) -> Option<f64> {
        self.as_view().variance()
    }
}
