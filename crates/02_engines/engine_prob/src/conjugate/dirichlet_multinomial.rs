// [cite:engine_prob]
//! Fixed-dimension `#![no_std]` Dirichlet-Multinomial conjugate Bayesian model.

use crate::conjugate::{
    CredibleInterval, PosteriorPredictiveSummary, validate_credible_level,
};
use crate::continuous::Beta;
use crate::error::ProbError;
use crate::traits::Quantile;
use math_commons::special_functions::ln_gamma;

/// Stack-allocated `#![no_std]` Dirichlet-Multinomial conjugate model over `K` categories:
/// $\boldsymbol{\theta} \sim \operatorname{Dirichlet}(\boldsymbol{\alpha})$,
/// $\mathbf{n} \mid \boldsymbol{\theta} \sim \operatorname{Multinomial}(N, \boldsymbol{\theta})$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirichletMultinomial<const K: usize> {
    alpha: [f64; K],
}

impl<const K: usize> DirichletMultinomial<K> {
    /// Constructs a validated Dirichlet prior with strictly positive finite concentrations `alpha`.
    pub fn new(alpha: [f64; K]) -> Result<Self, ProbError> {
        if K == 0 {
            return Err(ProbError::DimensionMismatch {
                expected: 1,
                actual: 0,
            });
        }
        for &a in &alpha {
            if !a.is_finite() || a <= 0.0 {
                return Err(ProbError::InvalidParameter {
                    name: "alpha",
                    value: a,
                });
            }
        }
        Ok(Self { alpha })
    }

    /// Returns the concentration vector $\boldsymbol{\alpha}$.
    #[must_use]
    pub const fn alpha(&self) -> &[f64; K] {
        &self.alpha
    }

    /// Returns the total concentration $\alpha_0 = \sum_{k=1}^K \alpha_k$.
    #[must_use]
    pub fn total_concentration(&self) -> f64 {
        let mut s = 0.0;
        for &a in &self.alpha {
            s += a;
        }
        s
    }

    /// Returns the conjugate posterior after observing category counts `counts`.
    pub fn update(&self, counts: &[u64; K]) -> Result<Self, ProbError> {
        let mut next = [0.0_f64; K];
        for i in 0..K {
            next[i] = self.alpha[i] + (counts[i] as f64);
        }
        Self::new(next)
    }

    /// Posterior mean probability vector $\mathbb{E}[\theta_k] = \alpha_k / \alpha_0$.
    #[must_use]
    pub fn posterior_mean(&self) -> [f64; K] {
        let total = self.total_concentration();
        let mut out = [0.0_f64; K];
        for (slot, &a) in out.iter_mut().zip(self.alpha.iter()) {
            *slot = a / total;
        }
        out
    }

    /// Marginal Beta equal-tailed credible interval for category `index` at probability `level`.
    pub fn marginal_credible_interval(
        &self,
        index: usize,
        level: f64,
    ) -> Result<CredibleInterval, ProbError> {
        if index >= K {
            return Err(ProbError::DimensionMismatch {
                expected: K,
                actual: index + 1,
            });
        }
        let (lo_q, hi_q) = validate_credible_level(level)?;
        let a = self.alpha[index];
        let b = self.total_concentration() - a;
        let marginal = Beta::new(a, b)?;
        Ok(CredibleInterval {
            lower: marginal.quantile(lo_q)?,
            upper: marginal.quantile(hi_q)?,
            level,
        })
    }

    /// Posterior predictive summary for category `index` count in `future_trials` draws.
    pub fn posterior_predictive_component(
        &self,
        index: usize,
        future_trials: u64,
    ) -> Result<PosteriorPredictiveSummary, ProbError> {
        if index >= K {
            return Err(ProbError::DimensionMismatch {
                expected: K,
                actual: index + 1,
            });
        }
        let n = future_trials as f64;
        let total = self.total_concentration();
        let p = self.alpha[index] / total;
        let var = n * p * (1.0 - p) * (total + n) / (total + 1.0);
        Ok(PosteriorPredictiveSummary {
            mean: n * p,
            variance: Some(var),
        })
    }

    /// Exact log marginal likelihood $\ln P(\mathbf{n} \mid \boldsymbol{\alpha})$ (Dirichlet-Multinomial).
    #[must_use]
    pub fn log_marginal_likelihood(&self, counts: &[u64; K]) -> f64 {
        let total_n: u64 = counts.iter().copied().sum();
        let nf = total_n as f64;
        let alpha0 = self.total_concentration();
        let mut log_ml = ln_gamma(nf + 1.0) + ln_gamma(alpha0) - ln_gamma(alpha0 + nf);
        for (&a, &c) in self.alpha.iter().zip(counts.iter()) {
            let ci = c as f64;
            log_ml += ln_gamma(a + ci) - ln_gamma(a) - ln_gamma(ci + 1.0);
        }
        log_ml
    }

    /// Log Bayes factor $\ln \mathrm{BF}_{10}$ comparing `self` against `null` on `counts`.
    #[must_use]
    pub fn log_bayes_factor(&self, null: &Self, counts: &[u64; K]) -> f64 {
        self.log_marginal_likelihood(counts) - null.log_marginal_likelihood(counts)
    }
}
