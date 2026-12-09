// [cite:engine_prob]
//! `#![no_std]` zero-allocation conjugate Bayesian models with equal-tailed credible intervals,
//! posterior predictive summaries, and exact log marginal likelihoods / log Bayes factors.

pub mod beta_gamma;
pub mod dirichlet_multinomial;
pub mod normal_models;

pub use beta_gamma::{BetaBinomial, GammaPoisson};
pub use dirichlet_multinomial::DirichletMultinomial;
pub use normal_models::{NormalInverseGamma, NormalNormal};

use crate::error::ProbError;

/// Equal-tailed Bayesian credible interval $[\text{lower}, \text{upper}]$ at probability `level`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CredibleInterval {
    /// Lower quantile bound.
    pub lower: f64,
    /// Upper quantile bound.
    pub upper: f64,
    /// Credible mass $\in (0, 1)$, e.g. `0.95`.
    pub level: f64,
}

/// Summary moments of a posterior predictive distribution.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PosteriorPredictiveSummary {
    /// Posterior predictive expectation $\mathbb{E}[\tilde{y} \mid y]$.
    pub mean: f64,
    /// Posterior predictive variance $\operatorname{Var}(\tilde{y} \mid y)$, or `None` if undefined.
    pub variance: Option<f64>,
}

pub(crate) fn validate_credible_level(level: f64) -> Result<(f64, f64), ProbError> {
    if !level.is_finite() || level <= 0.0 || level >= 1.0 {
        return Err(ProbError::InvalidProbability { value: level });
    }
    let tail = 0.5 * (1.0 - level);
    Ok((tail, 1.0 - tail))
}
