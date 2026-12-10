// [cite:engine_prob]
//! Beta-Binomial and Gamma-Poisson `#![no_std]` conjugate Bayesian models.

use crate::conjugate::{CredibleInterval, PosteriorPredictiveSummary, validate_credible_level};
use crate::continuous::{Beta, Gamma};
use crate::discrete::ln_choose;
use crate::error::ProbError;
use crate::traits::{ContinuousDistribution, Quantile};
use libm::{log, log1p};
use math_commons::special_functions::{ln_beta, ln_gamma};

/// Beta-Binomial conjugate model: $\theta \sim \operatorname{Beta}(\alpha, \beta)$,
/// $k \mid \theta \sim \operatorname{Binomial}(n, \theta)$.
///
/// Reference: `docs/math_specs/engine_prob.md`.
///
/// # Stability
/// Computes log marginal likelihoods and log Bayes factors directly in log space via `ln_beta`.
///
/// # Domain of Validity
/// Requires finite $\alpha > 0, \beta > 0$, and observed successes $k \le n$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BetaBinomial {
    alpha: f64,
    beta: f64,
}

impl BetaBinomial {
    /// Constructs a validated Beta prior $\operatorname{Beta}(\alpha, \beta)$.
    pub fn new(alpha: f64, beta: f64) -> Result<Self, ProbError> {
        let _ = Beta::new(alpha, beta)?;
        Ok(Self { alpha, beta })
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

    /// Returns the conjugate posterior after observing `successes` in `trials`.
    pub fn update(&self, successes: u64, trials: u64) -> Result<Self, ProbError> {
        if successes > trials {
            return Err(ProbError::InvalidParameter {
                name: "successes",
                value: successes as f64,
            });
        }
        Self::new(
            self.alpha + (successes as f64),
            self.beta + ((trials - successes) as f64),
        )
    }

    /// Returns the underlying [`Beta`] distribution.
    pub fn posterior(&self) -> Result<Beta, ProbError> {
        Beta::new(self.alpha, self.beta)
    }

    /// Posterior mean $\alpha / (\alpha + \beta)$.
    #[must_use]
    pub fn posterior_mean(&self) -> f64 {
        self.alpha / (self.alpha + self.beta)
    }

    /// Equal-tailed credible interval at probability `level` $\in (0, 1)$.
    pub fn credible_interval(&self, level: f64) -> Result<CredibleInterval, ProbError> {
        let (lo_q, hi_q) = validate_credible_level(level)?;
        let dist = self.posterior()?;
        Ok(CredibleInterval {
            lower: dist.quantile(lo_q)?,
            upper: dist.quantile(hi_q)?,
            level,
        })
    }

    /// Posterior predictive summary for `future_trials` Binomial trials.
    #[must_use]
    pub fn posterior_predictive(&self, future_trials: u64) -> PosteriorPredictiveSummary {
        let n = future_trials as f64;
        let s = self.alpha + self.beta;
        let mean = n * self.alpha / s;
        let var = n * self.alpha * self.beta * (s + n) / (s * s * (s + 1.0));
        PosteriorPredictiveSummary {
            mean,
            variance: Some(var),
        }
    }

    /// Log marginal likelihood $\ln P(k \mid n, \alpha, \beta)$ (Beta-Binomial evidence).
    pub fn log_marginal_likelihood(&self, successes: u64, trials: u64) -> Result<f64, ProbError> {
        if successes > trials {
            return Err(ProbError::InvalidParameter {
                name: "successes",
                value: successes as f64,
            });
        }
        let k = successes as f64;
        let f = (trials - successes) as f64;
        Ok(
            ln_choose(trials, successes) + ln_beta(self.alpha + k, self.beta + f)
                - ln_beta(self.alpha, self.beta),
        )
    }

    /// Log Bayes factor $\ln \mathrm{BF}_{10} = \ln P(k \mid \text{self}) - \ln P(k \mid \text{null})$.
    pub fn log_bayes_factor(
        &self,
        null: &Self,
        successes: u64,
        trials: u64,
    ) -> Result<f64, ProbError> {
        Ok(self.log_marginal_likelihood(successes, trials)?
            - null.log_marginal_likelihood(successes, trials)?)
    }

    /// Log Bayes factor comparing this Beta prior against a point null hypothesis $H_0: \theta = p_0$.
    pub fn log_bayes_factor_vs_point(
        &self,
        p0: f64,
        successes: u64,
        trials: u64,
    ) -> Result<f64, ProbError> {
        if !p0.is_finite() || p0 <= 0.0 || p0 >= 1.0 {
            return Err(ProbError::InvalidProbability { value: p0 });
        }
        let m1 = self.log_marginal_likelihood(successes, trials)?;
        let m0 = ln_choose(trials, successes)
            + (successes as f64) * log(p0)
            + ((trials - successes) as f64) * log1p(-p0);
        Ok(m1 - m0)
    }
}

/// Gamma-Poisson conjugate model: $\lambda \sim \operatorname{Gamma}(\alpha, \beta)$,
/// $y_i \mid \lambda \sim \operatorname{Poisson}(\lambda)$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GammaPoisson {
    shape: f64,
    rate: f64,
}

impl GammaPoisson {
    /// Constructs a validated Gamma prior $\operatorname{Gamma}(\text{shape}, \text{rate})$.
    pub fn new(shape: f64, rate: f64) -> Result<Self, ProbError> {
        let _ = Gamma::new(shape, rate)?;
        Ok(Self { shape, rate })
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

    /// Returns the conjugate posterior after observing `total_count` events over `exposure` units.
    pub fn update(&self, total_count: u64, exposure: f64) -> Result<Self, ProbError> {
        if !exposure.is_finite() || exposure < 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "exposure",
                value: exposure,
            });
        }
        Self::new(self.shape + (total_count as f64), self.rate + exposure)
    }

    /// Returns the underlying [`Gamma`] posterior distribution.
    pub fn posterior(&self) -> Result<Gamma, ProbError> {
        Gamma::new(self.shape, self.rate)
    }

    /// Posterior mean $\alpha / \beta$.
    #[must_use]
    pub fn posterior_mean(&self) -> f64 {
        self.shape / self.rate
    }

    /// Equal-tailed credible interval for rate $\lambda$ at probability `level`.
    pub fn credible_interval(&self, level: f64) -> Result<CredibleInterval, ProbError> {
        let (lo_q, hi_q) = validate_credible_level(level)?;
        let dist = self.posterior()?;
        Ok(CredibleInterval {
            lower: dist.quantile(lo_q)?,
            upper: dist.quantile(hi_q)?,
            level,
        })
    }

    /// Posterior predictive summary for a single future unit-exposure Poisson count
    /// ($\operatorname{NegBin}(\alpha, \beta / (\beta + 1))$).
    #[must_use]
    pub fn posterior_predictive(&self) -> PosteriorPredictiveSummary {
        let mean = self.shape / self.rate;
        let var = mean * (1.0 + 1.0 / self.rate);
        PosteriorPredictiveSummary {
            mean,
            variance: Some(var),
        }
    }

    /// Log marginal likelihood $\ln P(k \mid \text{exposure}, \alpha, \beta)$ for total count `k`.
    pub fn log_marginal_likelihood(&self, count: u64, exposure: f64) -> Result<f64, ProbError> {
        if !exposure.is_finite() || exposure <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "exposure",
                value: exposure,
            });
        }
        let k = count as f64;
        Ok(
            self.shape * log(self.rate) - ln_gamma(self.shape) + ln_gamma(self.shape + k)
                - ln_gamma(k + 1.0)
                + k * log(exposure)
                - (self.shape + k) * log(self.rate + exposure),
        )
    }

    /// Log Bayes factor $\ln \mathrm{BF}_{10}$ comparing `self` against `null` on `(count, exposure)`.
    pub fn log_bayes_factor(
        &self,
        null: &Self,
        count: u64,
        exposure: f64,
    ) -> Result<f64, ProbError> {
        Ok(self.log_marginal_likelihood(count, exposure)?
            - null.log_marginal_likelihood(count, exposure)?)
    }

    /// Posterior variance $\alpha / \beta^2$.
    #[must_use]
    pub fn posterior_variance(&self) -> f64 {
        self.posterior()
            .ok()
            .and_then(|g| g.variance())
            .unwrap_or(f64::NAN)
    }
}
