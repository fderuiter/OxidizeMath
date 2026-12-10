// [cite:engine_prob]
//! Normal-Normal (known variance) and Normal-Inverse-Gamma (unknown mean & variance)
//! `#![no_std]` conjugate Bayesian models.

use crate::conjugate::{CredibleInterval, PosteriorPredictiveSummary, validate_credible_level};
use crate::continuous::{Normal, StudentT};
use crate::error::ProbError;
use crate::traits::Quantile;
use core::f64::consts::PI;
use libm::{log, sqrt};
use math_commons::special_functions::ln_gamma;

/// Normal-Normal conjugate model with known observation variance $\sigma^2 > 0$:
/// $\mu \sim \mathcal{N}(\mu_0, \tau_0^2)$, $y_i \mid \mu \sim \mathcal{N}(\mu, \sigma^2)$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NormalNormal {
    prior_mean: f64,
    prior_var: f64,
    obs_var: f64,
}

impl NormalNormal {
    /// Constructs a validated Normal-Normal conjugate model.
    pub fn new(prior_mean: f64, prior_var: f64, obs_var: f64) -> Result<Self, ProbError> {
        if !prior_mean.is_finite() {
            return Err(ProbError::InvalidParameter {
                name: "prior_mean",
                value: prior_mean,
            });
        }
        if !prior_var.is_finite() || prior_var <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "prior_var",
                value: prior_var,
            });
        }
        if !obs_var.is_finite() || obs_var <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "obs_var",
                value: obs_var,
            });
        }
        Ok(Self {
            prior_mean,
            prior_var,
            obs_var,
        })
    }

    /// Returns the conjugate posterior after observing `data`.
    pub fn update(&self, data: &[f64]) -> Result<Self, ProbError> {
        if data.is_empty() {
            return Ok(*self);
        }
        let mut sum = 0.0;
        for &y in data {
            if !y.is_finite() {
                return Err(ProbError::InvalidParameter {
                    name: "data",
                    value: y,
                });
            }
            sum += y;
        }
        let n = data.len() as f64;
        let prior_prec = 1.0 / self.prior_var;
        let data_prec = n / self.obs_var;
        let post_var = 1.0 / (prior_prec + data_prec);
        let post_mean = post_var * (prior_prec * self.prior_mean + sum / self.obs_var);
        Self::new(post_mean, post_var, self.obs_var)
    }

    /// Returns the underlying [`Normal`] distribution over $\mu$.
    pub fn posterior(&self) -> Result<Normal, ProbError> {
        Normal::new(self.prior_mean, sqrt(self.prior_var))
    }

    /// Posterior mean of $\mu$.
    #[must_use]
    pub const fn posterior_mean(&self) -> f64 {
        self.prior_mean
    }

    /// Posterior variance of $\mu$.
    #[must_use]
    pub const fn posterior_var(&self) -> f64 {
        self.prior_var
    }

    /// Equal-tailed credible interval for $\mu$ at probability `level`.
    pub fn credible_interval(&self, level: f64) -> Result<CredibleInterval, ProbError> {
        let (lo_q, hi_q) = validate_credible_level(level)?;
        let dist = self.posterior()?;
        Ok(CredibleInterval {
            lower: dist.quantile(lo_q)?,
            upper: dist.quantile(hi_q)?,
            level,
        })
    }

    /// Posterior predictive summary $\tilde{y} \sim \mathcal{N}(\mu_n, \tau_n^2 + \sigma^2)$.
    #[must_use]
    pub const fn posterior_predictive(&self) -> PosteriorPredictiveSummary {
        PosteriorPredictiveSummary {
            mean: self.prior_mean,
            variance: Some(self.prior_var + self.obs_var),
        }
    }

    /// Exact log marginal likelihood $\ln p(y_1, \dots, y_n)$ under this prior.
    pub fn log_marginal_likelihood(&self, data: &[f64]) -> Result<f64, ProbError> {
        if data.is_empty() {
            return Ok(0.0);
        }
        let n = data.len() as f64;
        let mut sum = 0.0;
        for &y in data {
            if !y.is_finite() {
                return Err(ProbError::InvalidParameter {
                    name: "data",
                    value: y,
                });
            }
            sum += y;
        }
        let y_bar = sum / n;
        let mut sse = 0.0;
        for &y in data {
            let d = y - y_bar;
            sse += d * d;
        }
        let post = self.update(data)?;
        let pred_var = n * self.prior_var + self.obs_var;
        let diff = y_bar - self.prior_mean;
        let _ = post;
        Ok(-0.5 * n * log(2.0 * PI)
            - 0.5 * (n - 1.0) * log(self.obs_var)
            - 0.5 * log(pred_var)
            - 0.5 * sse / self.obs_var
            - 0.5 * n * diff * diff / pred_var)
    }

    /// Log Bayes factor $\ln \mathrm{BF}_{10}$ comparing `self` against `null` on `data`.
    pub fn log_bayes_factor(&self, null: &Self, data: &[f64]) -> Result<f64, ProbError> {
        Ok(self.log_marginal_likelihood(data)? - null.log_marginal_likelihood(data)?)
    }
}

/// Normal-Inverse-Gamma conjugate model for unknown mean $\mu$ and unknown variance $\sigma^2$:
/// $\sigma^2 \sim \operatorname{InvGamma}(\alpha, \beta)$,
/// $\mu \mid \sigma^2 \sim \mathcal{N}(\mu_0, \sigma^2 / \kappa_0)$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NormalInverseGamma {
    mu0: f64,
    kappa0: f64,
    alpha0: f64,
    beta0: f64,
}

impl NormalInverseGamma {
    /// Constructs a validated Normal-Inverse-Gamma prior/posterior.
    pub fn new(mu0: f64, kappa0: f64, alpha0: f64, beta0: f64) -> Result<Self, ProbError> {
        if !mu0.is_finite() {
            return Err(ProbError::InvalidParameter {
                name: "mu0",
                value: mu0,
            });
        }
        for (name, val) in [("kappa0", kappa0), ("alpha0", alpha0), ("beta0", beta0)] {
            if !val.is_finite() || val <= 0.0 {
                return Err(ProbError::InvalidParameter { name, value: val });
            }
        }
        Ok(Self {
            mu0,
            kappa0,
            alpha0,
            beta0,
        })
    }

    /// Returns the conjugate posterior after observing `data`.
    pub fn update(&self, data: &[f64]) -> Result<Self, ProbError> {
        if data.is_empty() {
            return Ok(*self);
        }
        let n = data.len() as f64;
        let mut sum = 0.0;
        for &y in data {
            if !y.is_finite() {
                return Err(ProbError::InvalidParameter {
                    name: "data",
                    value: y,
                });
            }
            sum += y;
        }
        let y_bar = sum / n;
        let mut sse = 0.0;
        for &y in data {
            let d = y - y_bar;
            sse += d * d;
        }
        let kappa_n = self.kappa0 + n;
        let mu_n = (self.kappa0 * self.mu0 + sum) / kappa_n;
        let alpha_n = self.alpha0 + 0.5 * n;
        let diff = y_bar - self.mu0;
        let beta_n = self.beta0 + 0.5 * sse + 0.5 * (self.kappa0 * n / kappa_n) * diff * diff;
        Self::new(mu_n, kappa_n, alpha_n, beta_n)
    }

    /// Posterior mean of $\mu$.
    #[must_use]
    pub const fn posterior_mean(&self) -> f64 {
        self.mu0
    }

    /// Posterior mean of $\sigma^2$, defined for $\alpha > 1$.
    #[must_use]
    pub fn posterior_variance_mean(&self) -> Option<f64> {
        (self.alpha0 > 1.0).then(|| self.beta0 / (self.alpha0 - 1.0))
    }

    /// Equal-tailed marginal Student-$t$ credible interval for $\mu$ at probability `level`.
    pub fn mean_credible_interval(&self, level: f64) -> Result<CredibleInterval, ProbError> {
        let (lo_q, hi_q) = validate_credible_level(level)?;
        let dof = 2.0 * self.alpha0;
        let scale = sqrt(self.beta0 / (self.alpha0 * self.kappa0));
        let t_dist = StudentT::new(dof)?;
        Ok(CredibleInterval {
            lower: self.mu0 + scale * t_dist.quantile(lo_q)?,
            upper: self.mu0 + scale * t_dist.quantile(hi_q)?,
            level,
        })
    }

    /// Posterior predictive Student-$t$ summary for a new observation $\tilde{y}$.
    #[must_use]
    pub fn posterior_predictive(&self) -> PosteriorPredictiveSummary {
        let dof = 2.0 * self.alpha0;
        let var = (dof > 2.0).then(|| {
            let scale_sq = self.beta0 * (self.kappa0 + 1.0) / (self.alpha0 * self.kappa0);
            scale_sq * dof / (dof - 2.0)
        });
        PosteriorPredictiveSummary {
            mean: self.mu0,
            variance: var,
        }
    }

    /// Exact log marginal likelihood $\ln p(y_1, \dots, y_n)$ under this NIG prior.
    pub fn log_marginal_likelihood(&self, data: &[f64]) -> Result<f64, ProbError> {
        if data.is_empty() {
            return Ok(0.0);
        }
        let n = data.len() as f64;
        let post = self.update(data)?;
        Ok(
            ln_gamma(post.alpha0) - ln_gamma(self.alpha0) + self.alpha0 * log(self.beta0)
                - post.alpha0 * log(post.beta0)
                + 0.5 * log(self.kappa0 / post.kappa0)
                - 0.5 * n * log(2.0 * PI),
        )
    }

    /// Log Bayes factor $\ln \mathrm{BF}_{10}$ comparing `self` against `null` on `data`.
    pub fn log_bayes_factor(&self, null: &Self, data: &[f64]) -> Result<f64, ProbError> {
        Ok(self.log_marginal_likelihood(data)? - null.log_marginal_likelihood(data)?)
    }
}
