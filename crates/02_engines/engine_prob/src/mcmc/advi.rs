// [cite:engine_prob]
//! Zero-allocation `#![no_std]` Mean-Field Automatic Differentiation Variational Inference
//! (`ADVI`) optimizing the Gaussian ELBO via reparameterization gradients.

use crate::error::ProbError;
use crate::mcmc::hmc::LogDensityGrad;
use core::f64::consts::{E, PI};
use libm::{exp, log, sqrt};
use math_commons::math_kernel::types::sample_standard_normal;
use math_rng::OxidizeRng;

/// Configuration for [`mean_field_advi_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdviConfig {
    /// Base RMSProp learning rate $\eta > 0$.
    pub learning_rate: f64,
    /// Number of stochastic optimization steps.
    pub iterations: usize,
    /// Monte Carlo gradient draws per iteration ($\ge 1$).
    pub mc_samples: usize,
    /// Deterministic seed for [`OxidizeRng`].
    pub seed: u64,
}

impl Default for AdviConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.05,
            iterations: 400,
            mc_samples: 4,
            seed: 42,
        }
    }
}

/// Summary metrics returned by [`mean_field_advi_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdviReport {
    /// Final Monte Carlo ELBO estimate.
    pub final_elbo: f64,
    /// Number of optimization iterations completed.
    pub iterations: usize,
}

/// Minimum `f64` scratch buffer length required by [`mean_field_advi_into`] (`7 * dim`).
#[must_use]
pub const fn advi_scratch_len(dim: usize) -> usize {
    7 * dim
}

/// Fits a mean-field Gaussian variational approximation $q(\theta) = \prod_i \mathcal{N}(\mu_i, e^{2\omega_i})$
/// by maximizing the ELBO using reparameterization gradients and RMSProp updates.
///
/// Writes optimized means into `mu_out` and log-standard-deviations into `log_std_out`
/// with **zero** heap allocation using `scratch` (length `>= 7 * dim`).
pub fn mean_field_advi_into<M: LogDensityGrad>(
    model: &M,
    config: AdviConfig,
    mu_out: &mut [f64],
    log_std_out: &mut [f64],
    scratch: &mut [f64],
) -> Result<AdviReport, ProbError> {
    let dim = mu_out.len();
    validate_advi_args(config, dim, log_std_out.len(), scratch.len())?;

    let (eps_buf, rest) = scratch.split_at_mut(dim);
    let (theta_buf, rest) = rest.split_at_mut(dim);
    let (grad_theta, rest) = rest.split_at_mut(dim);
    let (grad_mu, rest) = rest.split_at_mut(dim);
    let (grad_omega, rest) = rest.split_at_mut(dim);
    let (acc_mu, acc_omega) = rest.split_at_mut(dim);
    let acc_omega = &mut acc_omega[..dim];
    acc_mu.fill(0.0);
    acc_omega.fill(0.0);

    let mut rng = OxidizeRng::new(config.seed);
    let inv_mc = 1.0 / (config.mc_samples as f64);
    let entropy_const = 0.5 * log(2.0 * PI * E);
    let mut last_elbo = f64::NEG_INFINITY;

    for _ in 0..config.iterations {
        grad_mu.fill(0.0);
        grad_omega.fill(0.0);
        let mut lp_sum = 0.0;
        for _ in 0..config.mc_samples {
            for i in 0..dim {
                let eps = sample_standard_normal::<f64, _>(&mut rng);
                eps_buf[i] = eps;
                theta_buf[i] = mu_out[i] + exp(log_std_out[i]) * eps;
            }
            let lp = model.log_density_and_grad(theta_buf, grad_theta)?;
            if !lp.is_finite() {
                return Err(ProbError::NumericalInstability {
                    reason: "non-finite log-density during ADVI",
                });
            }
            lp_sum += lp;
            for i in 0..dim {
                let sigma = exp(log_std_out[i]);
                grad_mu[i] += grad_theta[i];
                grad_omega[i] += grad_theta[i] * eps_buf[i] * sigma;
            }
        }
        let mut entropy = 0.0;
        for i in 0..dim {
            let g_m = grad_mu[i] * inv_mc;
            let g_w = grad_omega[i] * inv_mc + 1.0;
            acc_mu[i] = 0.9 * acc_mu[i] + 0.1 * g_m * g_m;
            acc_omega[i] = 0.9 * acc_omega[i] + 0.1 * g_w * g_w;
            mu_out[i] += config.learning_rate * g_m / (sqrt(acc_mu[i]) + 1e-6);
            log_std_out[i] = (log_std_out[i]
                + config.learning_rate * g_w / (sqrt(acc_omega[i]) + 1e-6))
                .clamp(-10.0, 10.0);
            entropy += entropy_const + log_std_out[i];
        }
        last_elbo = lp_sum * inv_mc + entropy;
    }

    Ok(AdviReport {
        final_elbo: last_elbo,
        iterations: config.iterations,
    })
}

fn validate_advi_args(
    config: AdviConfig,
    dim: usize,
    log_std_len: usize,
    scratch_len: usize,
) -> Result<(), ProbError> {
    if !config.learning_rate.is_finite() || config.learning_rate <= 0.0 {
        return Err(ProbError::InvalidParameter {
            name: "learning_rate",
            value: config.learning_rate,
        });
    }
    if config.mc_samples == 0 {
        return Err(ProbError::InvalidParameter {
            name: "mc_samples",
            value: 0.0,
        });
    }
    if dim == 0 || log_std_len != dim {
        return Err(ProbError::DimensionMismatch {
            expected: dim.max(1),
            actual: log_std_len,
        });
    }
    if scratch_len < advi_scratch_len(dim) {
        return Err(ProbError::InsufficientScratch {
            required: advi_scratch_len(dim),
            available: scratch_len,
        });
    }
    Ok(())
}
