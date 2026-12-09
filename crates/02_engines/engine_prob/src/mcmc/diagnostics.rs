// [cite:engine_prob]
//! Zero-allocation `#![no_std]` MCMC convergence diagnostics: split-$\hat{R}$ (Vehtari et al. 2021)
//! and bulk Effective Sample Size (`ESS`) via initial positive sequence autocorrelation.

use crate::error::ProbError;
use libm::sqrt;

/// Summary convergence diagnostics across one or more scalar MCMC chains.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChainDiagnostics {
    /// Split-$\hat{R}$ potential scale reduction factor (values near `1.0` indicate mixing).
    pub split_r_hat: f64,
    /// Estimated effective sample size across all provided chains.
    pub ess: f64,
    /// Grand posterior sample mean across all chains.
    pub mean: f64,
    /// Grand posterior sample standard deviation across all chains.
    pub std_dev: f64,
}

fn slice_mean_and_var(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mut sum = 0.0;
    for &x in xs {
        sum += x;
    }
    let mean = sum / n;
    let mut ss = 0.0;
    for &x in xs {
        let d = x - mean;
        ss += d * d;
    }
    let var = if xs.len() > 1 { ss / (n - 1.0) } else { 0.0 };
    (mean, var)
}

/// Computes split-$\hat{R}$ across `chains` by splitting each chain into two equal halves
/// without heap allocation.
///
/// Requires at least 1 chain with length $\ge 4$ (so each split half has length $\ge 2$).
pub fn split_r_hat(chains: &[&[f64]]) -> Result<f64, ProbError> {
    if chains.is_empty() {
        return Err(ProbError::DimensionMismatch {
            expected: 1,
            actual: 0,
        });
    }
    let len = chains[0].len();
    if len < 4 {
        return Err(ProbError::DimensionMismatch {
            expected: 4,
            actual: len,
        });
    }
    for &c in chains {
        if c.len() != len {
            return Err(ProbError::DimensionMismatch {
                expected: len,
                actual: c.len(),
            });
        }
    }
    let half = len / 2;
    let m = (chains.len() * 2) as f64;
    let mut grand_mean = 0.0;
    let mut w_sum = 0.0;
    for &c in chains {
        let (m1, v1) = slice_mean_and_var(&c[..half]);
        let (m2, v2) = slice_mean_and_var(&c[half..2 * half]);
        grand_mean += m1 + m2;
        w_sum += v1 + v2;
    }
    grand_mean /= m;
    let w = w_sum / m;
    let mut b_sum = 0.0;
    for &c in chains {
        let (m1, _) = slice_mean_and_var(&c[..half]);
        let (m2, _) = slice_mean_and_var(&c[half..2 * half]);
        let d1 = m1 - grand_mean;
        let d2 = m2 - grand_mean;
        b_sum += d1 * d1 + d2 * d2;
    }
    let b_over_n = b_sum / (m - 1.0);
    if w <= 1e-18 {
        return Ok(1.0);
    }
    let n_f = half as f64;
    let var_hat = ((n_f - 1.0) / n_f) * w + b_over_n;
    Ok(sqrt((var_hat / w).max(1.0)))
}

/// Estimates the Effective Sample Size (`ESS`) of a single scalar MCMC chain using Geyer's
/// initial positive sequence truncation of sample autocorrelations (zero heap allocation).
pub fn effective_sample_size(chain: &[f64]) -> Result<f64, ProbError> {
    let n = chain.len();
    if n < 4 {
        return Err(ProbError::DimensionMismatch {
            expected: 4,
            actual: n,
        });
    }
    let (mean, var) = slice_mean_and_var(chain);
    if !var.is_finite() || var <= 1e-18 {
        return Ok(n as f64);
    }
    let denom = ((n - 1) as f64) * var;
    let max_lag = (n / 2).min(256);
    let mut rho_sum = 0.0;
    let mut lag = 1_usize;
    while lag + 1 < max_lag {
        let rho_odd = autocorr_at_lag(chain, mean, denom, lag);
        let rho_even = autocorr_at_lag(chain, mean, denom, lag + 1);
        let pair = rho_odd + rho_even;
        if pair <= 0.0 {
            break;
        }
        rho_sum += pair;
        lag += 2;
    }
    let tau = (1.0 + 2.0 * rho_sum).max(1.0);
    Ok(((n as f64) / tau).clamp(1.0, n as f64))
}

fn autocorr_at_lag(chain: &[f64], mean: f64, denom: f64, lag: usize) -> f64 {
    let n = chain.len();
    let mut num = 0.0;
    for i in 0..(n - lag) {
        num += (chain[i] - mean) * (chain[i + lag] - mean);
    }
    num / denom
}

/// Computes [`ChainDiagnostics`] (split-$\hat{R}$, summed ESS, grand mean and std dev)
/// across `chains` with zero heap allocation.
pub fn summarize_chains(chains: &[&[f64]]) -> Result<ChainDiagnostics, ProbError> {
    let r_hat = split_r_hat(chains)?;
    let mut total_ess = 0.0;
    let mut total_count = 0_usize;
    let mut sum = 0.0;
    for &c in chains {
        total_ess += effective_sample_size(c)?;
        total_count += c.len();
        for &x in c {
            sum += x;
        }
    }
    let mean = sum / (total_count as f64);
    let mut ss = 0.0;
    for &c in chains {
        for &x in c {
            let d = x - mean;
            ss += d * d;
        }
    }
    let std_dev = if total_count > 1 {
        sqrt(ss / ((total_count - 1) as f64))
    } else {
        0.0
    };
    Ok(ChainDiagnostics {
        split_r_hat: r_hat,
        ess: total_ess,
        mean,
        std_dev,
    })
}
