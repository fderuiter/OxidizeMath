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

fn validate_finite_chain(chain: &[f64]) -> Result<(), ProbError> {
    for &x in chain {
        if !x.is_finite() {
            return Err(ProbError::NumericalInstability {
                reason: "chain contains non-finite value",
            });
        }
    }
    Ok(())
}

fn validate_chains(chains: &[&[f64]]) -> Result<usize, ProbError> {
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
        validate_finite_chain(c)?;
    }
    Ok(len)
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

struct SplitStats {
    half: usize,
    w: f64,
    b_over_n: f64,
    var_hat: f64,
}

fn compute_split_stats(chains: &[&[f64]], len: usize) -> Result<SplitStats, ProbError> {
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
    if !w.is_finite() || !b_over_n.is_finite() {
        return Err(ProbError::NumericalInstability {
            reason: "non-finite split-chain variance statistics",
        });
    }
    let n_f = half as f64;
    let var_hat = ((n_f - 1.0) / n_f) * w + b_over_n;
    Ok(SplitStats {
        half,
        w,
        b_over_n,
        var_hat,
    })
}

fn split_r_hat_from_stats(stats: &SplitStats) -> Result<f64, ProbError> {
    if stats.w == 0.0 {
        if stats.b_over_n == 0.0 {
            return Err(ProbError::NumericalInstability {
                reason: "all split chains are constant with identical means",
            });
        }
        return Ok(f64::INFINITY);
    }
    let ratio = stats.var_hat / stats.w;
    if !ratio.is_finite() || ratio < 0.0 {
        return Err(ProbError::NumericalInstability {
            reason: "non-finite split-R-hat variance ratio",
        });
    }
    Ok(sqrt(ratio))
}

/// Computes split-$\hat{R}$ across `chains` by splitting each chain into two equal halves
/// without heap allocation.
///
/// Requires at least 1 chain with length $\ge 4$ (so each split half has length $\ge 2$).
pub fn split_r_hat(chains: &[&[f64]]) -> Result<f64, ProbError> {
    let len = validate_chains(chains)?;
    let stats = compute_split_stats(chains, len)?;
    split_r_hat_from_stats(&stats)
}

/// Estimates the Effective Sample Size (`ESS`) of a single scalar MCMC chain using Geyer's
/// initial monotone positive sequence truncation of sample autocorrelations (zero heap allocation).
pub fn effective_sample_size(chain: &[f64]) -> Result<f64, ProbError> {
    let n = chain.len();
    if n < 4 {
        return Err(ProbError::DimensionMismatch {
            expected: 4,
            actual: n,
        });
    }
    validate_finite_chain(chain)?;
    let (mean, var) = slice_mean_and_var(chain);
    if !var.is_finite() || var <= 0.0 {
        return Err(ProbError::NumericalInstability {
            reason: "chain has zero or non-finite variance",
        });
    }
    let denom = ((n - 1) as f64) * var;
    if !denom.is_finite() || denom <= 0.0 {
        return Err(ProbError::NumericalInstability {
            reason: "non-finite autocorrelation denominator",
        });
    }
    let mut pair_sum = 0.0;
    let mut prev_pair = f64::INFINITY;
    let mut m = 0_usize;
    while 2 * m + 1 < n {
        let rho_even = if m == 0 {
            1.0
        } else {
            autocorr_at_lag(chain, mean, denom, 2 * m)
        };
        let rho_odd = autocorr_at_lag(chain, mean, denom, 2 * m + 1);
        let mut pair = rho_even + rho_odd;
        if !pair.is_finite() || pair <= 0.0 {
            break;
        }
        if pair > prev_pair {
            pair = prev_pair;
        }
        prev_pair = pair;
        pair_sum += pair;
        m += 1;
    }
    let tau = (-1.0 + 2.0 * pair_sum).max(1.0);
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

fn half_autocov_at_lag(xs: &[f64], lag: usize) -> f64 {
    let n = xs.len();
    let mut sum = 0.0;
    for &x in xs {
        sum += x;
    }
    let mean = sum / (n as f64);
    let mut cov = 0.0;
    for i in 0..(n - lag) {
        cov += (xs[i] - mean) * (xs[i + lag] - mean);
    }
    cov / ((n - 1) as f64)
}

fn mean_split_autocov(chains: &[&[f64]], half: usize, lag: usize) -> f64 {
    let mut sum = 0.0;
    for &c in chains {
        sum += half_autocov_at_lag(&c[..half], lag);
        sum += half_autocov_at_lag(&c[half..2 * half], lag);
    }
    sum / ((chains.len() * 2) as f64)
}

fn pooled_split_ess(chains: &[&[f64]], stats: &SplitStats) -> Result<f64, ProbError> {
    if !stats.var_hat.is_finite() || stats.var_hat <= 0.0 {
        return Err(ProbError::NumericalInstability {
            reason: "non-finite or non-positive pooled variance estimate",
        });
    }
    let mut pair_sum = 0.0;
    let mut prev_pair = f64::INFINITY;
    let mut m = 0_usize;
    while 2 * m + 1 < stats.half {
        let rho_even = if m == 0 {
            1.0
        } else {
            let s_even = mean_split_autocov(chains, stats.half, 2 * m);
            1.0 - (stats.w - s_even) / stats.var_hat
        };
        let s_odd = mean_split_autocov(chains, stats.half, 2 * m + 1);
        let rho_odd = 1.0 - (stats.w - s_odd) / stats.var_hat;
        let mut pair = rho_even + rho_odd;
        if !pair.is_finite() || pair <= 0.0 {
            break;
        }
        if pair > prev_pair {
            pair = prev_pair;
        }
        prev_pair = pair;
        pair_sum += pair;
        m += 1;
    }
    let total_draws = (chains.len() * 2 * stats.half) as f64;
    let tau = (-1.0 + 2.0 * pair_sum).max(1.0);
    Ok((total_draws / tau).clamp(1.0, total_draws))
}

/// Computes [`ChainDiagnostics`] (split-$\hat{R}$, pooled Vehtari ESS, grand mean and std dev)
/// across `chains` with zero heap allocation.
pub fn summarize_chains(chains: &[&[f64]]) -> Result<ChainDiagnostics, ProbError> {
    let len = validate_chains(chains)?;
    let stats = compute_split_stats(chains, len)?;
    let r_hat = split_r_hat_from_stats(&stats)?;
    let ess = pooled_split_ess(chains, &stats)?;
    let total_count = chains.len() * len;
    let mut sum = 0.0;
    for &c in chains {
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
        ess,
        mean,
        std_dev,
    })
}
