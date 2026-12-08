// [cite:actuarial_mathematics]
//! Panjer $(a, b, 0)$ recursive evaluation of compound aggregate claim distributions.

use crate::error::ActuarialError;
#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use libm::{exp, pow, sqrt};

/// Claim frequency distribution in the Panjer $(a, b, 0)$ family.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FrequencyLaw {
    /// Poisson($\lambda$) with $a = 0, b = \lambda$, $p_0 = e^{-\lambda}$.
    Poisson {
        /// Expected claim count $\lambda > 0$.
        lambda: f64,
    },
    /// Negative Binomial($r, p$) with $p_k = \binom{k+r-1}{k} p^r (1-p)^k$,
    /// $a = 1 - p$, $b = (r - 1)(1 - p)$, $p_0 = p^r$.
    NegativeBinomial {
        /// Dispersion/shape parameter $r > 0$.
        r: f64,
        /// Success probability $p \in (0, 1)$.
        p: f64,
    },
    /// Geometric($1 - q$) with $a = q, b = 0$, $p_0 = 1 - q$ (used by Pollaczek-Khinchine).
    Geometric {
        /// Continuation probability $q \in (0, 1)$.
        q: f64,
    },
}

impl FrequencyLaw {
    /// Validates parameters and returns Panjer coefficients `(a, b)` and `P_N(f0)`.
    #[verified_engine::verified]
    pub fn panjer_params(&self, f0: f64) -> Result<(f64, f64, f64), ActuarialError> {
        if !f0.is_finite() || !(0.0..=1.0).contains(&f0) {
            return Err(ActuarialError::InvalidParameter {
                name: "f0",
                value: f0,
            });
        }
        match *self {
            Self::Poisson { lambda } => {
                if !lambda.is_finite() || lambda <= 0.0 {
                    return Err(ActuarialError::InvalidParameter {
                        name: "lambda",
                        value: lambda,
                    });
                }
                Ok((0.0, lambda, exp(-lambda * (1.0 - f0))))
            }
            Self::NegativeBinomial { r, p } => {
                if !r.is_finite() || r <= 0.0 {
                    return Err(ActuarialError::InvalidParameter {
                        name: "r",
                        value: r,
                    });
                }
                if !p.is_finite() || p <= 0.0 || p >= 1.0 {
                    return Err(ActuarialError::InvalidParameter {
                        name: "p",
                        value: p,
                    });
                }
                let q = 1.0 - p;
                let a = q;
                let b = (r - 1.0) * q;
                let g0 = pow(p / (1.0 - q * f0), r);
                Ok((a, b, g0))
            }
            Self::Geometric { q } => {
                if !q.is_finite() || q <= 0.0 || q >= 1.0 {
                    return Err(ActuarialError::InvalidParameter {
                        name: "q",
                        value: q,
                    });
                }
                let g0 = (1.0 - q) / (1.0 - q * f0);
                Ok((q, 0.0, g0))
            }
        }
    }
}

/// Summary moments and tail mass computed from a Panjer aggregate claim distribution.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PanjerSummary {
    /// Total probability mass captured on the truncated lattice $\sum_{k=0}^{K} g_k$.
    pub captured_mass: f64,
    /// Uncaptured right-tail probability mass $1 - \sum_{k=0}^{K} g_k$.
    pub tail_mass: f64,
    /// Truncated mean $\sum_{k=0}^{K} (k \cdot h) g_k$.
    pub mean: f64,
    /// Truncated standard deviation.
    pub std_dev: f64,
}

/// Evaluates the Panjer $(a, b, 0)$ aggregate claim PMF $g_0, \dots, g_K$ into caller-supplied
/// `out` with zero heap allocations.
///
/// $$g_0 = P_N(f_0), \qquad
/// g_k = \frac{1}{1 - a f_0} \sum_{j=1}^{\min(k, m)} \left(a + \frac{b j}{k}\right) f_j g_{k-j}$$
///
/// Reference: Panjer (1981), *ASTIN Bulletin* 12(1), DOI: `10.1017/S0515036100006796`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Validates non-negative finite severity probabilities and checks $1 - a f_0 > 0$ before
/// executing the $O(K \cdot \min(K, m))$ recursion in-place.
///
/// # Domain of Validity
/// Requires non-empty `severity_pmf` with entries in $[0, 1]$ summing to $\le 1 + 10^{-9}$,
/// valid [`FrequencyLaw`], and `out.len() >= 1`.
#[verified_engine::verified]
pub fn panjer_recursion_into(
    freq: FrequencyLaw,
    severity_pmf: &[f64],
    out: &mut [f64],
) -> Result<(), ActuarialError> {
    if severity_pmf.is_empty() || out.is_empty() {
        return Err(ActuarialError::DimensionMismatch {
            expected: 1,
            actual: severity_pmf.len().min(out.len()),
        });
    }
    let mut sev_sum = 0.0;
    for &fj in severity_pmf {
        if !fj.is_finite() || !(0.0..=1.0).contains(&fj) {
            return Err(ActuarialError::InvalidParameter {
                name: "severity_pmf",
                value: fj,
            });
        }
        sev_sum += fj;
    }
    if sev_sum > 1.0 + 1e-9 {
        return Err(ActuarialError::InvalidParameter {
            name: "severity_pmf_sum",
            value: sev_sum,
        });
    }
    let f0 = severity_pmf[0];
    let (a, b, g0) = freq.panjer_params(f0)?;
    let denom = 1.0 - a * f0;
    if denom <= 1e-15 {
        return Err(ActuarialError::NumericalInstability {
            reason: "Panjer denominator 1 - a*f0 is non-positive",
        });
    }
    out[0] = g0;
    let max_j = severity_pmf.len() - 1;
    for k in 1..out.len() {
        let limit = k.min(max_j);
        let mut acc = 0.0;
        let k_f = k as f64;
        for j in 1..=limit {
            let weight = a + b * (j as f64) / k_f;
            acc += weight * severity_pmf[j] * out[k - j];
        }
        out[k] = (acc / denom).max(0.0);
    }
    Ok(())
}

/// Allocates and evaluates the Panjer $(a, b, 0)$ aggregate claim PMF up to lattice index `max_k`.
///
/// $$g_k = \frac{1}{1 - a f_0} \sum_{j=1}^{\min(k, m)} \left(a + \frac{b j}{k}\right) f_j g_{k-j}$$
///
/// Reference: Panjer (1981), DOI: `10.1017/S0515036100006796`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Delegates to [`panjer_recursion_into`].
///
/// # Domain of Validity
/// Same parameter bounds as [`panjer_recursion_into`].
#[cfg(feature = "alloc")]
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn panjer_recursion(
    freq: FrequencyLaw,
    severity_pmf: &[f64],
    max_k: usize,
) -> Result<Vec<f64>, ActuarialError> {
    let mut out = vec![0.0; max_k.saturating_add(1)];
    panjer_recursion_into(freq, severity_pmf, &mut out)?;
    Ok(out)
}

/// Computes captured probability mass, mean, and standard deviation of a lattice PMF with step `step`.
///
/// $$\mu_S = \sum_{k=0}^{K} (k h) g_k, \qquad \sigma_S = \sqrt{\sum_{k=0}^{K} (k h - \mu_S)^2 g_k}$$
///
/// Reference: Panjer (1981), DOI: `10.1017/S0515036100006796`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Clamps non-negative variance and tail mass to guard against floating-point cancellation.
///
/// # Domain of Validity
/// Requires finite `step > 0` and non-empty `pmf`.
#[verified_engine::verified]
pub fn panjer_summary(pmf: &[f64], step: f64) -> Result<PanjerSummary, ActuarialError> {
    if !step.is_finite() || step <= 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "step",
            value: step,
        });
    }
    let mut mass = 0.0;
    let mut mean = 0.0;
    for (k, &gk) in pmf.iter().enumerate() {
        let x = (k as f64) * step;
        mass += gk;
        mean += x * gk;
    }
    let mut var = 0.0;
    for (k, &gk) in pmf.iter().enumerate() {
        let diff = (k as f64) * step - mean;
        var += diff * diff * gk;
    }
    Ok(PanjerSummary {
        captured_mass: mass.clamp(0.0, 1.0),
        tail_mass: (1.0 - mass).max(0.0),
        mean,
        std_dev: sqrt(var.max(0.0)),
    })
}
