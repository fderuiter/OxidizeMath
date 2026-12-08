// [cite:actuarial_mathematics]
//! Bühlmann and Bühlmann-Straub empirical Bayes credibility estimators.

use crate::error::ActuarialError;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

/// Observed loss ratios and exposure weights for a single risk class in Bühlmann-Straub.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct CredibilityClass<'a> {
    /// Observed loss rates $X_{i,j}$ across periods $j = 1, \dots, n_i$.
    pub observations: &'a [f64],
    /// Positive exposure weights $w_{i,j} > 0$ matching `observations`.
    pub weights: &'a [f64],
}

/// Fitted Bühlmann-Straub empirical Bayes credibility parameters and shrunk class rates.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BuhlmannStraubResult {
    /// Collective grand mean $\hat{\mu}$.
    pub collective_mean: f64,
    /// Expected Process Variance (`EPV`) $\hat{v}$.
    pub epv: f64,
    /// Variance of Hypothetical Means (`VHM`) $\hat{a}$.
    pub vhm: f64,
    /// Bühlmann credibility parameter $k = \hat{v} / \hat{a}$.
    pub k: f64,
    /// Exposure-weighted raw means $\bar{X}_i$ per risk class.
    pub class_means: Vec<f64>,
    /// Total exposure $w_{i\cdot}$ per risk class.
    pub class_weights: Vec<f64>,
    /// Credibility weights $Z_i = w_{i\cdot} / (w_{i\cdot} + k)$ per risk class.
    pub credibility_factors: Vec<f64>,
    /// Credibility-weighted premiums $P_i^c = Z_i \bar{X}_i + (1 - Z_i) \hat{\mu}$.
    pub credibility_rates: Vec<f64>,
}

/// Computes single-cell Bühlmann credibility factor $Z = w / (w + k)$ and shrunk rate
/// $P^c = Z \bar{y} + (1 - Z) \mu$.
///
/// $$Z = \frac{w}{w + k}, \qquad P^c = Z \bar{y} + (1 - Z) \mu$$
///
/// Reference: Bühlmann & Straub (1970); Klugman, Panjer & Willmot (2019), DOI: `10.1002/9781119523789`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Exact closed-form shrinkage; $Z \to 0$ as $k \to \infty$ (full collective pooling) and
/// $Z \to 1$ as $w \to \infty$ (full cell credibility).
///
/// # Domain of Validity
/// Requires finite `exposure >= 0`, `k >= 0` (not both zero), and finite `cell_mean` and `collective_mean`.
#[verified_engine::verified]
pub fn buhlmann_rate(
    cell_mean: f64,
    collective_mean: f64,
    exposure: f64,
    k: f64,
) -> Result<(f64, f64), ActuarialError> {
    if !cell_mean.is_finite() {
        return Err(ActuarialError::InvalidParameter {
            name: "cell_mean",
            value: cell_mean,
        });
    }
    if !collective_mean.is_finite() {
        return Err(ActuarialError::InvalidParameter {
            name: "collective_mean",
            value: collective_mean,
        });
    }
    if !exposure.is_finite() || exposure < 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "exposure",
            value: exposure,
        });
    }
    if !k.is_finite() || k < 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "k",
            value: k,
        });
    }
    let denom = exposure + k;
    let z = if denom <= 0.0 { 0.0 } else { exposure / denom };
    let rate = z * cell_mean + (1.0 - z) * collective_mean;
    Ok((z, rate))
}

/// Fits non-parametric Bühlmann-Straub empirical Bayes structural parameters ($\hat{\mu}, \hat{v}, \hat{a}, k$)
/// and shrunk class credibility rates across heterogeneous risk classes.
///
/// $$\hat{v} = \frac{\sum_{i=1}^r \sum_{j=1}^{n_i} w_{ij}(X_{ij} - \bar{X}_i)^2}{\sum_{i=1}^r (n_i - 1)}, \qquad
/// Z_i = \frac{w_{i\cdot}}{w_{i\cdot} + \hat{v}/\hat{a}}$$
///
/// Reference: Bühlmann & Straub (1970); Klugman, Panjer & Willmot (2019), DOI: `10.1002/9781119523789`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Truncates negative empirical $\hat{a}$ estimates to `0.0` (yielding full collective shrinkage
/// $Z_i = 0$ when between-class variance is indistinguishable from process noise).
///
/// # Domain of Validity
/// Requires at least 2 classes, at least one class with $\ge 2$ periods, and strictly positive finite weights.
#[cfg(feature = "alloc")]
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn buhlmann_straub_credibility(
    classes: &[CredibilityClass<'_>],
) -> Result<BuhlmannStraubResult, ActuarialError> {
    let r = classes.len();
    if r < 2 {
        return Err(ActuarialError::DimensionMismatch {
            expected: 2,
            actual: r,
        });
    }
    let mut class_weights = Vec::with_capacity(r);
    let mut class_means = Vec::with_capacity(r);
    let mut total_w = 0.0;
    let mut total_wx = 0.0;
    let mut df_within = 0usize;

    for cls in classes {
        if cls.observations.is_empty() || cls.observations.len() != cls.weights.len() {
            return Err(ActuarialError::DimensionMismatch {
                expected: cls.observations.len().max(1),
                actual: cls.weights.len(),
            });
        }
        let mut wi = 0.0;
        let mut wxi = 0.0;
        for (&x, &w) in cls.observations.iter().zip(cls.weights.iter()) {
            if !x.is_finite() {
                return Err(ActuarialError::InvalidParameter {
                    name: "observation",
                    value: x,
                });
            }
            if !w.is_finite() || w <= 0.0 {
                return Err(ActuarialError::InvalidParameter {
                    name: "weight",
                    value: w,
                });
            }
            wi += w;
            wxi += w * x;
        }
        class_weights.push(wi);
        class_means.push(wxi / wi);
        total_w += wi;
        total_wx += wxi;
        df_within += cls.observations.len().saturating_sub(1);
    }
    if df_within == 0 {
        return Err(ActuarialError::DimensionMismatch {
            expected: 2,
            actual: 1,
        });
    }
    let mu = total_wx / total_w;
    let (epv, vhm) = estimate_structural_variances(
        classes,
        &class_weights,
        &class_means,
        total_w,
        mu,
        df_within,
    );
    let k = if vhm <= 1e-15 {
        f64::INFINITY
    } else {
        epv / vhm
    };
    let mut credibility_factors = Vec::with_capacity(r);
    let mut credibility_rates = Vec::with_capacity(r);
    for i in 0..r {
        let z = if k.is_infinite() {
            0.0
        } else {
            class_weights[i] / (class_weights[i] + k)
        };
        credibility_factors.push(z);
        credibility_rates.push(z * class_means[i] + (1.0 - z) * mu);
    }
    Ok(BuhlmannStraubResult {
        collective_mean: mu,
        epv,
        vhm,
        k,
        class_means,
        class_weights,
        credibility_factors,
        credibility_rates,
    })
}

#[verified_engine::verified]
fn estimate_structural_variances(
    classes: &[CredibilityClass<'_>],
    class_weights: &[f64],
    class_means: &[f64],
    total_w: f64,
    mu: f64,
    df_within: usize,
) -> (f64, f64) {
    let mut ss_within = 0.0;
    let mut ss_between = 0.0;
    let mut sum_w_sq = 0.0;
    for (i, cls) in classes.iter().enumerate() {
        let xbar_i = class_means[i];
        for (&x, &w) in cls.observations.iter().zip(cls.weights.iter()) {
            let d = x - xbar_i;
            ss_within += w * d * d;
        }
        let wi = class_weights[i];
        let db = xbar_i - mu;
        ss_between += wi * db * db;
        sum_w_sq += wi * wi;
    }
    let epv = (ss_within / (df_within as f64)).max(0.0);
    let r_f = classes.len() as f64;
    let c_norm = total_w - sum_w_sq / total_w;
    let vhm = if c_norm > 1e-15 {
        ((ss_between - (r_f - 1.0) * epv) / c_norm).max(0.0)
    } else {
        0.0
    };
    (epv, vhm)
}
