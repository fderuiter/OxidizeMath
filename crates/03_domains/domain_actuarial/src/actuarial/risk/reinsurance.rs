// [cite:actuarial_mathematics]
//! Excess-of-loss (`XL`) and aggregate stop-loss reinsurance treaty pricing.

use crate::error::ActuarialError;

/// Pricing summary for an excess-of-loss (`XL`) or aggregate stop-loss reinsurance layer.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReinsuranceLayerResult {
    /// Attachment point / retention $R \ge 0$.
    pub retention: f64,
    /// Layer limit $L > 0$ (`f64::INFINITY` for unlimited stop-loss).
    pub limit: f64,
    /// Expected ceded loss $\mathbb{E}[\min(\max(S - R, 0), L)]$.
    pub expected_ceded_loss: f64,
    /// Probability that the layer attaches $P(S > R)$.
    pub attachment_probability: f64,
    /// Probability that the layer exhausts $P(S \ge R + L)$.
    pub exhaustion_probability: f64,
    /// Rate on Line ($\text{ROL} = \text{expected ceded loss} / L$, or `0.0` if unlimited).
    pub rate_on_line: f64,
}

/// Evaluates expected ceded loss, attachment/exhaustion probabilities, and Rate on Line for an
/// excess-of-loss (`XL`) layer `$L \text{ xs } R$` over a discretized lattice PMF with step `step`.
///
/// $$\mathbb{E}\left[\min\!\left((X - R)_+, L\right)\right] = \sum_{k=0}^{K} \min\!\left(\max(k h - R, 0), L\right) g_k$$
///
/// Reference: Klugman, Panjer & Willmot (2019), *Loss Models*, DOI: `10.1002/9781119523789`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Single-pass $O(K)$ summation with zero heap allocations; any uncaptured right-tail mass
/// $1 - \sum g_k$ is conservatively valued at full layer exhaustion $L$.
///
/// # Domain of Validity
/// Requires finite `step > 0`, `retention >= 0`, `limit > 0`, and non-empty `pmf`.
#[verified_engine::verified]
pub fn xl_layer_expected_loss(
    pmf: &[f64],
    step: f64,
    retention: f64,
    limit: f64,
) -> Result<ReinsuranceLayerResult, ActuarialError> {
    if pmf.is_empty() {
        return Err(ActuarialError::DimensionMismatch {
            expected: 1,
            actual: 0,
        });
    }
    if !step.is_finite() || step <= 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "step",
            value: step,
        });
    }
    if !retention.is_finite() || retention < 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "retention",
            value: retention,
        });
    }
    if !limit.is_finite() || limit <= 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "limit",
            value: limit,
        });
    }
    let exhaust = retention + limit;
    let mut mass = 0.0;
    let mut ceded = 0.0;
    let mut p_attach = 0.0;
    let mut p_exhaust = 0.0;
    for (k, &gk) in pmf.iter().enumerate() {
        let x = (k as f64) * step;
        mass += gk;
        if x > retention {
            p_attach += gk;
            let pay = (x - retention).min(limit);
            ceded += pay * gk;
        }
        if x >= exhaust {
            p_exhaust += gk;
        }
    }
    let tail = (1.0 - mass).max(0.0);
    ceded += tail * limit;
    p_attach = (p_attach + tail).clamp(0.0, 1.0);
    p_exhaust = (p_exhaust + tail).clamp(0.0, 1.0);
    Ok(ReinsuranceLayerResult {
        retention,
        limit,
        expected_ceded_loss: ceded,
        attachment_probability: p_attach,
        exhaustion_probability: p_exhaust,
        rate_on_line: ceded / limit,
    })
}

/// Evaluates the unlimited aggregate stop-loss net premium $\mathbb{E}[(S - d)_+]$ from a
/// discretized aggregate claim PMF `pmf` with lattice step `step` and exact aggregate mean
/// `exact_mean`.
///
/// $$\mathbb{E}[(S - d)_+] = \mathbb{E}\[S\] - d + \sum_{k : k h < d} (d - k h) g_k$$
///
/// Reference: Klugman, Panjer & Willmot (2019), DOI: `10.1002/9781119523789`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Uses the exact stop-loss identity $\mathbb{E}[(S - d)_+] = \mathbb{E}\[S\] - \mathbb{E}[\min(S, d)]$,
/// which avoids truncation bias from the uncaptured right tail of `pmf`.
///
/// # Domain of Validity
/// Requires finite `step > 0`, `retention >= 0`, `exact_mean >= 0`, and non-empty `pmf`.
#[verified_engine::verified]
pub fn stop_loss_net_premium(
    pmf: &[f64],
    step: f64,
    retention: f64,
    exact_mean: f64,
) -> Result<ReinsuranceLayerResult, ActuarialError> {
    if pmf.is_empty() {
        return Err(ActuarialError::DimensionMismatch {
            expected: 1,
            actual: 0,
        });
    }
    if !step.is_finite() || step <= 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "step",
            value: step,
        });
    }
    if !retention.is_finite() || retention < 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "retention",
            value: retention,
        });
    }
    if !exact_mean.is_finite() || exact_mean < 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "exact_mean",
            value: exact_mean,
        });
    }
    let mut below_cdf = 0.0;
    let mut shortfall_sum = 0.0;
    for (k, &gk) in pmf.iter().enumerate() {
        let x = (k as f64) * step;
        if x <= retention {
            below_cdf += gk;
            shortfall_sum += (retention - x) * gk;
        }
    }
    let expected_ceded = (exact_mean - retention + shortfall_sum).max(0.0);
    Ok(ReinsuranceLayerResult {
        retention,
        limit: f64::INFINITY,
        expected_ceded_loss: expected_ceded,
        attachment_probability: (1.0 - below_cdf).clamp(0.0, 1.0),
        exhaustion_probability: 0.0,
        rate_on_line: 0.0,
    })
}
