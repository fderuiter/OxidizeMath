// [cite:actuarial_mathematics]
//! Nonparametric Kaplan-Meier survival estimation with Greenwood variance and standard errors.

use crate::error::ActuarialError;
#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use libm::sqrt;

/// Single right-censored survival observation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SurvivalObservation {
    /// Non-negative event or censoring time $t_i \ge 0$.
    pub time: f64,
    /// `true` if the failure/death event occurred; `false` if right-censored.
    pub event_occurred: bool,
}

/// Kaplan-Meier survival estimate augmented with Greenwood variance and 95% confidence bounds.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GreenwoodPoint {
    /// Event or censoring time $t$.
    pub time: f64,
    /// Kaplan-Meier product-limit survival probability $\hat{S}(t)$.
    pub survival: f64,
    /// Greenwood variance $\widehat{\mathrm{Var}}(\hat{S}(t))$.
    pub greenwood_variance: f64,
    /// Greenwood standard error $\sqrt{\widehat{\mathrm{Var}}(\hat{S}(t))}$.
    pub greenwood_se: f64,
    /// Clamped 95% normal confidence interval lower bound.
    pub ci_lower_95: f64,
    /// Clamped 95% normal confidence interval upper bound.
    pub ci_upper_95: f64,
    /// Number of subjects at risk just prior to time $t$.
    pub n_at_risk: usize,
    /// Number of observed events at time $t$.
    pub n_events: usize,
    /// Number of censored subjects at time $t$.
    pub n_censored: usize,
}

/// Computes Kaplan-Meier survival probabilities and Greenwood standard errors into caller-supplied
/// buffers with zero dynamic heap allocations.
///
/// $$\hat{S}(t) = \prod_{t_i \le t}\!\left(1 - \frac{d_i}{n_i}\right), \qquad
/// \widehat{\mathrm{Var}}(\hat{S}(t)) = \hat{S}(t)^2 \sum_{t_i \le t} \frac{d_i}{n_i (n_i - d_i)}$$
///
/// Reference: Greenwood (1926); Kaplan & Meier (1958), DOI: `10.1080/01621459.1958.10501452`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Handles tied event times, right-censoring, and terminal $d_i = n_i$ transitions (where
/// $\hat{S}(t) = 0$ and Greenwood variance cleanly collapses to `0.0` without $0/0$ `NaN`).
///
/// # Domain of Validity
/// Requires non-empty `observations` with finite non-negative times and scratch/output lengths
/// at least `observations.len()`.
#[verified_engine::verified]
pub fn greenwood_survival_into(
    observations: &[SurvivalObservation],
    sorted_scratch: &mut [SurvivalObservation],
    out: &mut [GreenwoodPoint],
) -> Result<usize, ActuarialError> {
    let n = observations.len();
    if n == 0 {
        return Err(ActuarialError::DimensionMismatch {
            expected: 1,
            actual: 0,
        });
    }
    if sorted_scratch.len() < n || out.len() < n {
        return Err(ActuarialError::InsufficientScratch {
            required: n,
            actual: sorted_scratch.len().min(out.len()),
        });
    }
    for (dst, src) in sorted_scratch.iter_mut().take(n).zip(observations.iter()) {
        if !src.time.is_finite() || src.time < 0.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "time",
                value: src.time,
            });
        }
        *dst = *src;
    }
    insertion_sort_obs(&mut sorted_scratch[..n]);
    Ok(accumulate_greenwood(&sorted_scratch[..n], out))
}

#[verified_engine::verified]
fn insertion_sort_obs(slice: &mut [SurvivalObservation]) {
    for i in 1..slice.len() {
        let key = slice[i];
        let mut j = i;
        while j > 0 && slice[j - 1].time > key.time {
            slice[j] = slice[j - 1];
            j -= 1;
        }
        slice[j] = key;
    }
}

#[verified_engine::verified]
fn accumulate_greenwood(sorted: &[SurvivalObservation], out: &mut [GreenwoodPoint]) -> usize {
    const Z_95: f64 = 1.959_963_984_540_054;
    let mut survival = 1.0;
    let mut greenwood_sum = 0.0;
    let mut n_at_risk = sorted.len();
    let mut idx = 0;
    let mut written = 0;

    while idx < sorted.len() {
        let t = sorted[idx].time;
        let mut d = 0usize;
        let mut c = 0usize;
        while idx < sorted.len() && (sorted[idx].time - t).abs() <= 1e-12 {
            if sorted[idx].event_occurred {
                d += 1;
            } else {
                c += 1;
            }
            idx += 1;
        }
        if d > 0 {
            survival *= 1.0 - (d as f64) / (n_at_risk as f64);
            if n_at_risk > d {
                greenwood_sum += (d as f64) / ((n_at_risk as f64) * ((n_at_risk - d) as f64));
            }
        }
        let variance = if survival <= 0.0 {
            0.0
        } else {
            survival * survival * greenwood_sum
        };
        let se = sqrt(variance.max(0.0));
        out[written] = GreenwoodPoint {
            time: t,
            survival: survival.clamp(0.0, 1.0),
            greenwood_variance: variance,
            greenwood_se: se,
            ci_lower_95: (survival - Z_95 * se).clamp(0.0, 1.0),
            ci_upper_95: (survival + Z_95 * se).clamp(0.0, 1.0),
            n_at_risk,
            n_events: d,
            n_censored: c,
        };
        written += 1;
        n_at_risk -= d + c;
    }
    written
}

/// Allocates and computes the Kaplan-Meier curve with Greenwood standard errors.
///
/// $$\widehat{\mathrm{SE}}(\hat{S}(t)) = \hat{S}(t) \sqrt{\sum_{t_i \le t} \frac{d_i}{n_i (n_i - d_i)}}$$
///
/// Reference: Greenwood (1926); Kaplan & Meier (1958), DOI: `10.1080/01621459.1958.10501452`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Delegates to [`greenwood_survival_into`].
///
/// # Domain of Validity
/// Requires non-empty observations with finite non-negative times.
#[cfg(feature = "alloc")]
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn greenwood_survival(
    observations: &[SurvivalObservation],
) -> Result<Vec<GreenwoodPoint>, ActuarialError> {
    let n = observations.len();
    let mut scratch = vec![SurvivalObservation::default(); n];
    let mut out = vec![GreenwoodPoint::default(); n];
    let written = greenwood_survival_into(observations, &mut scratch, &mut out)?;
    out.truncate(written);
    Ok(out)
}
