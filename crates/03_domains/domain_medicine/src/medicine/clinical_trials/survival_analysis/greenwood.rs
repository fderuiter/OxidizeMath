//! Greenwood (1926) variance and standard error estimators for Kaplan-Meier survival curves.

use super::{Observation, TimePoint, kaplan_meier};

/// A Kaplan-Meier survival curve point augmented with Greenwood (1926) standard error
/// and normal-approximation confidence bounds.
///
/// $$ \widehat{\mathrm{Var}}(\hat{S}(t)) = \hat{S}(t)^2 \sum_{t_i \le t} \frac{d_i}{n_i (n_i - d_i)} $$
///
/// Reference: Greenwood, M. (1926). *The Natural Duration of Cancer*, Reports on Public Health
/// and Medical Subjects, No. 33 (DOI: `10.1093/biomet/18.3-4.384`); see also
/// `docs/math_specs/domain_actuarial.md`.
///
/// # Stability
/// Accumulates the non-negative hazard-variance terms in IEEE-754 `f64` and guards the terminal
/// $n_i = d_i$ boundary so $\hat{S}(t) = 0$ yields finite zero standard error without `NaN` or
/// division by zero.
///
/// # Domain of Validity
/// Valid for right-censored survival observations with positive risk sets $n_i \ge d_i \ge 0$
/// and normal-quantile $z \ge 0$ (e.g. $z = 1.959963984540054$ for a two-sided 95% interval).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreenwoodTimePoint {
    /// Event or censoring time $t$.
    pub time: f64,
    /// Kaplan-Meier survival estimate $\hat{S}(t)$.
    pub survival_probability: f64,
    /// Greenwood standard error $\widehat{\mathrm{SE}}(\hat{S}(t))$.
    pub standard_error: f64,
    /// Lower confidence bound clamped to $[0, 1]$.
    pub lower_ci: f64,
    /// Upper confidence bound clamped to $[0, 1]$.
    pub upper_ci: f64,
    /// Number of subjects at risk just before time $t$.
    pub n_at_risk: usize,
    /// Number of events at time $t$.
    pub n_events: usize,
    /// Number of censored subjects at time $t$.
    pub n_censored: usize,
}

/// Computes the Greenwood (1926) standard error at each point of a Kaplan-Meier survival curve.
///
/// $$ \widehat{\mathrm{SE}}(\hat{S}(t)) = \hat{S}(t) \sqrt{\sum_{t_i \le t} \frac{d_i}{n_i (n_i - d_i)}} $$
///
/// Reference: Greenwood, M. (1926), DOI: `10.1093/biomet/18.3-4.384`; `docs/math_specs/domain_actuarial.md`.
///
/// # Stability
/// Performs a single forward pass with bounded non-negative accumulation; returns `0.0` at any
/// step where $\hat{S}(t) = 0$ or $n_i \le d_i$.
///
/// # Domain of Validity
/// Expects `curve` ordered by non-decreasing event time as returned by [`kaplan_meier`].
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn greenwood_standard_error(curve: &[TimePoint]) -> Vec<f64> {
    let mut out = Vec::with_capacity(curve.len());
    let mut sum_term = 0.0;
    for pt in curve {
        if pt.n_events > 0 && pt.n_at_risk > pt.n_events {
            let n = pt.n_at_risk as f64;
            let d = pt.n_events as f64;
            sum_term += d / (n * (n - d));
        }
        let se = if pt.survival_probability <= 0.0 || pt.n_at_risk <= pt.n_events {
            0.0
        } else {
            pt.survival_probability * sum_term.sqrt()
        };
        out.push(se);
    }
    out
}

/// Computes a Kaplan-Meier survival curve annotated with Greenwood standard errors and
/// symmetric normal confidence intervals $\hat{S}(t) \pm z \cdot \widehat{\mathrm{SE}}(\hat{S}(t))$.
///
/// $$ \mathrm{CI}(t) = \mathrm{clamp}_{\[0,1\]}\!\left(\hat{S}(t) \pm z \, \widehat{\mathrm{SE}}(\hat{S}(t))\right) $$
///
/// Reference: Greenwood, M. (1926), DOI: `10.1093/biomet/18.3-4.384`; `docs/math_specs/domain_actuarial.md`.
///
/// # Stability
/// Clamps confidence limits to $[0, 1]$ and uses `z.abs()` if a negative quantile is passed;
/// non-finite `z` defaults to the two-sided 95% normal quantile `1.959963984540054`.
///
/// # Domain of Validity
/// Valid for any finite right-censored observation slice accepted by [`kaplan_meier`].
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn kaplan_meier_with_greenwood(
    observations: &[Observation],
    z_score: f64,
) -> Vec<GreenwoodTimePoint> {
    let z = if z_score.is_finite() {
        z_score.abs()
    } else {
        1.959_963_984_540_054
    };
    let curve = kaplan_meier(observations);
    let ses = greenwood_standard_error(&curve);
    curve
        .into_iter()
        .zip(ses)
        .map(|(pt, se)| GreenwoodTimePoint {
            time: pt.time,
            survival_probability: pt.survival_probability,
            standard_error: se,
            lower_ci: (pt.survival_probability - z * se).clamp(0.0, 1.0),
            upper_ci: (pt.survival_probability + z * se).clamp(0.0, 1.0),
            n_at_risk: pt.n_at_risk,
            n_events: pt.n_events,
            n_censored: pt.n_censored,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::medicine::clinical_trials::types::SurvivalTime;

    #[test]
    fn test_greenwood_standard_error_exact_values() {
        // n=4: two events at t=2 (S=0.5), one censored at t=3 (S=0.5), one event at t=4 (S=0.0)
        // At t=2: sum = 2 / (4 * 2) = 0.25 => SE = 0.5 * sqrt(0.25) = 0.25
        // At t=3: no events => SE remains 0.25
        // At t=4: S=0.0 => SE = 0.0
        let obs = vec![
            Observation {
                time: SurvivalTime::new(2.0).unwrap(),
                event_occurred: true,
            },
            Observation {
                time: SurvivalTime::new(2.0).unwrap(),
                event_occurred: true,
            },
            Observation {
                time: SurvivalTime::new(3.0).unwrap(),
                event_occurred: false,
            },
            Observation {
                time: SurvivalTime::new(4.0).unwrap(),
                event_occurred: true,
            },
        ];
        let pts = kaplan_meier_with_greenwood(&obs, 1.96);
        assert_eq!(pts.len(), 3);
        assert!((pts[0].survival_probability - 0.5).abs() < 1e-12);
        assert!((pts[0].standard_error - 0.25).abs() < 1e-12);
        assert!((pts[0].lower_ci - 0.01).abs() < 1e-12);
        assert!((pts[0].upper_ci - 0.99).abs() < 1e-12);
        assert!((pts[1].standard_error - 0.25).abs() < 1e-12);
        assert_eq!(pts[2].standard_error, 0.0);
    }
}
