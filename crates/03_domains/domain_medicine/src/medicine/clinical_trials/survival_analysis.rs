//! Nonparametric Kaplan-Meier survival analysis, bootstrap confidence bands, hazard ratios, and log-rank tests.

use super::types::{ClinicalTrialError, SurvivalTime};
use pure_math::pure_math::special_functions::distributions::chi_squared_cdf;

#[path = "survival_analysis/bootstrap.rs"]
mod bootstrap;
pub use bootstrap::{BootstrapSurvivalPoint, kaplan_meier_bootstrap};

#[path = "survival_analysis/greenwood.rs"]
mod greenwood;
pub use greenwood::{GreenwoodTimePoint, greenwood_standard_error, kaplan_meier_with_greenwood};

/// Represents a single subject's outcome in a survival analysis study.
#[derive(Debug, Clone, Copy)]
pub struct Observation {
    /// The time at which the event occurred or the subject was censored.
    pub time: SurvivalTime,
    /// Indicates whether the event of interest (e.g., death, relapse) occurred.
    /// * `true`: Event occurred.
    /// * `false`: Censored (e.g., lost to follow-up, study ended).
    pub event_occurred: bool,
}

/// A point on the Kaplan-Meier survival curve.
///
/// Represents the state of the cohort at a specific time $t$.
#[derive(Debug, Clone)]
pub struct TimePoint {
    /// The time $t$ at which events occurred.
    pub time: f64,
    /// The estimated survival probability $S(t)$.
    pub survival_probability: f64,
    /// Number of subjects at risk just before time $t$.
    pub n_at_risk: usize,
    /// Number of events that occurred at time $t$.
    pub n_events: usize,
    /// Number of subjects censored at time $t$.
    pub n_censored: usize,
}

/// Computes the Kaplan-Meier survival curve (Product-Limit Estimator).
///
/// $$ \hat{S}(t) = \prod_{t_i \le t} \left(1 - \frac{d_i}{n_i}\right) $$
///
/// # Examples
///
/// ```
/// # use domain_medicine::__doctest_facade as math_explorer;
/// use math_explorer::applied::clinical_trials::survival_analysis::{kaplan_meier, Observation};
/// use math_explorer::applied::clinical_trials::types::SurvivalTime;
///
/// let obs = vec![
///     Observation { time: SurvivalTime::new(2.0).unwrap(), event_occurred: true },
///     Observation { time: SurvivalTime::new(2.0).unwrap(), event_occurred: true },
///     Observation { time: SurvivalTime::new(3.0).unwrap(), event_occurred: false },
///     Observation { time: SurvivalTime::new(4.0).unwrap(), event_occurred: true },
/// ];
///
/// let curve = kaplan_meier(&obs);
/// assert_eq!(curve.len(), 3);
/// assert_eq!(curve[0].survival_probability, 0.5);
/// assert_eq!(curve[1].survival_probability, 0.5);
/// assert_eq!(curve[2].survival_probability, 0.0);
/// ```
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn kaplan_meier(observations: &[Observation]) -> Vec<TimePoint> {
    let mut obs = observations.to_vec();
    obs.sort_unstable_by(|a, b| a.time.as_f64().total_cmp(&b.time.as_f64()));

    let mut curve = Vec::new();
    let mut current_survival = 1.0;
    let mut i = 0;
    let mut n_at_risk = obs.len();

    while i < obs.len() {
        let t = obs[i].time.as_f64();
        let mut n_events = usize::from(obs[i].event_occurred);
        let mut n_censored = usize::from(!obs[i].event_occurred);
        i += 1;

        while i < obs.len()
            && (obs[i].time.as_f64() - t).abs() < math_commons::registry::TOLERANCE_STANDARD
        {
            if obs[i].event_occurred {
                n_events += 1;
            } else {
                n_censored += 1;
            }
            i += 1;
        }

        if n_events > 0 {
            current_survival *= 1.0 - (n_events as f64 / n_at_risk as f64);
        }
        debug_assert!((0.0..=1.0).contains(&current_survival));

        curve.push(TimePoint {
            time: t,
            survival_probability: current_survival,
            n_at_risk,
            n_events,
            n_censored,
        });
        n_at_risk -= n_events + n_censored;
    }

    debug_assert_eq!(n_at_risk, 0);
    curve
}

/// Calculates a simple Hazard Ratio estimate based on incidence density.
/// HR = (Events1 / TotalTime1) / (Events2 / TotalTime2)
#[verified_engine::verified]
pub fn try_estimate_hazard_ratio(
    group1: &[Observation],
    group2: &[Observation],
) -> Result<f64, ClinicalTrialError> {
    let process_group = |group: &[Observation]| -> Result<(f64, f64), ClinicalTrialError> {
        let mut events = 0.0;
        let mut time = 0.0;
        for obs in group {
            if obs.event_occurred {
                events += 1.0;
            }
            time += obs.time.as_f64();
        }
        Ok((events, time))
    };

    let (events1, time1) = process_group(group1)?;
    let (events2, time2) = process_group(group2)?;

    if time1 <= 0.0 {
        return Err(ClinicalTrialError::InvalidData(
            "Group 1 total time is zero or negative".to_string(),
        ));
    }
    if time2 <= 0.0 {
        return Err(ClinicalTrialError::InvalidData(
            "Group 2 total time is zero or negative".to_string(),
        ));
    }
    if events2 == 0.0 {
        return Err(ClinicalTrialError::StatisticalError(
            "No events in Group 2 (infinite Hazard Ratio)".to_string(),
        ));
    }

    Ok((events1 / time1) / (events2 / time2))
}

/// Summary statistics from a two-arm Mantel-Haenszel survival log-rank test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogRankResult {
    /// Mantel-Haenszel chi-square test statistic ($\chi^2$ with 1 degree of freedom).
    pub statistic: f64,
    /// Two-sided survival equivalence p-value derived from $\chi^2_1$.
    pub p_value: f64,
    /// Observed events $O_1$ in `group1`.
    pub observed_group1: f64,
    /// Expected events $E_1$ in `group1` under the null hypothesis of identical hazards.
    pub expected_group1: f64,
    /// Hypergeometric Mantel-Haenszel variance $V_1$ accumulated across distinct event times.
    pub variance: f64,
}

#[verified_engine::verified]
fn next_anchor_time(g1: &[Observation], i1: usize, g2: &[Observation], i2: usize) -> f64 {
    match (g1.get(i1), g2.get(i2)) {
        (Some(a), Some(b)) => a.time.as_f64().min(b.time.as_f64()),
        (Some(a), None) => a.time.as_f64(),
        (None, Some(b)) => b.time.as_f64(),
        (None, None) => 0.0,
    }
}

#[verified_engine::verified]
fn step_arm_at_time(obs: &[Observation], cursor: &mut usize, anchor_t: f64) -> (usize, usize) {
    let mut events = 0;
    let mut censored = 0;
    while *cursor < obs.len()
        && (obs[*cursor].time.as_f64() - anchor_t).abs()
            < math_commons::registry::TOLERANCE_STANDARD
    {
        if obs[*cursor].event_occurred {
            events += 1;
        } else {
            censored += 1;
        }
        *cursor += 1;
    }
    (events, censored)
}

/// Computes the two-arm Mantel-Haenszel log-rank test using caller-supplied scratch buffers.
///
/// When `scratch1` and `scratch2` are preallocated with at least `group1.len()` and `group2.len()`
/// capacity, sorting and event-time accumulation perform zero dynamic heap allocations.
#[verified_engine::verified]
pub fn log_rank_test_into(
    group1: &[Observation],
    group2: &[Observation],
    scratch1: &mut Vec<Observation>,
    scratch2: &mut Vec<Observation>,
) -> Result<LogRankResult, ClinicalTrialError> {
    if group1.is_empty() || group2.is_empty() {
        return Err(ClinicalTrialError::InsufficientSampleSize {
            required: 1,
            actual: group1.len().min(group2.len()),
        });
    }

    scratch1.clear();
    scratch1.extend_from_slice(group1);
    scratch1.sort_unstable_by(|a, b| a.time.as_f64().total_cmp(&b.time.as_f64()));

    scratch2.clear();
    scratch2.extend_from_slice(group2);
    scratch2.sort_unstable_by(|a, b| a.time.as_f64().total_cmp(&b.time.as_f64()));

    let mut i1 = 0;
    let mut i2 = 0;
    let mut n1_risk = scratch1.len();
    let mut n2_risk = scratch2.len();
    let mut observed_1 = 0.0;
    let mut expected_1 = 0.0;
    let mut variance_1 = 0.0;

    while i1 < scratch1.len() || i2 < scratch2.len() {
        let t = next_anchor_time(scratch1, i1, scratch2, i2);
        let (d1, c1) = step_arm_at_time(scratch1, &mut i1, t);
        let (d2, c2) = step_arm_at_time(scratch2, &mut i2, t);
        let d = d1 + d2;
        let n = n1_risk + n2_risk;

        if d > 0 && n > 0 {
            let n_f = n as f64;
            let d_f = d as f64;
            let n1_f = n1_risk as f64;
            let n2_f = n2_risk as f64;
            observed_1 += d1 as f64;
            expected_1 += d_f * (n1_f / n_f);
            if n > 1 {
                variance_1 += (n1_f * n2_f * d_f * (n_f - d_f)) / (n_f * n_f * (n_f - 1.0));
            }
        }

        n1_risk -= d1 + c1;
        n2_risk -= d2 + c2;
    }

    if variance_1 <= 0.0 {
        return Err(ClinicalTrialError::StatisticalError(
            "Log-rank variance is zero (no comparable uncensored events across arms)".to_string(),
        ));
    }

    let statistic = (observed_1 - expected_1).powi(2) / variance_1;
    let p_value = (1.0 - chi_squared_cdf(statistic, 1.0)).clamp(0.0, 1.0);

    Ok(LogRankResult {
        statistic,
        p_value,
        observed_group1: observed_1,
        expected_group1: expected_1,
        variance: variance_1,
    })
}

/// Computes the two-arm Mantel-Haenszel log-rank test statistic and two-sided $\chi^2_1$ p-value.
///
/// Preallocates sorted observation buffers outside the time-step scan before delegating to
/// [`log_rank_test_into`].
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn log_rank_test(
    group1: &[Observation],
    group2: &[Observation],
) -> Result<LogRankResult, ClinicalTrialError> {
    let mut scratch1 = Vec::with_capacity(group1.len());
    let mut scratch2 = Vec::with_capacity(group2.len());
    log_rank_test_into(group1, group2, &mut scratch1, &mut scratch2)
}

#[cfg(test)]
#[path = "survival_analysis/tests.rs"]
mod tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod proptest_suite {
    use super::*;
    use proptest::collection::vec;
    use proptest::prelude::*;
    use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

    #[verified_engine::verified]
    fn to_observations(raw: &[(f64, bool)]) -> Vec<Observation> {
        raw.iter()
            .map(|&(t, ev)| Observation {
                time: SurvivalTime::new(t).unwrap(),
                event_occurred: ev,
            })
            .collect()
    }

    #[test]
    #[verified_engine::verified]
    fn proptest_kaplan_meier_and_log_rank_invariants() {
        let mut runner = TestRunner::new_with_rng(
            Config::with_cases(64),
            TestRng::deterministic_rng(RngAlgorithm::ChaCha),
        );
        let arm_strat = vec((0.1f64..50.0f64, any::<bool>()), 3..24);
        runner
            .run(&(arm_strat.clone(), arm_strat), |(raw1, raw2)| {
                let (g1, g2) = (to_observations(&raw1), to_observations(&raw2));
                let curve = kaplan_meier(&g1);
                let mut prev_s = 1.0;
                let mut accounted = 0usize;
                for pt in &curve {
                    prop_assert!(
                        pt.survival_probability >= 0.0 && pt.survival_probability <= prev_s + 1e-12
                    );
                    prev_s = pt.survival_probability;
                    accounted += pt.n_events + pt.n_censored;
                }
                prop_assert_eq!(accounted, g1.len());

                let censored: Vec<Observation> = g1
                    .iter()
                    .map(|o| Observation {
                        event_occurred: false,
                        ..*o
                    })
                    .collect();
                for pt in kaplan_meier(&censored) {
                    prop_assert!((pt.survival_probability - 1.0).abs() < 1e-15);
                }

                if let (Ok(r12), Ok(r21)) = (log_rank_test(&g1, &g2), log_rank_test(&g2, &g1)) {
                    prop_assert!((r12.statistic - r21.statistic).abs() < 1e-10);
                    prop_assert!((r12.p_value - r21.p_value).abs() < 1e-10);
                }
                Ok(())
            })
            .unwrap();
    }
}

// [cite:clinical_trials_statistics]
