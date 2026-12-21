//! Two-arm censored composite cohort `.csv` and `.json` parsing, strict validation,
//! and hierarchical evaluation.

// [cite:win_ratio]

use crate::medicine::clinical_trials::analysis::{RiskMetrics, calculate_risk_metrics};
use crate::medicine::clinical_trials::survival_analysis::{
    Observation, TimePoint, kaplan_meier, try_estimate_hazard_ratio,
};
use crate::medicine::clinical_trials::types::{ClinicalTrialError, ContingencyTable};
use crate::medicine::win_ratio::censoring::{CensoredOutcome, RightCensoredComparator, TierCount};
use crate::medicine::win_ratio::pair_comparison::WinRatioAnalysis;
use crate::medicine::win_ratio::power_sweep::MAX_ARM_SIZE;
use crate::medicine::win_ratio::u_statistic::UnmatchedWinRatioSummary;
use oxidize_core::export::{BoundedDelimitedReader, strip_utf8_bom};

/// Maximum permitted raw file byte length for local cohort uploads (1 MiB).
pub const MAX_COHORT_FILE_BYTES: usize = 1_048_576;

/// Validated two-tier composite patient record loaded from `.csv` or `.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CohortPatient {
    /// Tier 1 (fatal) time-to-event or follow-up censoring time.
    pub fatal: CensoredOutcome,
    /// Tier 2 (non-fatal) time-to-event or follow-up censoring time.
    pub nonfatal: CensoredOutcome,
}

/// Validated two-arm patient cohort and its computed composite, survival, and binary risk metrics.
#[derive(Debug, Clone)]
pub struct LoadedCohortAnalysis {
    /// Source leaf filename for display and report metadata.
    pub source_name: String,
    /// Validated treatment-arm patient records.
    pub treatment: Vec<CohortPatient>,
    /// Validated control-arm patient records.
    pub control: Vec<CohortPatient>,
    /// Unmatched U-statistic win ratio summary.
    pub summary: UnmatchedWinRatioSummary,
    /// Hierarchical `[Fatal, Non-Fatal]` tier counts.
    pub tiers: [TierCount; 2],
    /// Treatment Tier-1 Kaplan-Meier curve.
    pub trt_km: Vec<TimePoint>,
    /// Control Tier-1 Kaplan-Meier curve.
    pub ctrl_km: Vec<TimePoint>,
    /// Tier-1 incidence-rate hazard ratio (`Err` when zero events occur in an arm).
    pub fatal_hazard_ratio: Result<f64, String>,
    /// Composite any-event binary risk metrics (`RR`, `OR`, and 95% CIs).
    pub risk_metrics: Result<RiskMetrics, String>,
    /// Composite event risk difference ($p_{\text{trt}} - p_{\text{ctrl}}$).
    pub risk_difference: f64,
}

/// Serialized patient record used for session persistence.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistedCohortPatient {
    /// Tier-1 (fatal) time.
    pub fatal_time: f64,
    /// Tier-1 (fatal) event indicator.
    pub fatal_event: bool,
    /// Tier-2 (non-fatal) time.
    pub nonfatal_time: f64,
    /// Tier-2 (non-fatal) event indicator.
    pub nonfatal_event: bool,
}

/// Serialized two-arm uploaded cohort used for session persistence.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistedUploadedCohort {
    /// Source leaf filename.
    pub source_name: String,
    /// Serialized treatment-arm records.
    pub treatment: Vec<PersistedCohortPatient>,
    /// Serialized control-arm records.
    pub control: Vec<PersistedCohortPatient>,
    /// Whether to apply the censoring horizon when restoring.
    #[serde(default)]
    pub apply_horizon_to_cohort: bool,
}

/// Captures a serializable snapshot of a [`LoadedCohortAnalysis`].
#[must_use]
pub fn snapshot_uploaded_cohort(
    cohort: &LoadedCohortAnalysis,
    apply_horizon_to_cohort: bool,
) -> PersistedUploadedCohort {
    let map_arm = |arm: &[CohortPatient]| -> Vec<PersistedCohortPatient> {
        arm.iter()
            .map(|p| PersistedCohortPatient {
                fatal_time: p.fatal.time.as_f64(),
                fatal_event: p.fatal.event_occurred,
                nonfatal_time: p.nonfatal.time.as_f64(),
                nonfatal_event: p.nonfatal.event_occurred,
            })
            .collect()
    };
    PersistedUploadedCohort {
        source_name: cohort.source_name.clone(),
        treatment: map_arm(&cohort.treatment),
        control: map_arm(&cohort.control),
        apply_horizon_to_cohort,
    }
}

/// Restores and re-evaluates a persisted two-arm cohort snapshot.
pub fn restore_persisted_cohort(
    persisted: Option<PersistedUploadedCohort>,
    sig_alpha: f64,
    censor_horizon: f64,
) -> Result<(Option<LoadedCohortAnalysis>, bool), ClinicalTrialError> {
    let Some(p) = persisted else {
        return Ok((None, false));
    };
    let mut treatment = Vec::with_capacity(p.treatment.len());
    for (idx, row) in p.treatment.iter().enumerate() {
        treatment.push(build_patient(
            row.fatal_time,
            row.fatal_event,
            row.nonfatal_time,
            row.nonfatal_event,
            &format!("Persisted treatment[{idx}]"),
        )?);
    }
    let mut control = Vec::with_capacity(p.control.len());
    for (idx, row) in p.control.iter().enumerate() {
        control.push(build_patient(
            row.fatal_time,
            row.fatal_event,
            row.nonfatal_time,
            row.nonfatal_event,
            &format!("Persisted control[{idx}]"),
        )?);
    }
    let horizon = p.apply_horizon_to_cohort.then_some(censor_horizon);
    let analysis = evaluate_loaded_cohort(p.source_name, treatment, control, sig_alpha, horizon)?;
    Ok((Some(analysis), p.apply_horizon_to_cohort))
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct JsonPatientRow {
    #[serde(default)]
    arm: Option<String>,
    fatal_time: f64,
    fatal_event: serde_json::Value,
    nonfatal_time: f64,
    nonfatal_event: serde_json::Value,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct JsonTwoArmCohort {
    treatment: Vec<JsonPatientRow>,
    control: Vec<JsonPatientRow>,
}

fn parse_bool_token(raw: &str, context: &str) -> Result<bool, ClinicalTrialError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" => Ok(true),
        "0" | "false" | "no" => Ok(false),
        other => Err(ClinicalTrialError::InvalidData(format!(
            "{context}: invalid event flag '{other}' (expected 0/1 or false/true)"
        ))),
    }
}

fn parse_json_event(val: &serde_json::Value, context: &str) -> Result<bool, ClinicalTrialError> {
    match val {
        serde_json::Value::Bool(b) => Ok(*b),
        serde_json::Value::Number(n) if n.as_u64() == Some(1) => Ok(true),
        serde_json::Value::Number(n) if n.as_u64() == Some(0) => Ok(false),
        serde_json::Value::String(s) => parse_bool_token(s, context),
        _ => Err(ClinicalTrialError::InvalidData(format!(
            "{context}: event indicator must be 0, 1, or boolean"
        ))),
    }
}

fn build_patient(
    fatal_time: f64,
    fatal_event: bool,
    nonfatal_time: f64,
    nonfatal_event: bool,
    ctx: &str,
) -> Result<CohortPatient, ClinicalTrialError> {
    let fatal = CensoredOutcome::new(fatal_time, fatal_event)
        .map_err(|e| ClinicalTrialError::InvalidData(format!("{ctx} fatal: {e}")))?;
    let nonfatal = CensoredOutcome::new(nonfatal_time, nonfatal_event)
        .map_err(|e| ClinicalTrialError::InvalidData(format!("{ctx} nonfatal: {e}")))?;
    Ok(CohortPatient { fatal, nonfatal })
}

fn is_treatment_arm(raw: &str, ctx: &str) -> Result<bool, ClinicalTrialError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "treatment" | "trt" | "active" | "1" => Ok(true),
        "control" | "ctrl" | "placebo" | "0" => Ok(false),
        other => Err(ClinicalTrialError::InvalidData(format!(
            "{ctx}: unrecognized arm '{other}' (expected treatment or control)"
        ))),
    }
}

fn push_bounded_arm(
    is_trt: bool,
    patient: CohortPatient,
    trt: &mut Vec<CohortPatient>,
    ctrl: &mut Vec<CohortPatient>,
) -> Result<(), ClinicalTrialError> {
    let target = if is_trt { trt } else { ctrl };
    if target.len() >= MAX_ARM_SIZE {
        return Err(ClinicalTrialError::InvalidData(format!(
            "Cohort exceeds maximum of {MAX_ARM_SIZE} patients per arm"
        )));
    }
    target.push(patient);
    Ok(())
}

fn validate_arm_counts(
    trt: &[CohortPatient],
    ctrl: &[CohortPatient],
) -> Result<(), ClinicalTrialError> {
    if trt.len() < 2 || ctrl.len() < 2 {
        return Err(ClinicalTrialError::InvalidData(format!(
            "Both arms require at least 2 patients (got {} treatment, {} control)",
            trt.len(),
            ctrl.len()
        )));
    }
    Ok(())
}

/// Parses a two-arm composite cohort from CSV (`arm, fatal_time, fatal_event, nonfatal_time, nonfatal_event`).
pub fn parse_cohort_csv(
    content: &str,
) -> Result<(Vec<CohortPatient>, Vec<CohortPatient>), ClinicalTrialError> {
    let rows = BoundedDelimitedReader::new()
        .with_max_rows(MAX_ARM_SIZE * 2 + 2)
        .with_max_cols(16)
        .parse_rows(content)
        .map_err(|e| ClinicalTrialError::InvalidData(e.to_string()))?;
    let mut trt = Vec::new();
    let mut ctrl = Vec::new();
    for (row_idx, row) in rows.iter().enumerate() {
        if row_idx == 0
            && row
                .fields
                .iter()
                .any(|f| f.to_ascii_lowercase().contains("fatal"))
        {
            continue;
        }
        let ctx = format!("CSV line {}", row.line_number);
        let cols = &row.fields;
        if cols.len() != 5 {
            return Err(ClinicalTrialError::InvalidData(format!(
                "{ctx}: expected 5 columns 'arm, fatal_time, fatal_event, nonfatal_time, nonfatal_event'"
            )));
        }
        let is_trt = is_treatment_arm(&cols[0], &ctx)?;
        let ft = cols[1].parse::<f64>().map_err(|_| {
            ClinicalTrialError::InvalidData(format!("{ctx}: invalid fatal_time '{}'", cols[1]))
        })?;
        let fe = parse_bool_token(&cols[2], &ctx)?;
        let nt = cols[3].parse::<f64>().map_err(|_| {
            ClinicalTrialError::InvalidData(format!("{ctx}: invalid nonfatal_time '{}'", cols[3]))
        })?;
        let ne = parse_bool_token(&cols[4], &ctx)?;
        let patient = build_patient(ft, fe, nt, ne, &ctx)?;
        push_bounded_arm(is_trt, patient, &mut trt, &mut ctrl)?;
    }
    validate_arm_counts(&trt, &ctrl)?;
    Ok((trt, ctrl))
}

fn push_json_arm(
    rows: &[JsonPatientRow],
    is_trt: bool,
    arm_label: &str,
    trt: &mut Vec<CohortPatient>,
    ctrl: &mut Vec<CohortPatient>,
) -> Result<(), ClinicalTrialError> {
    for (idx, r) in rows.iter().enumerate() {
        let ctx = format!("JSON {arm_label}[{idx}]");
        let fe = parse_json_event(&r.fatal_event, &ctx)?;
        let ne = parse_json_event(&r.nonfatal_event, &ctx)?;
        push_bounded_arm(
            is_trt,
            build_patient(r.fatal_time, fe, r.nonfatal_time, ne, &ctx)?,
            trt,
            ctrl,
        )?;
    }
    Ok(())
}

/// Parses a two-arm composite cohort from JSON (`{"treatment":[...],"control":[...]}` or row array).
pub fn parse_cohort_json(
    content: &str,
) -> Result<(Vec<CohortPatient>, Vec<CohortPatient>), ClinicalTrialError> {
    let clean = strip_utf8_bom(content).trim();
    if clean.starts_with('[') {
        let rows: Vec<JsonPatientRow> = serde_json::from_str(clean).map_err(|e| {
            ClinicalTrialError::InvalidData(format!("Invalid JSON cohort array: {e}"))
        })?;
        let (mut trt, mut ctrl) = (Vec::new(), Vec::new());
        for (idx, r) in rows.iter().enumerate() {
            let ctx = format!("JSON row {idx}");
            let arm_str = r.arm.as_deref().ok_or_else(|| {
                ClinicalTrialError::InvalidData(format!("{ctx}: missing 'arm' field"))
            })?;
            let is_trt = is_treatment_arm(arm_str, &ctx)?;
            let fe = parse_json_event(&r.fatal_event, &ctx)?;
            let ne = parse_json_event(&r.nonfatal_event, &ctx)?;
            push_bounded_arm(
                is_trt,
                build_patient(r.fatal_time, fe, r.nonfatal_time, ne, &ctx)?,
                &mut trt,
                &mut ctrl,
            )?;
        }
        validate_arm_counts(&trt, &ctrl)?;
        return Ok((trt, ctrl));
    }

    let grouped: JsonTwoArmCohort = serde_json::from_str(clean)
        .map_err(|e| ClinicalTrialError::InvalidData(format!("Invalid JSON cohort object: {e}")))?;
    let (mut trt, mut ctrl) = (Vec::new(), Vec::new());
    push_json_arm(&grouped.treatment, true, "treatment", &mut trt, &mut ctrl)?;
    push_json_arm(&grouped.control, false, "control", &mut trt, &mut ctrl)?;
    validate_arm_counts(&trt, &ctrl)?;
    Ok((trt, ctrl))
}

/// Parses either `.json` or `.csv` cohort text and evaluates all composite and secondary metrics.
pub fn load_and_analyze_cohort(
    source_name: &str,
    content: &str,
    sig_alpha: f64,
    horizon: Option<f64>,
) -> Result<LoadedCohortAnalysis, ClinicalTrialError> {
    if content.len() > MAX_COHORT_FILE_BYTES {
        return Err(ClinicalTrialError::InvalidData(format!(
            "Cohort file exceeds maximum size of {MAX_COHORT_FILE_BYTES} bytes"
        )));
    }
    let trimmed = strip_utf8_bom(content).trim();
    if trimmed.is_empty() {
        return Err(ClinicalTrialError::InvalidData(
            "Cohort file is empty".to_string(),
        ));
    }
    let is_json = source_name.to_ascii_lowercase().ends_with(".json")
        || trimmed.starts_with('{')
        || trimmed.starts_with('[');
    let (treatment, control) = if is_json {
        parse_cohort_json(trimmed)?
    } else {
        parse_cohort_csv(trimmed)?
    };
    evaluate_loaded_cohort(
        source_name.to_string(),
        treatment,
        control,
        sig_alpha,
        horizon,
    )
}

/// Re-evaluates an already parsed two-arm cohort under updated significance $\alpha$ or censoring horizon.
pub fn evaluate_loaded_cohort(
    source_name: String,
    treatment: Vec<CohortPatient>,
    control: Vec<CohortPatient>,
    sig_alpha: f64,
    horizon: Option<f64>,
) -> Result<LoadedCohortAnalysis, ClinicalTrialError> {
    let cmp = match horizon {
        Some(h) => RightCensoredComparator::with_horizon(h)
            .map_err(|e| ClinicalTrialError::InvalidData(e.to_string()))?,
        None => RightCensoredComparator::new(),
    };
    let analysis = WinRatioAnalysis::new()
        .add_strategy(Box::new(cmp))
        .add_strategy(Box::new(cmp));
    let trt_tiers: Vec<[CensoredOutcome; 2]> =
        treatment.iter().map(|p| [p.fatal, p.nonfatal]).collect();
    let ctrl_tiers: Vec<[CensoredOutcome; 2]> =
        control.iter().map(|p| [p.fatal, p.nonfatal]).collect();
    let (summary, tier_vec) = analysis
        .evaluate_unmatched(&trt_tiers, &ctrl_tiers, sig_alpha)
        .ok_or_else(|| {
            ClinicalTrialError::InvalidData(
                "Cohort produced zero untied comparisons across all tiers".to_string(),
            )
        })?;
    let tiers = [
        tier_vec.first().copied().unwrap_or_default(),
        tier_vec.get(1).copied().unwrap_or_default(),
    ];

    let trt_fatal_obs: Vec<Observation> = treatment.iter().map(|p| p.fatal.into()).collect();
    let ctrl_fatal_obs: Vec<Observation> = control.iter().map(|p| p.fatal.into()).collect();
    let trt_km = kaplan_meier(&trt_fatal_obs);
    let ctrl_km = kaplan_meier(&ctrl_fatal_obs);
    let fatal_hazard_ratio =
        try_estimate_hazard_ratio(&trt_fatal_obs, &ctrl_fatal_obs).map_err(|e| e.to_string());
    let (risk_metrics, risk_difference) =
        compute_binary_composite_risk(&treatment, &control, sig_alpha, horizon);

    Ok(LoadedCohortAnalysis {
        source_name,
        treatment,
        control,
        summary,
        tiers,
        trt_km,
        ctrl_km,
        fatal_hazard_ratio,
        risk_metrics,
        risk_difference,
    })
}

fn compute_binary_composite_risk(
    treatment: &[CohortPatient],
    control: &[CohortPatient],
    sig_alpha: f64,
    horizon: Option<f64>,
) -> (Result<RiskMetrics, String>, f64) {
    let count_events = |arm: &[CohortPatient]| -> u32 {
        arm.iter()
            .filter(|p| p.fatal.censored_at(horizon).1 || p.nonfatal.censored_at(horizon).1)
            .count() as u32
    };
    let trt_ev = count_events(treatment);
    let ctrl_ev = count_events(control);
    let trt_n = treatment.len() as u32;
    let ctrl_n = control.len() as u32;
    let risk_diff =
        (f64::from(trt_ev) / f64::from(trt_n)) - (f64::from(ctrl_ev) / f64::from(ctrl_n));
    let metrics = ContingencyTable::new(trt_ev, trt_n - trt_ev, ctrl_ev, ctrl_n - ctrl_ev)
        .and_then(|tbl| calculate_risk_metrics(&tbl, sig_alpha))
        .map_err(|e| e.to_string());
    (metrics, risk_diff)
}

/// Built-in deterministic sample cardiovascular two-arm CSV cohort.
pub const SAMPLE_COHORT_CSV: &str = "\
arm,fatal_time,fatal_event,nonfatal_time,nonfatal_event
treatment,4.8,0,4.8,0
treatment,4.6,0,3.2,1
treatment,4.9,0,4.9,0
treatment,3.9,1,2.4,1
treatment,4.7,0,4.1,1
treatment,5.0,0,5.0,0
treatment,4.2,0,2.9,1
treatment,4.9,0,4.9,0
control,1.4,1,0.8,1
control,2.1,1,1.2,1
control,4.5,0,1.6,1
control,2.8,1,1.9,1
control,4.4,0,2.2,1
control,3.3,1,1.5,1
control,4.7,0,4.7,0
control,1.9,1,1.1,1
";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analyzes_sample_cohort_csv() {
        let analysis = load_and_analyze_cohort("sample.csv", SAMPLE_COHORT_CSV, 0.05, None)
            .expect("valid sample cohort");
        assert_eq!(analysis.treatment.len(), 8);
        assert_eq!(analysis.control.len(), 8);
        assert!(analysis.summary.win_ratio > 1.0);
    }
}
