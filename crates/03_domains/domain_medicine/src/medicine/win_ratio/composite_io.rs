//! Composite hierarchy CSV/TSV cohort parser and comparator types for Win Ratio analysis.

// [cite:win_ratio]
// [cite:clinical_trials_statistics]

use crate::medicine::clinical_trials::design::Group;
use crate::medicine::clinical_trials::types::ClinicalTrialError;
use crate::medicine::win_ratio::bmi::calculate_bmi;
use math_commons::registry::MAX_ITERATIONS;
use oxidize_core::export::strip_utf8_bom;

/// Maximum threshold magnitude permitted for [`ComparatorKind::Threshold`].
pub const MAX_THRESHOLD: f64 = 10_000.0;

/// Outcome comparator strategy for a single composite hierarchy tier.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ComparatorKind {
    /// Higher value wins (`HigherIsBetter`, e.g., survival days or quality-of-life score).
    HigherIsBetter,
    /// Lower value wins (`LowerIsBetter`, e.g., hospitalization count or adverse severity).
    LowerIsBetter,
    /// Higher value wins strictly when `a - b > threshold` (`ThresholdComparator`).
    Threshold {
        /// Minimum clinically important difference required to declare a win or loss.
        threshold: f64,
    },
}

impl ComparatorKind {
    /// Human-readable label for selectors and report cards.
    #[must_use]
    pub fn label(self) -> String {
        match self {
            Self::HigherIsBetter => "Higher is Better".to_string(),
            Self::LowerIsBetter => "Lower is Better".to_string(),
            Self::Threshold { threshold } => format!("Threshold (Δ > {threshold:.2})"),
        }
    }

    /// Checks finiteness and non-negative bounds for threshold comparators.
    #[must_use]
    pub fn is_valid(self) -> bool {
        match self {
            Self::HigherIsBetter | Self::LowerIsBetter => true,
            Self::Threshold { threshold } => {
                threshold.is_finite() && (0.0..=MAX_THRESHOLD).contains(&threshold)
            }
        }
    }
}

/// Parsed two-arm composite cohort ready for `WinRatioAnalysis` and `TTestIndependent`.
#[derive(Debug, Clone, Default)]
pub struct ParsedCompositeCohort {
    /// Per-subject prioritized outcomes `[tier1, tier2, tier3]` for the Treatment arm.
    pub treatment: Vec<Vec<f64>>,
    /// Per-subject prioritized outcomes `[tier1, tier2, tier3]` for the Control arm.
    pub control: Vec<Vec<f64>>,
    /// Derived BMI values (`kg/m^2`) when 5-column `(arm, t1, t2, weight_kg, height_m)` rows are supplied.
    pub derived_bmis: Vec<(Group, f64)>,
}

/// Default 12-patient cardiovascular composite trial cohort (`Arm, SurvivalDays, HospCount, QoLScore`).
pub const DEFAULT_COHORT_CSV: &str = "\
Treatment, 920.0, 0.0, 78.0
Treatment, 880.0, 1.0, 74.0
Treatment, 760.0, 1.0, 69.0
Treatment, 920.0, 0.0, 82.0
Treatment, 640.0, 2.0, 63.0
Treatment, 920.0, 1.0, 76.0
Control, 410.0, 3.0, 54.0
Control, 530.0, 2.0, 58.0
Control, 920.0, 2.0, 65.0
Control, 620.0, 2.0, 60.0
Control, 920.0, 1.0, 68.0
Control, 480.0, 3.0, 52.0";

fn parse_arm_token(raw: &str, line_no: usize) -> Result<Group, ClinicalTrialError> {
    let token = raw.trim();
    if token.eq_ignore_ascii_case("treatment")
        || token.eq_ignore_ascii_case("treat")
        || token.eq_ignore_ascii_case("tx")
        || token.eq_ignore_ascii_case("t")
        || token == "1"
    {
        Ok(Group::Treatment)
    } else if token.eq_ignore_ascii_case("control")
        || token.eq_ignore_ascii_case("ctrl")
        || token.eq_ignore_ascii_case("placebo")
        || token.eq_ignore_ascii_case("c")
        || token == "0"
    {
        Ok(Group::Control)
    } else {
        Err(ClinicalTrialError::InvalidData(format!(
            "Line {line_no}: Unknown arm '{token}' (expected Treatment or Control)"
        )))
    }
}

fn is_header_row(fields: &[&str]) -> bool {
    if fields.len() < 2 {
        return false;
    }
    let f0 = fields[0].trim();
    let f1 = fields[1].trim();
    f1.parse::<f64>().is_err()
        && (f0.eq_ignore_ascii_case("arm")
            || f0.eq_ignore_ascii_case("group")
            || f1.eq_ignore_ascii_case("tier1")
            || f1.eq_ignore_ascii_case("survival"))
}

fn parse_finite_f64(raw: &str, line_no: usize, label: &str) -> Result<f64, ClinicalTrialError> {
    let val = raw.trim().parse::<f64>().map_err(|_| {
        ClinicalTrialError::InvalidData(format!("Line {line_no}: Invalid {label} '{}'", raw.trim()))
    })?;
    if !val.is_finite() {
        return Err(ClinicalTrialError::InvalidData(format!(
            "Line {line_no}: Non-finite {label} '{val}'"
        )));
    }
    Ok(val)
}

fn parse_cohort_row(
    fields: &[&str],
    line_no: usize,
    derive_bmi_tier3: bool,
) -> Result<(Group, Vec<f64>, Option<f64>), ClinicalTrialError> {
    if fields.len() < 3 || fields.len() > 5 {
        return Err(ClinicalTrialError::InvalidData(format!(
            "Line {line_no}: Expected 3 to 5 columns (Arm, Tier1, Tier2[, Tier3 | WeightKg, HeightM])"
        )));
    }
    let group = parse_arm_token(fields[0], line_no)?;
    let t1 = parse_finite_f64(fields[1], line_no, "Tier 1 value")?;
    let t2 = parse_finite_f64(fields[2], line_no, "Tier 2 value")?;

    if fields.len() == 5 || (derive_bmi_tier3 && fields.len() == 4) {
        if fields.len() < 5 {
            return Err(ClinicalTrialError::InvalidData(format!(
                "Line {line_no}: BMI derivation requires 5 columns (Arm, Tier1, Tier2, WeightKg, HeightM)"
            )));
        }
        let weight_kg = parse_finite_f64(fields[3], line_no, "weight_kg")?;
        let height_m = parse_finite_f64(fields[4], line_no, "height_m")?;
        if weight_kg <= 0.0 || height_m <= 0.0 {
            return Err(ClinicalTrialError::InvalidData(format!(
                "Line {line_no}: Weight and height must be strictly positive for BMI"
            )));
        }
        let bmi = calculate_bmi(weight_kg, height_m);
        return Ok((group, vec![t1, t2, bmi], Some(bmi)));
    }

    let mut outcomes = vec![t1, t2];
    if fields.len() == 4 {
        outcomes.push(parse_finite_f64(fields[3], line_no, "Tier 3 value")?);
    }
    Ok((group, outcomes, None))
}

/// Parses a comma- or tab-delimited composite cohort string, enforcing `MAX_ITERATIONS` (`5000`).
pub fn parse_composite_cohort(
    raw_text: &str,
    derive_bmi_tier3: bool,
) -> Result<ParsedCompositeCohort, ClinicalTrialError> {
    let cleaned = strip_utf8_bom(raw_text);
    let mut cohort = ParsedCompositeCohort::default();
    let mut total_rows = 0usize;
    let mut expected_cols: Option<usize> = None;
    let mut saw_data_row = false;

    for (idx, raw_line) in cleaned.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let delim = if line.contains('\t') { '\t' } else { ',' };
        let fields: Vec<&str> = line.split(delim).collect();
        if !saw_data_row && is_header_row(&fields) {
            saw_data_row = true;
            continue;
        }
        saw_data_row = true;
        if total_rows >= MAX_ITERATIONS {
            return Err(ClinicalTrialError::InvalidData(format!(
                "Line {}: Maximum of {MAX_ITERATIONS} cohort rows exceeded",
                idx + 1
            )));
        }
        let (group, outcomes, bmi_opt) = parse_cohort_row(&fields, idx + 1, derive_bmi_tier3)?;
        if let Some(cols) = expected_cols {
            if outcomes.len() != cols {
                return Err(ClinicalTrialError::InvalidData(format!(
                    "Line {}: Inconsistent endpoint tier count (expected {cols}, got {})",
                    idx + 1,
                    outcomes.len()
                )));
            }
        } else {
            expected_cols = Some(outcomes.len());
        }
        if let Some(bmi) = bmi_opt {
            cohort.derived_bmis.push((group, bmi));
        }
        match group {
            Group::Treatment => cohort.treatment.push(outcomes),
            Group::Control => cohort.control.push(outcomes),
        }
        total_rows += 1;
    }

    if cohort.treatment.is_empty() || cohort.control.is_empty() {
        return Err(ClinicalTrialError::InvalidData(
            "Cohort must include at least 1 Treatment and 1 Control subject".into(),
        ));
    }
    Ok(cohort)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_default_composite_cohort() {
        let parsed = parse_composite_cohort(DEFAULT_COHORT_CSV, false).expect("valid cohort");
        assert_eq!(parsed.treatment.len(), 6);
        assert_eq!(parsed.control.len(), 6);
    }
}
