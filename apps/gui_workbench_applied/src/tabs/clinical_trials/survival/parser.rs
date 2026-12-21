//! Thin GUI shim delegating survival cohort parsing to `oxidizemath::medicine::clinical_trials::survival_io`.

#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

// [cite:clinical_trials_statistics]

use oxidizemath::medicine::clinical_trials::survival_analysis::Observation;
pub(crate) use oxidizemath::medicine::clinical_trials::survival_io::ArmBucket;
use oxidizemath::medicine::clinical_trials::types::ClinicalTrialError;

/// Parses primary `input_text` plus optional separate `control_text` into validated arm buckets.
pub(crate) fn parse_survival_cohorts(
    input_text: &str,
    control_text: &str,
) -> Result<(Vec<Observation>, Vec<ArmBucket>), String> {
    oxidizemath::medicine::clinical_trials::survival_io::parse_survival_cohorts(
        input_text,
        control_text,
    )
    .map_err(|e| match e {
        ClinicalTrialError::InvalidData(msg) => msg,
        other => other.to_string(),
    })
}
