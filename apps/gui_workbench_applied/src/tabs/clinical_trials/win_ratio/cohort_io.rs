//! Thin GUI shim delegating two-arm censored cohort parsing and evaluation to
//! `oxidizemath::medicine::win_ratio::cohort_io`.

// [cite:win_ratio]

use oxidizemath::medicine::clinical_trials::types::ClinicalTrialError;
pub use oxidizemath::medicine::win_ratio::cohort_io::{
    CohortPatient, LoadedCohortAnalysis, PersistedCohortPatient, PersistedUploadedCohort,
    MAX_COHORT_FILE_BYTES, SAMPLE_COHORT_CSV,
};

fn map_clinical_err(err: ClinicalTrialError) -> String {
    match err {
        ClinicalTrialError::InvalidData(msg) => msg,
        other => other.to_string(),
    }
}

pub(crate) fn snapshot_uploaded_cohort(
    cohort: &LoadedCohortAnalysis,
    apply_horizon_to_cohort: bool,
) -> PersistedUploadedCohort {
    oxidizemath::medicine::win_ratio::cohort_io::snapshot_uploaded_cohort(
        cohort,
        apply_horizon_to_cohort,
    )
}

pub(crate) fn restore_persisted_cohort(
    persisted: Option<PersistedUploadedCohort>,
    sig_alpha: f64,
    censor_horizon: f64,
) -> Result<(Option<LoadedCohortAnalysis>, bool), String> {
    oxidizemath::medicine::win_ratio::cohort_io::restore_persisted_cohort(
        persisted,
        sig_alpha,
        censor_horizon,
    )
    .map_err(map_clinical_err)
}

/// Parses a two-arm composite cohort from CSV (`arm, fatal_time, fatal_event, nonfatal_time, nonfatal_event`).
#[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn parse_cohort_csv(
    content: &str,
) -> Result<(Vec<CohortPatient>, Vec<CohortPatient>), crate::GuiError> {
    oxidizemath::medicine::win_ratio::cohort_io::parse_cohort_csv(content)
        .map_err(|e| crate::GuiError::from(map_clinical_err(e)))
}

/// Parses a two-arm composite cohort from JSON (`{"treatment":[...],"control":[...]}` or row array).
pub fn parse_cohort_json(
    content: &str,
) -> Result<(Vec<CohortPatient>, Vec<CohortPatient>), crate::GuiError> {
    oxidizemath::medicine::win_ratio::cohort_io::parse_cohort_json(content)
        .map_err(|e| crate::GuiError::from(map_clinical_err(e)))
}

/// Parses either `.json` or `.csv` local cohort text and evaluates all composite and secondary metrics.
pub fn load_and_analyze_cohort(
    source_name: &str,
    content: &str,
    sig_alpha: f64,
    horizon: Option<f64>,
) -> Result<LoadedCohortAnalysis, crate::GuiError> {
    oxidizemath::medicine::win_ratio::cohort_io::load_and_analyze_cohort(
        source_name,
        content,
        sig_alpha,
        horizon,
    )
    .map_err(|e| crate::GuiError::from(map_clinical_err(e)))
}

/// Re-evaluates an already parsed two-arm cohort under updated significance $\alpha$ or censoring horizon.
pub fn evaluate_loaded_cohort(
    source_name: String,
    treatment: Vec<CohortPatient>,
    control: Vec<CohortPatient>,
    sig_alpha: f64,
    horizon: Option<f64>,
) -> Result<LoadedCohortAnalysis, crate::GuiError> {
    oxidizemath::medicine::win_ratio::cohort_io::evaluate_loaded_cohort(
        source_name,
        treatment,
        control,
        sig_alpha,
        horizon,
    )
    .map_err(|e| crate::GuiError::from(map_clinical_err(e)))
}
