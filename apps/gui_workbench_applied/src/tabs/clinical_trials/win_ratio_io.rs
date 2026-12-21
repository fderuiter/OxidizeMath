//! Thin GUI shim delegating multi-tier cohort parsing and waterfall formatting to
//! `oxidizemath::medicine::win_ratio::waterfall_io`, while keeping local file dialogs in GUI.

use crate::web_io::{
    spawn_open_file_dialog, spawn_save_as_file_dialog, FileDialogChannel, OpenDialogConfig,
    SaveAsDialogConfig,
};
use oxidizemath::medicine::clinical_trials::types::ClinicalTrialError;
pub use oxidizemath::medicine::win_ratio::waterfall_io::{
    format_waterfall_csv, format_waterfall_json, CohortEvaluation, PairingMode, ParsedCohort,
    TierComparatorKind, TierSpec, MAX_WIN_RATIO_TIERS,
};

pub use super::win_ratio_weibull::{
    evaluate_weibull_simulator, WeibullEvaluation, WeibullSimConfig,
};

const COHORT_OPEN_CONFIG: OpenDialogConfig = OpenDialogConfig {
    filter_name: "Clinical Cohort (*.csv, *.tsv, *.txt)",
    extensions: &["csv", "tsv", "txt"],
    accept: ".csv,.tsv,.txt,text/csv,text/tab-separated-values,text/plain",
    read_error_prefix: "Failed to read cohort file",
};

const CSV_SAVE_CONFIG: SaveAsDialogConfig = SaveAsDialogConfig {
    filter_name: "CSV Table (*.csv)",
    extensions: &["csv"],
    fallback_filename: "win_ratio_waterfall.csv",
    write_error_prefix: "Failed to save CSV summary",
};

const JSON_SAVE_CONFIG: SaveAsDialogConfig = SaveAsDialogConfig {
    filter_name: "JSON Summary (*.json)",
    extensions: &["json"],
    fallback_filename: "win_ratio_waterfall.json",
    write_error_prefix: "Failed to save JSON summary",
};

/// Active visualization mode inside [`super::win_ratio_workbench::WinRatioWorkbenchTool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum WinRatioView {
    /// Empirical cohort tier waterfall `BarChart`.
    CohortWaterfall,
    /// Analytical `BivariateWeibullModel` survival and probability win-ratio curves.
    WeibullSimulator,
}

fn map_clinical_err(err: ClinicalTrialError) -> crate::GuiError {
    match err {
        ClinicalTrialError::InvalidData(msg) => crate::GuiError::from(msg),
        other => crate::GuiError::from(other.to_string()),
    }
}

/// Parses two-arm multi-tier CSV or TSV text into a [`ParsedCohort`].
#[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn parse_win_ratio_cohort(raw: &str) -> Result<ParsedCohort, crate::GuiError> {
    oxidizemath::medicine::win_ratio::waterfall_io::parse_win_ratio_cohort(raw)
        .map_err(map_clinical_err)
}

/// Evaluates hierarchical tier counts, sample win-loss counts, and 95% CI statistics.
pub fn evaluate_cohort(
    cohort: &ParsedCohort,
    tier_specs: &[TierSpec],
    pairing: PairingMode,
) -> Result<CohortEvaluation, crate::GuiError> {
    oxidizemath::medicine::win_ratio::waterfall_io::evaluate_cohort(cohort, tier_specs, pairing)
        .map_err(map_clinical_err)
}

/// Non-blocking file open/save channel state for cohort imports and table downloads.
#[derive(Default)]
pub struct FileDialogChannels {
    open_rx: FileDialogChannel<Result<(String, String), String>>,
    save_rx: FileDialogChannel<Result<String, String>>,
    /// Most recent file I/O status banner message (`is_error`, `message`).
    pub status: Option<(bool, String)>,
}

impl FileDialogChannels {
    /// Opens a local CSV or TSV cohort file dialog.
    pub fn trigger_open_cohort(&mut self) {
        spawn_open_file_dialog(self.open_rx.start(), COHORT_OPEN_CONFIG, |path| {
            path.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "cohort.csv".to_string())
        });
    }

    /// Triggers a CSV download/save-as dialog.
    pub fn trigger_save_csv(&mut self, default_filename: &str, content: String) {
        self.trigger_save(CSV_SAVE_CONFIG, default_filename, content);
    }

    /// Triggers a JSON download/save-as dialog.
    pub fn trigger_save_json(&mut self, default_filename: &str, content: String) {
        self.trigger_save(JSON_SAVE_CONFIG, default_filename, content);
    }

    fn trigger_save(&mut self, cfg: SaveAsDialogConfig, default_filename: &str, content: String) {
        spawn_save_as_file_dialog(
            self.save_rx.start(),
            cfg,
            default_filename,
            content,
            |path, fallback| {
                path.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| fallback.to_string())
            },
        );
    }

    /// Polls pending open/save channels and returns newly loaded file `(filename, text)` if ready.
    pub fn poll(&mut self) -> Option<(String, String)> {
        let mut loaded = None;
        if let Some(res) = self.open_rx.poll() {
            match res {
                Ok((name, content)) => {
                    self.status = Some((false, format!("Loaded {name}")));
                    loaded = Some((name, content));
                }
                Err(err) => self.status = Some((true, err)),
            }
        }
        if let Some(res) = self.save_rx.poll() {
            match res {
                Ok(name) => self.status = Some((false, format!("Saved {name}"))),
                Err(err) => self.status = Some((true, err)),
            }
        }
        loaded
    }
}

// [cite:win_ratio]
