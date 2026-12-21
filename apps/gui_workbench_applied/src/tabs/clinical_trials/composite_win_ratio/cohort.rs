//! Thin GUI shim delegating composite cohort parsing to
//! `oxidizemath::medicine::win_ratio::composite_io`, while keeping UI slider bounds and presets.

use oxidizemath::medicine::clinical_trials::types::ClinicalTrialError;
pub use oxidizemath::medicine::win_ratio::composite_io::{
    ComparatorKind, ParsedCompositeCohort, DEFAULT_COHORT_CSV, MAX_THRESHOLD,
};

/// Minimum Weibull scale parameter (`lambda1`, `lambda2`).
pub const MIN_WEIBULL_LAMBDA: f64 = 0.01;
/// Maximum Weibull scale parameter (`lambda1`, `lambda2`).
pub const MAX_WEIBULL_LAMBDA: f64 = 2.0;
/// Minimum Weibull correlation shape parameter (`alpha`).
pub const MIN_WEIBULL_ALPHA: f64 = 0.10;
/// Maximum Weibull correlation shape parameter (`alpha <= 1.0`).
pub const MAX_WEIBULL_ALPHA: f64 = 1.0;
/// Minimum treatment hazard multiplier (`theta`).
pub const MIN_WEIBULL_THETA: f64 = 0.10;
/// Maximum treatment hazard multiplier (`theta`).
pub const MAX_WEIBULL_THETA: f64 = 5.0;
/// Minimum censoring horizon `c_max` for `PR(c)` curves.
pub const MIN_HORIZON_C: f64 = 1.0;
/// Maximum censoring horizon `c_max` for `PR(c)` curves.
pub const MAX_HORIZON_C: f64 = 50.0;
/// Minimum sample count along `c in [c_min, c_max]`.
pub const MIN_PRC_SAMPLES: usize = 16;
/// Default sample count along `c in [c_min, c_max]`.
pub const DEFAULT_PRC_SAMPLES: usize = 48;
/// Maximum sample count along `c in [c_min, c_max]`.
pub const MAX_PRC_SAMPLES: usize = 128;

/// Subject pairing scheme between `Treatment` and `Control` arms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PairingMode {
    /// All-pairs Cartesian comparison (`UnmatchedPairing`).
    Unmatched,
    /// 1:1 index-matched pair comparison (`MatchedPairing`, requires equal arm sizes).
    Matched,
}

impl PairingMode {
    /// Human-readable pairing label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Unmatched => "Unmatched (All-Pairs)",
            Self::Matched => "Matched Pairs (1:1)",
        }
    }
}

/// Active plot visualization mode in `WinRatioTool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum WinRatioPlotMode {
    /// Parametric `BivariateWeibullModel` survival and `ProbabilityWinRatioContext` `PR(c)` curves.
    WeibullPrc,
    /// Empirical composite tier cumulative Win Ratio and win/loss attribution profile.
    EmpiricalHierarchy,
}

/// Parses a comma- or tab-delimited composite cohort string, enforcing `MAX_ITERATIONS` (`5000`).
#[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn parse_composite_cohort(
    raw_text: &str,
    derive_bmi_tier3: bool,
) -> Result<ParsedCompositeCohort, crate::GuiError> {
    oxidizemath::medicine::win_ratio::composite_io::parse_composite_cohort(
        raw_text,
        derive_bmi_tier3,
    )
    .map_err(|e| match e {
        ClinicalTrialError::InvalidData(msg) => crate::GuiError::from(msg),
        other => crate::GuiError::from(other.to_string()),
    })
}

/// Starter preset JSON payload for composite empirical hierarchy analysis.
pub const COMPOSITE_STARTER_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Cardiovascular Composite Hierarchy",
    "domain": "clinical_trials",
    "timestamp": "2026-11-20T00:00:00Z"
  },
  "config": {
    "weibull_theta": 0.65,
    "weibull_lambda1": 0.10,
    "weibull_lambda2": 0.22,
    "weibull_alpha": 0.80,
    "horizon_c": 12.0,
    "prc_samples": 48,
    "pairing_mode": "Unmatched",
    "tier1_kind": "HigherIsBetter",
    "tier2_kind": "LowerIsBetter",
    "tier3_kind": { "Threshold": { "threshold": 5.0 } },
    "derive_bmi_tier3": false,
    "ttest_tier_index": 2,
    "ttest_alpha": 0.05,
    "treat_weight_kg": 73.0,
    "treat_height_m": 1.76,
    "ctrl_weight_kg": 81.0,
    "ctrl_height_m": 1.74,
    "plot_mode": "EmpiricalHierarchy",
    "cohort_text": "Treatment, 950.0, 0.0, 80.0\nTreatment, 890.0, 1.0, 75.0\nTreatment, 780.0, 1.0, 71.0\nTreatment, 950.0, 0.0, 84.0\nControl, 420.0, 3.0, 55.0\nControl, 540.0, 2.0, 59.0\nControl, 950.0, 2.0, 64.0\nControl, 610.0, 2.0, 61.0"
  }
}"#;

/// Starter preset JSON payload for parametric `BivariateWeibullModel` `PR(c)` exploration.
pub const WEIBULL_PRC_STARTER_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Bivariate Weibull PR(c) Integral",
    "domain": "clinical_trials",
    "timestamp": "2026-11-20T00:00:00Z"
  },
  "config": {
    "weibull_theta": 0.55,
    "weibull_lambda1": 0.12,
    "weibull_lambda2": 0.25,
    "weibull_alpha": 0.75,
    "horizon_c": 16.0,
    "prc_samples": 64,
    "pairing_mode": "Unmatched",
    "tier1_kind": "HigherIsBetter",
    "tier2_kind": "LowerIsBetter",
    "tier3_kind": { "Threshold": { "threshold": 4.0 } },
    "derive_bmi_tier3": false,
    "ttest_tier_index": 2,
    "ttest_alpha": 0.05,
    "treat_weight_kg": 74.0,
    "treat_height_m": 1.75,
    "ctrl_weight_kg": 82.0,
    "ctrl_height_m": 1.74,
    "plot_mode": "WeibullPrc",
    "cohort_text": "Treatment, 920.0, 0.0, 78.0\nTreatment, 880.0, 1.0, 74.0\nTreatment, 760.0, 1.0, 69.0\nControl, 410.0, 3.0, 54.0\nControl, 530.0, 2.0, 58.0\nControl, 920.0, 2.0, 65.0"
  }
}"#;

// [cite:win_ratio]
// [cite:clinical_trials_statistics]
