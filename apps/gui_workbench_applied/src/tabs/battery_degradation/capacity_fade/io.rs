//! Bounded lab `.csv` cycling-log parser shim and Levenberg-Marquardt calibration driver
//! for [`super::CapacityFadeTool`].

// [cite:battery_degradation]

use super::CapacityFadeTool;
pub use oxidizemath::engineering::battery_degradation::io::{
    MAX_CALIBRATION_CSV_BYTES, MAX_CALIBRATION_CSV_ROWS,
};
use oxidizemath::engineering::battery_degradation::DepthOfDischarge;

/// Summary of the most recent Levenberg-Marquardt CSV calibration run.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibratedLabSummary {
    /// Source file label.
    pub source_name: String,
    /// Fitted $N_{70}$ cycles at calibration test conditions.
    pub fitted_n70_cycles: f64,
    /// Fitted stretched exponent $z \in [0.1, 2.0]$.
    pub fitted_exponent_z: f64,
    /// Root-mean-square state-of-health residual.
    pub rmse: f64,
    /// Coefficient of determination $R^2$.
    pub r_squared: f64,
    /// Count of finite `(cycles, capacity)` observations used.
    pub sample_count: usize,
}

/// Parses up to [`MAX_CALIBRATION_CSV_ROWS`] finite `(cycles, soh_fraction)` rows after stripping any UTF-8 BOM.
#[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn parse_calibration_csv(raw: &str) -> Result<Vec<[f64; 2]>, crate::GuiError> {
    oxidizemath::engineering::battery_degradation::io::parse_calibration_csv(raw)
        .map_err(|e| crate::GuiError::from(e.to_string()))
}

impl CapacityFadeTool {
    /// Parses `csv_text` and runs Levenberg-Marquardt fitting; retains all prior parameters on failure.
    pub fn import_calibration_csv(
        &mut self,
        source_name: &str,
        csv_text: &str,
    ) -> Result<CalibratedLabSummary, crate::GuiError> {
        let samples = parse_calibration_csv(csv_text)?;
        if self.dod <= 0.0 {
            return Err("Set Depth of Discharge > 0% before calibrating cycling logs".into());
        }
        let dod = DepthOfDischarge::new_clamped(self.dod);
        let fit = self
            .active_model()
            .calibrate_from_cycles(&samples, dod)
            .map_err(|e| format!("Levenberg-Marquardt calibration failed: {e}"))?;

        self.calibrated_alpha = Some(fit.model.alpha());
        self.exponent_z = fit.fitted_exponent_z;
        let max_csv_cyc = samples.iter().fold(0.0_f64, |acc, &[c, _]| acc.max(c));
        self.cycles_to_simulate = self
            .cycles_to_simulate
            .max((max_csv_cyc * 1.15).clamp(100.0, 10_000.0));
        self.lab_samples = samples;

        let summary = CalibratedLabSummary {
            source_name: source_name.to_string(),
            fitted_n70_cycles: fit.fitted_n70_cycles,
            fitted_exponent_z: fit.fitted_exponent_z,
            rmse: fit.rmse,
            r_squared: fit.r_squared,
            sample_count: fit.sample_count,
        };
        self.last_fit = Some(summary.clone());
        Ok(summary)
    }

    pub(crate) fn poll_dialog_channels(&mut self) {
        if let Some(open_res) = self.dialogs.poll_open() {
            match open_res {
                Ok((name, text)) => match self.import_calibration_csv(&name, &text) {
                    Ok(summary) => {
                        self.io_status = Some((
                            false,
                            format!(
                                "Fitted {} rows from {} (RMSE {:.4}, z={:.3})",
                                summary.sample_count, name, summary.rmse, summary.fitted_exponent_z
                            ),
                        ));
                    }
                    Err(err) => self.io_status = Some((true, String::from(err))),
                },
                Err(err) => self.io_status = Some((true, err)),
            }
        }
        if let Some(save_res) = self.dialogs.poll_save() {
            match save_res {
                Ok(msg) => self.io_status = Some((false, msg)),
                Err(err) => self.io_status = Some((true, err)),
            }
        }
    }
}
