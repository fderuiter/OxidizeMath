//! Bounded empirical cycling `.csv` parser and headless Levenberg-Marquardt
//! calibration helpers for [`ElectrochemicalAgingModel`].

// [cite:battery_degradation]

use super::{BatteryError, CalibratedAgingFit, DepthOfDischarge, ElectrochemicalAgingModel};
use oxidize_core::export::strip_utf8_bom;

/// Maximum finite `(cycles, capacity)` rows imported from a lab `.csv` file.
pub const MAX_CALIBRATION_CSV_ROWS: usize = 2_000;

/// Maximum raw UTF-8 byte size (`8 MiB`) accepted for cycling `.csv` files.
pub const MAX_CALIBRATION_CSV_BYTES: usize = 8 * 1_048_576;

fn parse_csv_pair(line: &str) -> Result<Option<[f64; 2]>, BatteryError> {
    let mut cols = line.split([',', ';', '\t']).map(str::trim);
    let Some(c0) = cols.next() else {
        return Ok(None);
    };
    let Some(c1) = cols.next() else {
        return Err(BatteryError::InvalidCsvPayload(format!(
            "Expected two columns (cycles, capacity) in '{line}'"
        )));
    };
    let x = c0
        .parse::<f64>()
        .map_err(|_| BatteryError::InvalidCsvPayload(format!("Invalid cycle number '{c0}'")))?;
    let y = c1
        .trim_end_matches('%')
        .trim()
        .parse::<f64>()
        .map_err(|_| BatteryError::InvalidCsvPayload(format!("Invalid capacity value '{c1}'")))?;
    if !x.is_finite() || !y.is_finite() {
        return Ok(None);
    }
    if x < 0.0 {
        return Err(BatteryError::InvalidCsvPayload(
            "Cycle counts in CSV must be non-negative".into(),
        ));
    }
    Ok(Some([x, y]))
}

fn looks_like_header(line: &str) -> bool {
    line.chars()
        .any(|ch| ch.is_ascii_alphabetic() && ch != 'e' && ch != 'E')
}

fn normalize_and_validate_soh_rows(mut rows: Vec<[f64; 2]>) -> Result<Vec<[f64; 2]>, BatteryError> {
    if rows.len() < 3 {
        return Err(BatteryError::InvalidCsvPayload(format!(
            "Calibration requires at least 3 finite (cycles, SOH) rows; found {}",
            rows.len()
        )));
    }
    let all_percent_scale = rows.iter().all(|&[_, y]| (1.2001..=120.0).contains(&y));
    if all_percent_scale {
        for row in &mut rows {
            row[1] *= 0.01;
        }
    }
    for &[_, y] in &rows {
        if !(0.0..=1.2).contains(&y) {
            return Err(BatteryError::InvalidCsvPayload(format!(
                "SOH value {y:.4} lies outside valid fraction [0.0, 1.2] (or [0, 120]%)"
            )));
        }
    }
    Ok(rows)
}

/// Parses up to [`MAX_CALIBRATION_CSV_ROWS`] finite `(cycles, soh_fraction)` rows after stripping any UTF-8 BOM.
///
/// Accepts comma, semicolon, or tab delimiters, optional `#` comments, an optional header row,
/// and either fractional `[0.0, 1.2]` or percentage `[0, 120]%` state-of-health values.
///
/// # Example
///
/// ```rust
/// use domain_engineering::engineering::battery_degradation::io::parse_calibration_csv;
///
/// let csv = "cycles,soh\n0,100%\n500,89%\n1000,82%\n";
/// let rows = parse_calibration_csv(csv).expect("valid cycling CSV");
/// assert_eq!(rows.len(), 3);
/// assert!((rows[0][1] - 1.0).abs() < 1e-12);
/// ```
pub fn parse_calibration_csv(raw: &str) -> Result<Vec<[f64; 2]>, BatteryError> {
    if raw.len() > MAX_CALIBRATION_CSV_BYTES {
        return Err(BatteryError::InvalidCsvPayload(
            "Cycling CSV exceeds 8 MiB client-side safety limit".into(),
        ));
    }
    let clean = strip_utf8_bom(raw);
    let mut rows = Vec::new();
    let mut checked_header = false;

    for raw_line in clean.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if !checked_header {
            checked_header = true;
            if looks_like_header(line) {
                continue;
            }
        }
        if let Some(pair) = parse_csv_pair(line)? {
            rows.push(pair);
            if rows.len() >= MAX_CALIBRATION_CSV_ROWS {
                break;
            }
        }
    }

    normalize_and_validate_soh_rows(rows)
}

/// Parses empirical cycling CSV text and calibrates an [`ElectrochemicalAgingModel`] at `dod`.
pub fn calibrate_from_csv(
    model: &ElectrochemicalAgingModel,
    csv_text: &str,
    dod: DepthOfDischarge,
) -> Result<CalibratedAgingFit, BatteryError> {
    let samples = parse_calibration_csv(csv_text)?;
    Ok(model.calibrate_from_cycles(&samples, dod)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engineering::battery_degradation::ChemistryPreset;

    #[test]
    fn parses_bom_percent_and_calibrates_model() {
        let csv = "\u{feff}cycles,soh_pct\n0,100%\n250,94%\n500,89%\n1000,82%\n1500,76%\n";
        let rows = parse_calibration_csv(csv).expect("valid cycling CSV");
        assert_eq!(rows.len(), 5);
        assert!((rows[0][1] - 1.0).abs() < 1e-12);
        assert!((rows[4][1] - 0.76).abs() < 1e-12);

        let model = ElectrochemicalAgingModel::from_preset(ChemistryPreset::Nmc811);
        let fit = calibrate_from_csv(&model, csv, DepthOfDischarge::new_clamped(60.0))
            .expect("LM calibration succeeds");
        assert_eq!(fit.sample_count, 5);
        assert!(fit.fitted_n70_cycles.is_finite() && fit.fitted_n70_cycles > 0.0);
        assert!(fit.rmse < 0.05);
    }

    #[test]
    fn rejects_negative_cycles_and_insufficient_rows() {
        assert!(parse_calibration_csv("-10,0.9\n100,0.8\n200,0.7\n").is_err());
        assert!(parse_calibration_csv("0,1.0\n100,0.9\n").is_err());
    }
}
