//! Headless CSV and JSON return-series parser, SPD sample correlation calibrator,
//! and Ornstein-Uhlenbeck mean-reversion estimator for portfolio analytics.

// [cite:quantitative_finance]

use crate::finance::copula::CorrelationMatrix;
use engine_linalg::DenseMatrix as DMatrix;
use oxidize_core::export::{BoundedDelimitedReader, strip_utf8_bom};
use pure_math::pure_math::statistics::ou_process::estimate_ou_params;
use thiserror::Error;

/// Maximum permitted raw UTF-8 byte length for return-series imports (`2 MiB`).
pub const MAX_IMPORT_BYTES: usize = 2 * 1024 * 1024;
/// Maximum number of return-series observation rows accepted per import.
pub const MAX_IMPORT_ROWS: usize = 10_000;
/// Maximum number of asset columns supported in a portfolio workbench import.
pub const MAX_WORKBENCH_ASSETS: usize = 12;
const ANNUALIZATION_PERIODS: f64 = 252.0;

/// Errors returned while parsing or calibrating empirical portfolio return series.
#[derive(Debug, Clone, PartialEq, Error, math_diagnostics::Diagnostic)]
pub enum PortfolioIoError {
    /// Raw return-series payload exceeded [`MAX_IMPORT_BYTES`].
    #[error("Return series file exceeds 2 MiB limit ({actual_bytes} bytes > {max_bytes} bytes)")]
    PayloadTooLarge {
        /// Maximum permitted byte length.
        max_bytes: usize,
        /// Actual byte length supplied.
        actual_bytes: usize,
    },
    /// Malformed CSV/JSON structure, invalid numeric cell, or out-of-range dimensions.
    #[error("{0}")]
    InvalidPayload(String),
}

/// Annualized drift, volatility, and marginal exceedance configuration for one portfolio asset.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssetConfig {
    /// Asset display label.
    pub label: String,
    /// Annualized expected return $\mu$.
    pub mu: f64,
    /// Annualized return volatility $\sigma$.
    pub sigma: f64,
    /// Marginal positive-return or event probability $u \in (0, 1)$.
    pub marginal_u: f64,
}

impl AssetConfig {
    /// Creates a default benchmark asset leg for index `index`.
    #[must_use]
    pub fn benchmark_leg(index: usize) -> Self {
        Self {
            label: format!("Asset {}", index + 1),
            mu: 0.12,
            sigma: 0.20,
            marginal_u: 0.55,
        }
    }

    /// Returns `true` when all numeric parameters are finite.
    #[must_use]
    pub fn has_finite_fields(&self) -> bool {
        self.mu.is_finite() && self.sigma.is_finite() && self.marginal_u.is_finite()
    }

    /// Clamps asset parameters into safe numerical workbench bounds in place.
    pub fn clamp_in_place(&mut self, idx: usize) {
        if self.label.trim().is_empty() || self.label.len() > 32 {
            self.label = format!("Asset {}", idx + 1);
        }
        self.mu = if self.mu.is_finite() {
            self.mu.clamp(-0.95, 2.50)
        } else {
            0.12
        };
        self.sigma = if self.sigma.is_finite() {
            self.sigma.clamp(0.01, 2.50)
        } else {
            0.20
        };
        self.marginal_u = if self.marginal_u.is_finite() {
            self.marginal_u.clamp(0.001, 0.999)
        } else {
            0.55
        };
    }
}

/// Summary of an imported empirical return-series dataset.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportedDatasetSummary {
    /// Source filename or label.
    pub source_name: String,
    /// Number of return observation rows parsed.
    pub row_count: usize,
    /// Asset column headers.
    pub column_names: Vec<String>,
    /// Equal-weight portfolio negative returns (losses) per observation.
    pub equal_weight_losses: Vec<f64>,
    /// Parsed multi-asset return matrix (`rows x cols`).
    #[serde(default)]
    pub return_rows: Vec<Vec<f64>>,
    /// Calibrated Ornstein-Uhlenbeck `(mu, theta, sigma)` parameters on the primary series, if feasible.
    pub ou_calibrated: Option<(f64, f64, f64)>,
}

/// Calibrated multi-asset portfolio parameters derived from an empirical return series.
#[derive(Debug, Clone)]
pub struct CalibratedReturnsData {
    /// Per-asset annualized return, volatility, and marginal positive-return rate.
    pub assets: Vec<AssetConfig>,
    /// Strictly positive-definite upper-triangular sample correlation entries.
    pub corr_upper: Vec<f64>,
    /// Clamped mean pairwise sample correlation $\bar{\rho}$.
    pub mean_rho: f64,
    /// Dataset summary and raw parsed return matrix.
    pub summary: ImportedDatasetSummary,
}

#[derive(serde::Deserialize)]
struct JsonReturnEnvelope {
    #[serde(default)]
    columns: Vec<String>,
    returns: Vec<Vec<f64>>,
}

/// Calibrates Ornstein-Uhlenbeck `(mu, theta, sigma)` parameters from a 1D return series.
#[must_use]
pub fn calibrate_ou_from_returns(returns: &[f64], dt: f64) -> Option<(f64, f64, f64)> {
    if returns.len() < 4 {
        return None;
    }
    let est = estimate_ou_params(returns, dt).ok()?;
    Some((est.mu.value(), est.theta.value(), est.sigma.value()))
}

/// Parses a CSV or JSON return-series payload and calibrates asset moments, SPD correlations, and OU parameters.
pub fn parse_return_series_payload(
    filename: &str,
    raw: &str,
    dt: f64,
) -> Result<CalibratedReturnsData, PortfolioIoError> {
    if raw.len() > MAX_IMPORT_BYTES {
        return Err(PortfolioIoError::PayloadTooLarge {
            max_bytes: MAX_IMPORT_BYTES,
            actual_bytes: raw.len(),
        });
    }
    let clean = strip_utf8_bom(raw).trim();
    if clean.is_empty() {
        return Err(PortfolioIoError::InvalidPayload(
            "Return series file is empty".into(),
        ));
    }
    let is_json = filename.to_ascii_lowercase().ends_with(".json")
        || clean.starts_with('{')
        || clean.starts_with('[');
    let (headers, rows) = if is_json {
        parse_json_matrix(clean)?
    } else {
        parse_csv_matrix(clean)?
    };
    Ok(calibrate_from_matrix(filename, headers, &rows, dt))
}

fn parse_json_matrix(clean: &str) -> Result<(Vec<String>, Vec<Vec<f64>>), PortfolioIoError> {
    if clean.starts_with('{') {
        let env: JsonReturnEnvelope = serde_json::from_str(clean).map_err(|e| {
            PortfolioIoError::InvalidPayload(format!("Invalid JSON return object: {e}"))
        })?;
        validate_matrix_dims(env.columns, env.returns)
    } else {
        let rows: Vec<Vec<f64>> = serde_json::from_str(clean).map_err(|e| {
            PortfolioIoError::InvalidPayload(format!("Invalid JSON return array: {e}"))
        })?;
        validate_matrix_dims(Vec::new(), rows)
    }
}

fn parse_csv_matrix(clean: &str) -> Result<(Vec<String>, Vec<Vec<f64>>), PortfolioIoError> {
    let parsed_rows = BoundedDelimitedReader::new()
        .with_max_rows(MAX_IMPORT_ROWS + 2)
        .parse_rows(clean)
        .map_err(|e| PortfolioIoError::InvalidPayload(e.to_string()))?;
    let Some((first_row, rest_rows)) = parsed_rows.split_first() else {
        return Err(PortfolioIoError::InvalidPayload(
            "CSV contains no rows".into(),
        ));
    };
    let first_cells: Vec<&str> = first_row.fields.iter().map(String::as_str).collect();
    let first_all_num = first_cells.iter().all(|c| c.parse::<f64>().is_ok());

    let mut headers = Vec::new();
    let mut rows = Vec::new();
    let mut skip_first_col = false;

    if first_all_num {
        rows.push(parse_numeric_cells(&first_cells)?);
    } else {
        headers = first_row.fields.clone();
    }

    for parsed in rest_rows {
        if rows.len() >= MAX_IMPORT_ROWS {
            return Err(PortfolioIoError::InvalidPayload(format!(
                "Return series exceeds {MAX_IMPORT_ROWS} row limit"
            )));
        }
        let cells: Vec<&str> = parsed.fields.iter().map(String::as_str).collect();
        if rows.is_empty() && cells.len() >= 2 && cells[0].parse::<f64>().is_err() {
            skip_first_col = true;
            if headers.len() == cells.len() {
                headers.remove(0);
            }
        }
        let slice = if skip_first_col {
            &cells[1..]
        } else {
            &cells[..]
        };
        let parsed_nums = parse_numeric_cells(slice).map_err(|e| {
            PortfolioIoError::InvalidPayload(format!("Row {}: {e}", parsed.line_number))
        })?;
        rows.push(parsed_nums);
    }
    validate_matrix_dims(headers, rows)
}

fn parse_numeric_cells(cells: &[&str]) -> Result<Vec<f64>, PortfolioIoError> {
    if cells.is_empty() {
        return Err(PortfolioIoError::InvalidPayload("Empty row".into()));
    }
    let mut vals = Vec::with_capacity(cells.len());
    for cell in cells {
        let v: f64 = cell.parse().map_err(|_| {
            PortfolioIoError::InvalidPayload(format!("Non-numeric return value '{cell}'"))
        })?;
        if !v.is_finite() {
            return Err(PortfolioIoError::InvalidPayload(
                "Return series contains non-finite values".into(),
            ));
        }
        vals.push(v);
    }
    Ok(vals)
}

fn validate_matrix_dims(
    mut headers: Vec<String>,
    rows: Vec<Vec<f64>>,
) -> Result<(Vec<String>, Vec<Vec<f64>>), PortfolioIoError> {
    if rows.len() < 3 {
        return Err(PortfolioIoError::InvalidPayload(format!(
            "At least 3 return observations are required (got {})",
            rows.len()
        )));
    }
    if rows.len() > MAX_IMPORT_ROWS {
        return Err(PortfolioIoError::InvalidPayload(format!(
            "Return series exceeds {MAX_IMPORT_ROWS} row limit (got {})",
            rows.len()
        )));
    }
    let cols = rows[0].len();
    if !(1..=MAX_WORKBENCH_ASSETS).contains(&cols) {
        return Err(PortfolioIoError::InvalidPayload(format!(
            "Return series must have 1..={MAX_WORKBENCH_ASSETS} asset columns (got {cols})"
        )));
    }
    if rows
        .iter()
        .any(|r| r.len() != cols || r.iter().any(|v| !v.is_finite()))
    {
        return Err(PortfolioIoError::InvalidPayload(
            "All return rows must have consistent length and finite numbers".into(),
        ));
    }
    if headers.len() != cols {
        headers = (0..cols).map(|i| format!("Asset {}", i + 1)).collect();
    }
    Ok((headers, rows))
}

fn sample_means_and_covariance(rows: &[Vec<f64>], cols: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let t_len = rows.len() as f64;
    let mut means = vec![0.0; cols];
    for r in rows {
        for (c, &v) in r.iter().enumerate() {
            means[c] += v / t_len;
        }
    }
    let mut cov = vec![vec![0.0; cols]; cols];
    for r in rows {
        for i in 0..cols {
            for j in i..cols {
                cov[i][j] += (r[i] - means[i]) * (r[j] - means[j]) / (t_len - 1.0);
            }
        }
    }
    (means, cov)
}

fn calibrate_from_matrix(
    filename: &str,
    headers: Vec<String>,
    rows: &[Vec<f64>],
    dt: f64,
) -> CalibratedReturnsData {
    let t_len = rows.len() as f64;
    let cols = headers.len();
    let (means, cov) = sample_means_and_covariance(rows, cols);

    let mut assets = Vec::with_capacity(cols);
    for c in 0..cols {
        let pos_rate = rows.iter().filter(|r| r[c] > 0.0).count() as f64 / t_len;
        let ann_mu = (means[c] * ANNUALIZATION_PERIODS).clamp(-0.90, 2.40);
        let ann_sig = (cov[c][c].max(1e-8).sqrt() * ANNUALIZATION_PERIODS.sqrt()).clamp(0.02, 2.40);
        assets.push(AssetConfig {
            label: headers[c].chars().take(28).collect(),
            mu: ann_mu,
            sigma: ann_sig,
            marginal_u: pos_rate.clamp(0.05, 0.95),
        });
    }
    let (corr_upper, mean_rho) = build_spd_sample_correlation(&cov, cols);
    let eq_losses: Vec<f64> = rows
        .iter()
        .map(|r| -(r.iter().sum::<f64>() / (cols as f64)))
        .collect();
    let primary_series: Vec<f64> = rows.iter().map(|r| r[0]).collect();
    let ou_calibrated = calibrate_ou_from_returns(&primary_series, dt);

    CalibratedReturnsData {
        assets,
        corr_upper,
        mean_rho,
        summary: ImportedDatasetSummary {
            source_name: filename.to_string(),
            row_count: rows.len(),
            column_names: headers,
            equal_weight_losses: eq_losses,
            return_rows: rows.to_vec(),
            ou_calibrated,
        },
    }
}

fn build_spd_sample_correlation(cov: &[Vec<f64>], cols: usize) -> (Vec<f64>, f64) {
    if cols <= 1 {
        return (Vec::new(), 0.0);
    }
    let mut raw_mat = DMatrix::identity(cols, cols);
    let mut sum_rho = 0.0;
    let mut pairs = 0_usize;
    for i in 0..cols {
        for j in (i + 1)..cols {
            let denom = (cov[i][i].max(1e-12) * cov[j][j].max(1e-12)).sqrt();
            let r_ij = (cov[i][j] / denom).clamp(-0.98, 0.98);
            raw_mat[(i, j)] = r_ij;
            raw_mat[(j, i)] = r_ij;
            sum_rho += r_ij;
            pairs += 1;
        }
    }
    let mut valid_mat = raw_mat.clone();
    for shrink in [0.0, 0.01, 0.05, 0.15, 0.35] {
        let mut candidate = &raw_mat * (1.0 - shrink);
        for d in 0..cols {
            candidate[(d, d)] = 1.0;
        }
        if CorrelationMatrix::new(candidate.clone()).is_ok() {
            valid_mat = candidate;
            break;
        }
    }
    let mut upper = Vec::with_capacity(pairs);
    for i in 0..cols {
        for j in (i + 1)..cols {
            upper.push(valid_mat[(i, j)]);
        }
    }
    let mean_rho = (sum_rho / (pairs as f64)).clamp(-0.90, 0.95);
    (upper, mean_rho)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_csv_and_json_return_series() {
        let csv = "date,SPY,TLT\n2026-01-01,0.01,-0.005\n2026-01-02,-0.02,0.01\n2026-01-03,0.015,-0.002\n2026-01-04,0.005,0.003\n";
        let cal = parse_return_series_payload("returns.csv", csv, 1.0 / 252.0).expect("csv ok");
        assert_eq!(cal.assets.len(), 2);
        assert_eq!(cal.assets[0].label, "SPY");
        assert_eq!(cal.corr_upper.len(), 1);

        let json =
            r#"{"columns":["A","B"],"returns":[[0.01,0.02],[-0.01,0.0],[0.02,0.01],[0.0,0.01]]}"#;
        let cal_json =
            parse_return_series_payload("returns.json", json, 1.0 / 252.0).expect("json ok");
        assert_eq!(cal_json.summary.row_count, 4);
    }
}
