//! Bounded `.csv`, `.tsv`, and `.json` point-cloud import and persistence interval export.
// [cite:graph_parameters_rust]

use crate::pure_math::statistics::tda::core::{NdPointCloud, Point2D};
use crate::pure_math::statistics::tda::{
    MAX_TDA_DIMENSION, MAX_TDA_POINTS, RipsInterval, RipsPersistenceResult,
};
use std::fmt::Write as _;
use thiserror::Error;

/// Maximum UTF-8 payload size (`512 KiB`) accepted when importing point clouds.
pub const MAX_IMPORT_BYTES: usize = 524_288;

/// Maximum point count (`250`) supported by Vietoris-Rips persistence import.
pub const MAX_VIETORIS_RIPS_POINTS: usize = MAX_TDA_POINTS;

/// Maximum custom 2D point count (`64`) quantized to 4 decimals for compact URL payloads.
pub const MAX_URL_CUSTOM_POINTS_2D: usize = 64;

/// Typed errors returned when parsing point-cloud payloads or formatting persistence exports.
#[derive(Debug, Clone, PartialEq, Eq, Error, math_diagnostics::Diagnostic)]
pub enum PointCloudIoError {
    /// Input payload exceeded [`MAX_IMPORT_BYTES`].
    #[error(
        "Point-cloud file size ({bytes} bytes) exceeds maximum limit ({MAX_IMPORT_BYTES} bytes)"
    )]
    PayloadTooLarge {
        /// Actual UTF-8 byte length.
        bytes: usize,
    },
    /// Input payload contained no non-whitespace bytes or no data rows.
    #[error("Point-cloud file is empty")]
    EmptyPayload,
    /// Point count exceeded [`MAX_VIETORIS_RIPS_POINTS`].
    #[error("Point count ({count}) exceeds maximum limit ({MAX_VIETORIS_RIPS_POINTS})")]
    PointLimitExceeded {
        /// Observed point count.
        count: usize,
    },
    /// Point dimension was outside `2..=MAX_TDA_DIMENSION`.
    #[error("Line {line} has {columns} columns; expected 2..={MAX_TDA_DIMENSION} coordinates")]
    DimensionOutOfRange {
        /// 1-based line or row number.
        line: usize,
        /// Observed column count.
        columns: usize,
    },
    /// Row had a different coordinate count than the first row.
    #[error("Jagged row at line {line}: expected {expected} columns, got {actual}")]
    JaggedRow {
        /// 1-based line or row number.
        line: usize,
        /// Expected coordinate count.
        expected: usize,
        /// Actual coordinate count.
        actual: usize,
    },
    /// Malformed header, JSON syntax, or invalid/non-finite coordinate.
    #[error("{0}")]
    InvalidFormat(String),
}

/// Validated point cloud parsed from a `.csv`, `.tsv`, or `.json` payload.
#[derive(Clone, Debug)]
pub enum ImportedCloud {
    /// Planar 2D point cloud (`d = 2`).
    Points2D(Vec<Point2D>),
    /// Higher-dimensional Euclidean point cloud (`3 <= d <= 32`).
    PointsNd(NdPointCloud),
}

/// Serializable persistence interval table row for `.csv` and `.json` exports.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct IntervalExportRow {
    /// Homology dimension (`0` for `H_0`, `1` for `H_1`).
    pub dimension: usize,
    /// Exact birth scale.
    pub birth: f64,
    /// Exact death scale, or finite `max_radius` when `is_essential` is `true`.
    pub death: f64,
    /// Persistence lifetime `death - birth`.
    pub persistence: f64,
    /// Whether this homology class survives past the maximum filtration scale.
    pub is_essential: bool,
}

impl From<&RipsInterval> for IntervalExportRow {
    fn from(iv: &RipsInterval) -> Self {
        Self {
            dimension: iv.dimension,
            birth: iv.birth,
            death: iv.death,
            persistence: iv.persistence(),
            is_essential: iv.is_essential,
        }
    }
}

/// Quantizes a coordinate to 4 decimal places (`1e-4` grid) for compact URL encoding.
#[must_use]
pub fn quantize_url_coord(value: f64) -> f64 {
    if !value.is_finite() {
        return value;
    }
    let rounded = (value * 10_000.0).round() / 10_000.0;
    if rounded == 0.0 { 0.0 } else { rounded }
}

/// Parses a `.csv`, `.tsv`, or `.json` point-cloud payload strictly within safety bounds.
pub fn parse_point_cloud_text(
    filename: &str,
    raw: &str,
) -> Result<ImportedCloud, PointCloudIoError> {
    if raw.len() > MAX_IMPORT_BYTES {
        return Err(PointCloudIoError::PayloadTooLarge { bytes: raw.len() });
    }
    let cleaned = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return Err(PointCloudIoError::EmptyPayload);
    }

    let lower = filename.trim().to_ascii_lowercase();
    if lower.ends_with(".json")
        || (!lower.ends_with(".csv") && !lower.ends_with(".tsv") && trimmed.starts_with(['[', '{']))
    {
        parse_json_point_cloud(trimmed)
    } else {
        let delimiter = resolve_delimiter(&lower, trimmed);
        parse_delimited_point_cloud(trimmed, delimiter)
    }
}

fn resolve_delimiter(lower_name: &str, content: &str) -> char {
    if lower_name.ends_with(".tsv") {
        return '\t';
    }
    let first_line = content
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.starts_with('#'))
        .unwrap_or("");
    if first_line.contains('\t') && !first_line.contains(',') {
        '\t'
    } else {
        ','
    }
}

fn parse_delimited_point_cloud(
    content: &str,
    delimiter: char,
) -> Result<ImportedCloud, PointCloudIoError> {
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut expected_dim: Option<usize> = None;

    for (line_idx, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cells: Vec<&str> = line.split(delimiter).map(str::trim).collect();
        if expected_dim.is_none() {
            let dim = validate_dimension_count(cells.len(), line_idx + 1)?;
            expected_dim = Some(dim);
            if is_header_row(&cells)? {
                continue;
            }
        }
        let dim = expected_dim.unwrap_or(2);
        if cells.len() != dim {
            return Err(PointCloudIoError::JaggedRow {
                line: line_idx + 1,
                expected: dim,
                actual: cells.len(),
            });
        }
        if rows.len() >= MAX_VIETORIS_RIPS_POINTS {
            return Err(PointCloudIoError::PointLimitExceeded {
                count: rows.len() + 1,
            });
        }
        rows.push(parse_numeric_cells(&cells, line_idx + 1)?);
    }

    finalize_imported_rows(rows)
}

fn validate_dimension_count(col_count: usize, line_no: usize) -> Result<usize, PointCloudIoError> {
    if !(2..=MAX_TDA_DIMENSION).contains(&col_count) {
        return Err(PointCloudIoError::DimensionOutOfRange {
            line: line_no,
            columns: col_count,
        });
    }
    Ok(col_count)
}

fn is_header_row(cells: &[&str]) -> Result<bool, PointCloudIoError> {
    if cells.iter().any(|c| c.is_empty()) {
        return Err(PointCloudIoError::InvalidFormat(
            "Malformed header or first row: contains empty column cell".to_string(),
        ));
    }
    let numeric_flags: Vec<bool> = cells
        .iter()
        .map(|c| c.parse::<f64>().is_ok_and(f64::is_finite))
        .collect();
    if numeric_flags.iter().all(|&is_num| is_num) {
        Ok(false)
    } else if numeric_flags.iter().all(|&is_num| !is_num) {
        Ok(true)
    } else {
        Err(PointCloudIoError::InvalidFormat(
            "Malformed CSV/TSV header at line 1: mixes numeric and non-numeric cells".to_string(),
        ))
    }
}

fn parse_numeric_cells(cells: &[&str], line_no: usize) -> Result<Vec<f64>, PointCloudIoError> {
    let mut coords = Vec::with_capacity(cells.len());
    for (col_idx, cell) in cells.iter().enumerate() {
        let val = cell.parse::<f64>().map_err(|_| {
            PointCloudIoError::InvalidFormat(format!(
                "Invalid coordinate '{}' at line {line_no}, column {}",
                cell,
                col_idx + 1
            ))
        })?;
        if !val.is_finite() {
            return Err(PointCloudIoError::InvalidFormat(format!(
                "Non-finite coordinate at line {line_no}, column {}",
                col_idx + 1
            )));
        }
        coords.push(val);
    }
    Ok(coords)
}

use super::io_json::parse_json_point_cloud;

pub(super) fn finalize_imported_rows(
    rows: Vec<Vec<f64>>,
) -> Result<ImportedCloud, PointCloudIoError> {
    if rows.is_empty() {
        return Err(PointCloudIoError::EmptyPayload);
    }
    if rows.len() > MAX_VIETORIS_RIPS_POINTS {
        return Err(PointCloudIoError::PointLimitExceeded { count: rows.len() });
    }
    let dim = validate_dimension_count(rows[0].len(), 1)?;
    for (idx, row) in rows.iter().enumerate() {
        if row.len() != dim {
            return Err(PointCloudIoError::JaggedRow {
                line: idx + 1,
                expected: dim,
                actual: row.len(),
            });
        }
        if !row.iter().all(|v| v.is_finite()) {
            return Err(PointCloudIoError::InvalidFormat(format!(
                "Row {} contains non-finite coordinates",
                idx + 1
            )));
        }
    }

    if dim == 2 {
        let mut pts = Vec::with_capacity(rows.len());
        let quantize = rows.len() <= MAX_URL_CUSTOM_POINTS_2D;
        for row in rows {
            let x = if quantize {
                quantize_url_coord(row[0])
            } else {
                row[0]
            };
            let y = if quantize {
                quantize_url_coord(row[1])
            } else {
                row[1]
            };
            pts.push(Point2D::new(x, y));
        }
        Ok(ImportedCloud::Points2D(pts))
    } else {
        NdPointCloud::new(rows)
            .map(ImportedCloud::PointsNd)
            .map_err(|e| PointCloudIoError::InvalidFormat(format!("Invalid N-D point cloud: {e}")))
    }
}

/// Formats persistence intervals as a `.csv` table including finite `max_radius` and `is_essential`.
#[must_use]
pub fn format_intervals_csv(result: &RipsPersistenceResult) -> String {
    let mut csv = String::from("dimension,birth,death,persistence,is_essential\n");
    for iv in &result.intervals {
        let row = IntervalExportRow::from(iv);
        let _ = writeln!(
            &mut csv,
            "{},{:.6},{:.6},{:.6},{}",
            row.dimension, row.birth, row.death, row.persistence, row.is_essential
        );
    }
    csv
}

/// Formats persistence intervals as a structured `.json` document without external JSON deps.
pub fn format_intervals_json(result: &RipsPersistenceResult) -> Result<String, PointCloudIoError> {
    if !result.max_radius.is_finite() {
        return Err(PointCloudIoError::InvalidFormat(
            "Failed to serialize persistence intervals: non-finite max_radius".to_string(),
        ));
    }
    let mut out = String::from("{\n");
    let _ = writeln!(&mut out, "  \"max_radius\": {},", result.max_radius);
    let _ = writeln!(
        &mut out,
        "  \"truncated_triangles\": {},",
        result.truncated_triangles
    );
    out.push_str("  \"intervals\": [");
    for (idx, iv) in result.intervals.iter().enumerate() {
        let row = IntervalExportRow::from(iv);
        if !row.birth.is_finite() || !row.death.is_finite() || !row.persistence.is_finite() {
            return Err(PointCloudIoError::InvalidFormat(
                "Failed to serialize persistence intervals: non-finite interval".to_string(),
            ));
        }
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(
            &mut out,
            "\n    {{\n      \"dimension\": {},\n      \"birth\": {},\n      \"death\": {},\n      \"persistence\": {},\n      \"is_essential\": {}\n    }}",
            row.dimension, row.birth, row.death, row.persistence, row.is_essential
        );
    }
    if !result.intervals.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("]\n}");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_point_cloud_csv_and_json() {
        let csv = "x,y\n0.0,1.0\n1.0,0.0\n0.5,0.5\n";
        let ImportedCloud::Points2D(pts) = parse_point_cloud_text("pts.csv", csv).expect("csv")
        else {
            panic!("expected 2D cloud");
        };
        assert_eq!(pts.len(), 3);

        let json = r#"{"points": [[0.0, 1.0, 2.0], [1.0, 0.0, -1.0]]}"#;
        let ImportedCloud::PointsNd(nd) = parse_point_cloud_text("pts.json", json).expect("json")
        else {
            panic!("expected N-D cloud");
        };
        assert_eq!(nd.dimension(), 3);
        assert_eq!(nd.size(), 2);
    }

    #[test]
    fn test_format_intervals_csv_and_json() {
        let res = RipsPersistenceResult {
            intervals: vec![RipsInterval {
                dimension: 0,
                birth: 0.0,
                death: 1.5,
                is_essential: false,
            }],
            max_radius: 2.0,
            truncated_triangles: false,
        };
        let csv = format_intervals_csv(&res);
        assert!(csv.contains("dimension,birth,death,persistence,is_essential"));
        assert!(csv.contains("0,0.000000,1.500000,1.500000,false"));

        let json = format_intervals_json(&res).expect("json");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid json");
        assert_eq!(parsed["max_radius"], 2.0);
        assert_eq!(parsed["intervals"][0]["dimension"], 0);
    }
}
