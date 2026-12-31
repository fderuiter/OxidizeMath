//! Bounded JSON/CSV input parsing and deterministic JSON/CSV/OBJ output formatting.

use crate::cli::OutputFormat;
use oxidizemath::export::{BoundedDelimitedReader, escape_csv_field, strip_utf8_bom};
use oxidizemath::registry::{MAX_GRID_SIZE, MAX_ITERATIONS, TOLERANCE_STANDARD};
use serde_json::{Map, Value, json};
use std::fs;
use std::io::Read;
use std::path::Path;

/// Maximum raw input payload size accepted by `oxidize-cli` (8 MiB).
pub(crate) const MAX_INPUT_BYTES: usize = 8 * 1024 * 1024;

/// Standardized solver output envelope emitted as JSON, CSV, or Wavefront OBJ.
#[derive(Clone, Debug)]
pub(crate) struct SolverOutput {
    pub(crate) solver: &'static str,
    pub(crate) metrics: Map<String, Value>,
    pub(crate) series: Vec<[f64; 2]>,
    pub(crate) obj_mesh: Option<String>,
}

/// Validates a grid dimension against `math_commons::registry::MAX_GRID_SIZE`.
pub(crate) fn check_grid_size(label: &str, n: usize, min: usize) -> Result<usize, String> {
    if n < min || n > MAX_GRID_SIZE {
        return Err(format!(
            "`{label}`={n} out of bounds [{min}, {MAX_GRID_SIZE}]"
        ));
    }
    Ok(n)
}

/// Validates an iteration/step count against `math_commons::registry::MAX_ITERATIONS`.
pub(crate) fn check_iterations(label: &str, steps: usize, min: usize) -> Result<usize, String> {
    if steps < min || steps > MAX_ITERATIONS {
        return Err(format!(
            "`{label}`={steps} out of bounds [{min}, {MAX_ITERATIONS}]"
        ));
    }
    Ok(steps)
}

/// Validates a numerical tolerance against `TOLERANCE_STANDARD`.
pub(crate) fn check_tolerance(label: &str, tol: f64) -> Result<f64, String> {
    if !tol.is_finite() || tol < TOLERANCE_STANDARD * 1e-6 || tol > 1.0 {
        return Err(format!(
            "`{label}`={tol} must be finite within [{:.1e}, 1.0]",
            TOLERANCE_STANDARD * 1e-6
        ));
    }
    Ok(tol)
}

/// Validates that a floating-point input is finite.
pub(crate) fn check_finite(label: &str, val: f64) -> Result<f64, String> {
    if !val.is_finite() {
        return Err(format!("`{label}` must be finite (got {val})"));
    }
    Ok(val)
}

/// Reads a bounded UTF-8 payload from any [`Read`] stream up to `max_bytes`.
pub(crate) fn read_bounded_payload<R: Read>(reader: R, max_bytes: usize) -> Result<String, String> {
    let cap = max_bytes.saturating_add(1) as u64;
    let mut bytes = Vec::new();
    reader
        .take(cap)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("Failed to read stdin input: {e}"))?;
    if bytes.len() > max_bytes {
        return Err(format!("Stdin input exceeds {max_bytes} byte safety cap"));
    }
    String::from_utf8(bytes).map_err(|e| format!("Stdin input is not valid UTF-8: {e}"))
}

/// Parses a stdin payload as JSON (when starting with `{` or `[`) or CSV otherwise.
pub(crate) fn parse_stdin_payload(raw: &str) -> Result<Value, String> {
    let trimmed = strip_utf8_bom(raw).trim_start();
    if trimmed.is_empty() {
        return Err("Stdin input is empty".to_string());
    }
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        serde_json::from_str::<Value>(trimmed).map_err(|e| format!("Invalid JSON on stdin: {e}"))
    } else {
        parse_csv_payload(raw)
    }
}

/// Reads a JSON or CSV input file (or stdin when `path == "-"`) into a [`serde_json::Value`].
pub(crate) fn load_input_payload(path: &Path) -> Result<Value, String> {
    if path == Path::new("-") {
        let raw = read_bounded_payload(std::io::stdin().lock(), MAX_INPUT_BYTES)?;
        return parse_stdin_payload(&raw);
    }
    let metadata = fs::metadata(path)
        .map_err(|e| format!("Failed to stat input `{}`: {e}", path.display()))?;
    if metadata.len() as usize > MAX_INPUT_BYTES {
        return Err(format!(
            "Input `{}` exceeds {} byte safety cap",
            path.display(),
            MAX_INPUT_BYTES
        ));
    }
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read input `{}`: {e}", path.display()))?;
    let is_csv = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("csv"));
    if is_csv {
        parse_csv_payload(&raw)
    } else {
        serde_json::from_str::<Value>(&raw)
            .map_err(|e| format!("Invalid JSON in `{}`: {e}", path.display()))
    }
}

/// Parses a two-column or key-value CSV table into a JSON object (`{ "points": [[x, y], ...], ... }`).
pub(crate) fn parse_csv_payload(raw: &str) -> Result<Value, String> {
    let parsed = BoundedDelimitedReader::new()
        .with_max_bytes(MAX_INPUT_BYTES)
        .with_max_rows(MAX_GRID_SIZE + 1)
        .with_delimiter(',')
        .parse_rows(raw)
        .map_err(|e| e.to_string())?;
    let rows: Vec<Vec<String>> = parsed.into_iter().map(|row| row.fields).collect();
    if rows.is_empty() {
        return Err("CSV input contains no data rows".to_string());
    }
    let first_is_header = rows[0].iter().any(|cell| cell.parse::<f64>().is_err());
    let data_rows = if first_is_header {
        &rows[1..]
    } else {
        &rows[..]
    };
    if first_is_header && rows[0].len() == 2 && rows[0][0].eq_ignore_ascii_case("key") {
        return parse_kv_csv(data_rows);
    }
    parse_numeric_table_csv(data_rows)
}

fn parse_kv_csv(rows: &[Vec<String>]) -> Result<Value, String> {
    let mut obj = Map::new();
    for row in rows {
        if row.len() != 2 {
            return Err(format!(
                "Expected 2 columns in key-value CSV, got {:?}",
                row
            ));
        }
        let val = if let Ok(i) = row[1].parse::<i64>() {
            json!(i)
        } else if let Ok(f) = row[1].parse::<f64>() {
            check_finite(&row[0], f)?;
            json!(f)
        } else {
            json!(row[1])
        };
        obj.insert(row[0].clone(), val);
    }
    Ok(Value::Object(obj))
}

fn parse_numeric_table_csv(rows: &[Vec<String>]) -> Result<Value, String> {
    let mut points = Vec::with_capacity(rows.len());
    let mut values = Vec::with_capacity(rows.len());
    for (idx, row) in rows.iter().enumerate() {
        if row.len() == 1 {
            let v: f64 = row[0]
                .parse()
                .map_err(|_| format!("Invalid float at CSV row {}: `{}`", idx + 1, row[0]))?;
            values.push(check_finite("value", v)?);
        } else if row.len() >= 2 {
            let x: f64 = row[0]
                .parse()
                .map_err(|_| format!("Invalid x float at CSV row {}: `{}`", idx + 1, row[0]))?;
            let y: f64 = row[1]
                .parse()
                .map_err(|_| format!("Invalid y float at CSV row {}: `{}`", idx + 1, row[1]))?;
            points.push([check_finite("x", x)?, check_finite("y", y)?]);
        }
    }
    let mut obj = Map::new();
    if !points.is_empty() {
        obj.insert("points".to_string(), json!(points));
    }
    if !values.is_empty() {
        obj.insert("values".to_string(), json!(values));
    }
    Ok(Value::Object(obj))
}

/// Formats a [`SolverOutput`] into deterministic JSON, CSV, or Wavefront OBJ text.
pub(crate) fn format_solver_output(
    out: &SolverOutput,
    format: OutputFormat,
) -> Result<String, String> {
    match format {
        OutputFormat::Json | OutputFormat::Text => {
            let mut root = Map::new();
            root.insert("solver".to_string(), json!(out.solver));
            root.insert("metrics".to_string(), Value::Object(out.metrics.clone()));
            if !out.series.is_empty() {
                root.insert("series".to_string(), json!(out.series));
            }
            if let Some(obj) = &out.obj_mesh {
                root.insert("obj_bytes".to_string(), json!(obj.len()));
            }
            let mut text = serde_json::to_string_pretty(&Value::Object(root))
                .map_err(|e| format!("Failed to serialize solver output: {e}"))?;
            text.push('\n');
            Ok(text)
        }
        OutputFormat::Csv => Ok(format_csv_output(out)),
        OutputFormat::Obj => out.obj_mesh.clone().ok_or_else(|| {
            format!(
                "Solver `{}` does not produce a 3D Wavefront OBJ mesh",
                out.solver
            )
        }),
        OutputFormat::Wgsl | OutputFormat::Wav => Err(format!(
            "Solver `{}` does not support `{format:?}` output (use `oxidize-cli export`)",
            out.solver
        )),
    }
}

pub(crate) fn format_csv_metric_value(v: &Value) -> String {
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => escape_csv_field(s),
        other @ (Value::Array(_) | Value::Object(_)) => escape_csv_field(&other.to_string()),
    }
}

fn append_csv_metrics(buf: &mut String, metrics: &Map<String, Value>, prefix: &str) {
    buf.push_str(prefix);
    buf.push_str("metric,value\n");
    for (k, v) in metrics {
        let safe_key = escape_csv_field(k);
        let safe_val = format_csv_metric_value(v);
        buf.push_str(&format!("{prefix}{safe_key},{safe_val}\n"));
    }
}

fn format_csv_output(out: &SolverOutput) -> String {
    let mut buf = String::new();
    if !out.series.is_empty() {
        if !out.metrics.is_empty() {
            append_csv_metrics(&mut buf, &out.metrics, "# ");
        }
        buf.push_str("x,y\n");
        for [x, y] in &out.series {
            buf.push_str(&format!("{x:.12},{y:.12}\n"));
        }
        return buf;
    }
    append_csv_metrics(&mut buf, &out.metrics, "");
    buf
}

/// Writes rendered text to an optional `--output` path or prints to stdout.
pub(crate) fn write_output(path: Option<&Path>, content: &str) -> Result<(), String> {
    if let Some(dest) = path {
        if let Some(parent) = dest.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating output dir `{}`: {e}", parent.display()))?;
        }
        fs::write(dest, content)
            .map_err(|e| format!("Failed writing output `{}`: {e}", dest.display()))?;
    } else {
        print!("{content}");
    }
    Ok(())
}
