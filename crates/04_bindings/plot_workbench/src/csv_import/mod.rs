//! Bounded, deterministic CSV and TSV dataset importer for [`egui_plot::Plot`].
//!
//! Enforces strict untrusted-input caps (`2 MiB` byte payload, `10,000` finite data rows,
//! and `64` series) prior to allocating unbounded point buffers, preserves 3-column `id,x,y`
//! single-curve logs and headerless wide tables, parses decimal commas on `;` and `\t` rows,
//! and reverses CWE-1236 leading single-quote prefixes on series labels.

mod tokenize;

use std::collections::HashMap;
use std::fmt;

use egui_plot::ImportedDataset;

pub use self::tokenize::split_line;
use self::tokenize::{
    TableLayout, build_wide_names, classify_header, detect_3col_layout, detect_delimiter,
    parse_num, split_line_bounded,
};
use crate::file_io::strip_utf8_bom;

/// Maximum untrusted CSV/TSV payload size (`2 MiB`, matching `ToolStateBounds::DEFAULT`).
pub const MAX_CSV_IMPORT_BYTES: usize = 2 * 1024 * 1024;

/// Maximum number of finite data rows imported per CSV/TSV payload.
pub const MAX_CSV_IMPORT_ROWS: usize = 10_000;

/// Maximum number of series imported per CSV/TSV payload.
pub const MAX_CSV_IMPORT_SERIES: usize = 64;

const SAMPLE_SCAN_ROWS: usize = 128;

/// Structured error returned when bounded CSV/TSV parsing fails closed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CsvImportError {
    /// Input byte length exceeded [`MAX_CSV_IMPORT_BYTES`] prior to allocation.
    PayloadTooLarge {
        /// Actual UTF-8 byte length of the untrusted payload.
        byte_len: usize,
        /// Configured byte ceiling (`2 MiB`).
        max_bytes: usize,
    },
    /// Payload contained no finite numeric `(x, y)` data points.
    NoValidData,
}

impl fmt::Display for CsvImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PayloadTooLarge {
                byte_len,
                max_bytes,
            } => write!(
                f,
                "CSV payload ({:.2} MiB) exceeds maximum allowed size of {:.1} MiB.",
                *byte_len as f64 / (1024.0 * 1024.0),
                *max_bytes as f64 / (1024.0 * 1024.0)
            ),
            Self::NoValidData => write!(f, "No valid numeric (x, y) data found in CSV/TSV input."),
        }
    }
}

/// Bounded result of parsing a CSV/TSV dataset payload.
#[derive(Clone, Debug, PartialEq)]
pub struct CsvImportOutcome {
    /// Parsed plottable series in source appearance order.
    pub datasets: Vec<ImportedDataset>,
    /// Count of finite rows accepted across the payload (`<= MAX_CSV_IMPORT_ROWS`).
    pub rows_imported: usize,
    /// `true` when additional finite rows beyond [`MAX_CSV_IMPORT_ROWS`] were truncated.
    pub truncated_rows: bool,
    /// `true` when additional series beyond [`MAX_CSV_IMPORT_SERIES`] were truncated.
    pub truncated_series: bool,
}

/// Strips a single leading quote prefix (`'`) added by `escape_csv_field` or
/// `sanitize_tsv_label` for formula-trigger characters (`=`, `+`, `-`, `@`, `\t`, `\r`).
#[must_use]
pub fn unescape_formula_label(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix('\'') {
        let triggers = ['=', '+', '-', '@', '\t', '\r'];
        let is_escaped_formula = rest.starts_with(triggers)
            || (rest.starts_with(char::is_whitespace)
                && rest.trim_start().starts_with(['=', '+', '-', '@']));
        if is_escaped_formula {
            return rest.to_owned();
        }
    }
    raw.to_owned()
}

struct SeriesCollector {
    order: Vec<String>,
    index: HashMap<String, usize>,
    points: Vec<Vec<[f64; 2]>>,
    rows_imported: usize,
    truncated_rows: bool,
    truncated_series: bool,
}

impl SeriesCollector {
    fn new(truncated_series: bool) -> Self {
        Self {
            order: Vec::new(),
            index: HashMap::new(),
            points: Vec::new(),
            rows_imported: 0,
            truncated_rows: false,
            truncated_series,
        }
    }

    fn push_point(&mut self, name: &str, pt: [f64; 2]) -> bool {
        let idx = if let Some(&existing) = self.index.get(name) {
            existing
        } else if self.order.len() < MAX_CSV_IMPORT_SERIES {
            let next = self.order.len();
            self.order.push(name.to_owned());
            self.index.insert(name.to_owned(), next);
            self.points.push(Vec::new());
            next
        } else {
            self.truncated_series = true;
            return false;
        };
        self.points[idx].push(pt);
        true
    }

    fn finish(self) -> Result<CsvImportOutcome, CsvImportError> {
        let datasets: Vec<ImportedDataset> = self
            .order
            .into_iter()
            .zip(self.points)
            .filter(|(_, pts)| !pts.is_empty())
            .map(|(name, pts)| ImportedDataset::new(name, pts))
            .collect();
        if datasets.is_empty() {
            return Err(CsvImportError::NoValidData);
        }
        Ok(CsvImportOutcome {
            datasets,
            rows_imported: self.rows_imported,
            truncated_rows: self.truncated_rows,
            truncated_series: self.truncated_series,
        })
    }
}

fn ingest_wide_row(
    row: &[String],
    series_names: &[String],
    allow_decimal_comma: bool,
    collector: &mut SeriesCollector,
) {
    let Some(x) = row.first().and_then(|s| parse_num(s, allow_decimal_comma)) else {
        return;
    };
    let mut row_had_point = false;
    for (i, y_str) in row.iter().skip(1).enumerate() {
        let Some(y) = parse_num(y_str, allow_decimal_comma) else {
            continue;
        };
        let Some(series_name) = series_names.get(i) else {
            collector.truncated_series = true;
            continue;
        };
        if collector.rows_imported >= MAX_CSV_IMPORT_ROWS {
            collector.truncated_rows = true;
            return;
        }
        let _ = collector.push_point(series_name, [x, y]);
        row_had_point = true;
    }
    if row_had_point {
        collector.rows_imported += 1;
    }
}

fn ingest_row(
    row: &[String],
    layout: &TableLayout,
    allow_decimal_comma: bool,
    collector: &mut SeriesCollector,
) {
    match layout {
        TableLayout::Grouped3Col => {
            if row.len() >= 3
                && !row[0].trim().is_empty()
                && let (Some(x), Some(y)) = (
                    parse_num(&row[1], allow_decimal_comma),
                    parse_num(&row[2], allow_decimal_comma),
                )
            {
                if collector.rows_imported >= MAX_CSV_IMPORT_ROWS {
                    collector.truncated_rows = true;
                    return;
                }
                let label = unescape_formula_label(row[0].trim());
                if collector.push_point(&label, [x, y]) {
                    collector.rows_imported += 1;
                }
            }
        }
        TableLayout::IdXY3Col { series_name } => {
            if row.len() >= 3
                && let (Some(x), Some(y)) = (
                    parse_num(&row[1], allow_decimal_comma),
                    parse_num(&row[2], allow_decimal_comma),
                )
            {
                if collector.rows_imported >= MAX_CSV_IMPORT_ROWS {
                    collector.truncated_rows = true;
                    return;
                }
                if collector.push_point(series_name, [x, y]) {
                    collector.rows_imported += 1;
                }
            }
        }
        TableLayout::Wide { series_names } => {
            ingest_wide_row(row, series_names, allow_decimal_comma, collector);
        }
    }
}

fn resolve_table_layout(
    headers: &[String],
    sample_rows: &[Vec<String>],
    allow_decimal_comma: bool,
    truncated_cols: &mut bool,
) -> Result<TableLayout, CsvImportError> {
    let max_cols = headers
        .len()
        .max(sample_rows.iter().map(Vec::len).max().unwrap_or(0));
    if max_cols < 2 {
        return Err(CsvImportError::NoValidData);
    }
    if max_cols == 3
        && let Some(layout) = detect_3col_layout(headers, sample_rows, allow_decimal_comma)
    {
        return Ok(layout);
    }
    let (series_names, trunc) = build_wide_names(headers, max_cols);
    *truncated_cols |= trunc;
    Ok(TableLayout::Wide { series_names })
}

/// Parse bounded CSV/TSV text into a detailed [`CsvImportOutcome`] or structured [`CsvImportError`].
///
/// Fails closed with [`CsvImportError::PayloadTooLarge`] before allocating token or point buffers
/// whenever `content.len() > MAX_CSV_IMPORT_BYTES`.
pub fn parse_csv_bounded(content: &str) -> Result<CsvImportOutcome, CsvImportError> {
    if content.len() > MAX_CSV_IMPORT_BYTES {
        return Err(CsvImportError::PayloadTooLarge {
            byte_len: content.len(),
            max_bytes: MAX_CSV_IMPORT_BYTES,
        });
    }

    let mut clean_lines = strip_utf8_bom(content)
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with('#'));
    let Some(first_line) = clean_lines.next() else {
        return Err(CsvImportError::NoValidData);
    };

    let delimiter = detect_delimiter(first_line);
    let allow_decimal_comma = matches!(delimiter, ';' | '\t');
    let max_tokens = MAX_CSV_IMPORT_SERIES + 1;
    let (first_tokens, mut truncated_cols) = split_line_bounded(first_line, delimiter, max_tokens);
    let (headers, has_header) = classify_header(first_tokens, allow_decimal_comma);

    let mut sample_rows: Vec<Vec<String>> = Vec::with_capacity(SAMPLE_SCAN_ROWS);
    if !has_header {
        let (first_data, trunc) = split_line_bounded(first_line, delimiter, max_tokens);
        truncated_cols |= trunc;
        sample_rows.push(first_data);
    }
    while sample_rows.len() < SAMPLE_SCAN_ROWS {
        let Some(line) = clean_lines.next() else {
            break;
        };
        let (tokens, trunc) = split_line_bounded(line, delimiter, max_tokens);
        truncated_cols |= trunc;
        sample_rows.push(tokens);
    }

    let layout = resolve_table_layout(
        &headers,
        &sample_rows,
        allow_decimal_comma,
        &mut truncated_cols,
    )?;
    let mut collector = SeriesCollector::new(truncated_cols);
    for row in &sample_rows {
        ingest_row(row, &layout, allow_decimal_comma, &mut collector);
    }
    for line in clean_lines {
        if collector.truncated_rows {
            break;
        }
        let (tokens, trunc) = split_line_bounded(line, delimiter, max_tokens);
        collector.truncated_series |= trunc;
        ingest_row(&tokens, &layout, allow_decimal_comma, &mut collector);
    }
    collector.finish()
}

/// Parse tabular dataset text (CSV, TSV, semicolon-separated) into imported datasets.
///
/// Auto-detects delimiters and headers, enforces [`MAX_CSV_IMPORT_BYTES`], [`MAX_CSV_IMPORT_ROWS`],
/// and [`MAX_CSV_IMPORT_SERIES`], converts rows into finite `[f64; 2]` pairs, and unescapes
/// formula-trigger quote prefixes on series labels.
#[must_use]
pub fn parse_csv(content: &str) -> Vec<ImportedDataset> {
    parse_csv_bounded(content)
        .map(|outcome| outcome.datasets)
        .unwrap_or_default()
}
