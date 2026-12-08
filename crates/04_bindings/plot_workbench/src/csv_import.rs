//! Bounded, deterministic CSV and TSV dataset importer for [`crate::Plot`].
//!
//! Enforces strict untrusted-input caps (`2 MiB` byte payload, `10,000` finite data rows,
//! and `64` series) prior to allocating unbounded point buffers, preserves 3-column `id,x,y`
//! single-curve logs and headerless wide tables, parses decimal commas on `;` and `\t` rows,
//! and reverses CWE-1236 leading single-quote prefixes on series labels.

use std::fmt;

use crate::export::ImportedDataset;

/// Maximum untrusted CSV/TSV payload size (`2 MiB`, matching `ToolStateBounds::DEFAULT`).
#[path = "csv_import_table.rs"]
mod table;

pub use table::{parse_csv, parse_csv_bounded};

/// Maximum UTF-8 byte length accepted for an imported CSV/TSV payload.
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

/// Parse a single delimited text line into tokens, respecting RFC 4180 quoted strings.
#[must_use]
pub fn split_line(line: &str, delimiter: char) -> Vec<String> {
    split_line_bounded(line, delimiter, usize::MAX).0
}

fn split_line_bounded(line: &str, delimiter: char, max_tokens: usize) -> (Vec<String>, bool) {
    if line.is_empty() {
        return (vec![String::new()], false);
    }
    let chars: Vec<char> = line.chars().collect();
    let mut tokens = Vec::with_capacity(chars.len().min(8));
    let mut i = 0;
    while i < chars.len() {
        if tokens.len() >= max_tokens {
            return (tokens, true);
        }
        while i < chars.len() && chars[i] != delimiter && chars[i].is_whitespace() {
            i += 1;
        }
        let token = if i < chars.len() && chars[i] == '"' {
            read_quoted_token(&chars, &mut i, delimiter)
        } else {
            read_unquoted_token(&chars, &mut i, delimiter)
        };
        tokens.push(token);
        if i < chars.len() && chars[i] == delimiter {
            i += 1;
            if i == chars.len() {
                if tokens.len() >= max_tokens {
                    return (tokens, true);
                }
                tokens.push(String::new());
                break;
            }
        }
    }
    (tokens, false)
}

fn read_quoted_token(chars: &[char], i: &mut usize, delimiter: char) -> String {
    *i += 1;
    let mut token = String::new();
    while *i < chars.len() {
        if chars[*i] == '"' {
            if *i + 1 < chars.len() && chars[*i + 1] == '"' {
                token.push('"');
                *i += 2;
            } else {
                *i += 1;
                break;
            }
        } else {
            token.push(chars[*i]);
            *i += 1;
        }
    }
    while *i < chars.len() && chars[*i] != delimiter && chars[*i].is_whitespace() {
        *i += 1;
    }
    token
}

fn read_unquoted_token(chars: &[char], i: &mut usize, delimiter: char) -> String {
    let start = *i;
    while *i < chars.len() && chars[*i] != delimiter {
        *i += 1;
    }
    chars[start..*i]
        .iter()
        .collect::<String>()
        .trim()
        .to_owned()
}

fn detect_delimiter(first_line: &str) -> char {
    let (mut in_quotes, mut tabs, mut semis) = (false, 0_usize, 0_usize);
    let mut chars = first_line.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '"' {
            if in_quotes && chars.peek() == Some(&'"') {
                let _ = chars.next();
            } else {
                in_quotes = !in_quotes;
            }
        } else if !in_quotes {
            if ch == '\t' {
                tabs += 1;
            } else if ch == ';' {
                semis += 1;
            }
        }
    }
    if tabs > 0 {
        '\t'
    } else if semis > 0 {
        ';'
    } else {
        ','
    }
}

fn parse_num(raw: &str, allow_decimal_comma: bool) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(val) = trimmed.parse::<f64>() {
        return val.is_finite().then_some(val);
    }
    if allow_decimal_comma
        && !trimmed.contains('.')
        && trimmed.bytes().filter(|&b| b == b',').count() == 1
    {
        let normalized = trimmed.replace(',', ".");
        if let Ok(val) = normalized.parse::<f64>() {
            return val.is_finite().then_some(val);
        }
    }
    None
}

enum TableLayout {
    Grouped3Col,
    IdXY3Col { series_name: String },
    Wide { series_names: Vec<String> },
}

#[cfg(test)]
#[path = "csv_import_tests.rs"]
mod tests;
