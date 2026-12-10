//! Bounded CSV/TSV delimited text reader for GUI data imports.
//!
//! Enforces configurable byte, row, and column ceilings, strips UTF-8 BOMs,
//! supports comma and tab auto-detection, skips blank/comment lines, and handles
//! RFC 4180 double-quoted fields.

#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use crate::web_io::strip_utf8_bom;

/// Default maximum input payload size (`2 MiB`) for client-side tabular imports.
pub const DEFAULT_MAX_BYTES: usize = 2 * 1024 * 1024;
/// Default maximum number of non-empty data rows accepted per import.
pub const DEFAULT_MAX_ROWS: usize = 50_000;
/// Default maximum number of columns accepted on any single row.
pub const DEFAULT_MAX_COLS: usize = 256;

/// A single parsed row from [`BoundedDelimitedReader`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DelimitedRow {
    /// 1-based line number from the original input text.
    pub line_number: usize,
    /// Trimmed field values in column order.
    pub fields: Vec<String>,
}

/// Configurable bounded CSV/TSV parser for client-side GUI imports.
#[derive(Clone, Copy, Debug)]
pub struct BoundedDelimitedReader {
    /// Maximum allowed UTF-8 byte length of the raw payload.
    pub max_bytes: usize,
    /// Maximum allowed number of non-empty data rows.
    pub max_rows: usize,
    /// Maximum allowed number of columns in any row.
    pub max_cols: usize,
    /// Explicit delimiter override (`None` auto-detects tab vs. comma per line).
    pub delimiter: Option<char>,
    /// Whether lines starting with `#` (after trimming) are skipped.
    pub skip_comments: bool,
}

impl Default for BoundedDelimitedReader {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_MAX_BYTES,
            max_rows: DEFAULT_MAX_ROWS,
            max_cols: DEFAULT_MAX_COLS,
            delimiter: None,
            skip_comments: true,
        }
    }
}

impl BoundedDelimitedReader {
    /// Creates a reader with [`DEFAULT_MAX_BYTES`], [`DEFAULT_MAX_ROWS`], and [`DEFAULT_MAX_COLS`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_bytes: DEFAULT_MAX_BYTES,
            max_rows: DEFAULT_MAX_ROWS,
            max_cols: DEFAULT_MAX_COLS,
            delimiter: None,
            skip_comments: true,
        }
    }

    /// Overrides the maximum accepted UTF-8 payload byte count.
    #[must_use]
    pub const fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Overrides the maximum accepted non-empty row count.
    #[must_use]
    pub const fn with_max_rows(mut self, max_rows: usize) -> Self {
        self.max_rows = max_rows;
        self
    }

    /// Overrides the maximum accepted column count per row.
    #[must_use]
    pub const fn with_max_cols(mut self, max_cols: usize) -> Self {
        self.max_cols = max_cols;
        self
    }

    /// Forces a fixed delimiter (e.g., `','` or `'\t'`) instead of auto-detection.
    #[must_use]
    pub const fn with_delimiter(mut self, delimiter: char) -> Self {
        self.delimiter = Some(delimiter);
        self
    }

    /// Parses `raw` into bounded [`DelimitedRow`] records.
    ///
    /// # Errors
    /// Returns a human-readable error if `raw` exceeds `max_bytes`, `max_rows`,
    /// or `max_cols`, or contains an unterminated quoted field.
    pub fn parse_rows(&self, raw: &str) -> Result<Vec<DelimitedRow>, crate::GuiError> {
        if raw.len() > self.max_bytes {
            return Err(crate::GuiError::from(format!(
                "Tabular payload exceeds {} byte limit ({} bytes)",
                self.max_bytes,
                raw.len()
            )));
        }
        let clean = strip_utf8_bom(raw);
        let mut rows = Vec::new();
        for (idx, raw_line) in clean.lines().enumerate() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || (self.skip_comments && trimmed.starts_with('#')) {
                continue;
            }
            if rows.len() >= self.max_rows {
                return Err(crate::GuiError::from(format!(
                    "Tabular payload exceeds maximum of {} rows",
                    self.max_rows
                )));
            }
            let delim =
                self.delimiter
                    .unwrap_or_else(|| if trimmed.contains('\t') { '\t' } else { ',' });
            let fields = split_delimited_line(trimmed, delim, self.max_cols, idx + 1)?;
            rows.push(DelimitedRow {
                line_number: idx + 1,
                fields,
            });
        }
        Ok(rows)
    }
}

/// Splits a single CSV/TSV line into trimmed fields with RFC 4180 quote handling.
pub fn split_delimited_line(
    line: &str,
    delimiter: char,
    max_cols: usize,
    line_number: usize,
) -> Result<Vec<String>, crate::GuiError> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    current.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                current.push(ch);
            }
        } else if ch == '"' && current.trim().is_empty() {
            current.clear();
            in_quotes = true;
        } else if ch == delimiter {
            fields.push(current.trim().to_string());
            if fields.len() >= max_cols {
                return Err(crate::GuiError::from(format!(
                    "Line {line_number}: row exceeds maximum of {max_cols} columns"
                )));
            }
            current.clear();
        } else {
            current.push(ch);
        }
    }
    if in_quotes {
        return Err(crate::GuiError::from(format!(
            "Line {line_number}: unterminated quoted CSV field"
        )));
    }
    fields.push(current.trim().to_string());
    Ok(fields)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bounded_reader_handles_csv_tsv_bom_comments_and_quotes() {
        let reader = BoundedDelimitedReader::new();
        let csv = "\u{feff}# comment\n\"Arm, A\", 12.5, 1\n\nControl, 8.0, 0\n";
        let rows = reader.parse_rows(csv).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].line_number, 2);
        assert_eq!(rows[0].fields, vec!["Arm, A", "12.5", "1"]);
        assert_eq!(rows[1].line_number, 4);
        assert_eq!(rows[1].fields, vec!["Control", "8.0", "0"]);

        let tsv = "Treatment\t10.0\t1\nControl\t5.0\t0\n";
        let tsv_rows = reader.parse_rows(tsv).unwrap();
        assert_eq!(tsv_rows[0].fields, vec!["Treatment", "10.0", "1"]);
    }

    #[test]
    fn test_bounded_reader_enforces_byte_row_and_column_caps() {
        let byte_capped = BoundedDelimitedReader::new().with_max_bytes(8);
        assert!(byte_capped.parse_rows("1,2,3,4,5,6").is_err());

        let row_capped = BoundedDelimitedReader::new().with_max_rows(2);
        assert!(row_capped.parse_rows("1,2\n3,4\n5,6\n").is_err());

        let col_capped = BoundedDelimitedReader::new().with_max_cols(2);
        assert!(col_capped.parse_rows("1,2,3\n").is_err());

        let reader = BoundedDelimitedReader::new();
        assert!(reader.parse_rows("\"unterminated,1").is_err());
    }
}
