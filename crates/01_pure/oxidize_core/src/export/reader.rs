//! Bounded CSV/TSV delimited text reader for headless and GUI tabular imports.
//!
//! Enforces configurable byte, row, and column ceilings, strips UTF-8 BOMs,
//! supports comma and tab auto-detection, skips blank/comment lines, and handles
//! RFC 4180 double-quoted fields.

use super::escape::strip_utf8_bom;
use std::fmt;

/// Default maximum input payload size (`2 MiB`) for client-side tabular imports.
pub const DEFAULT_MAX_BYTES: usize = 2 * 1024 * 1024;
/// Default maximum number of non-empty data rows accepted per import.
pub const DEFAULT_MAX_ROWS: usize = 50_000;
/// Default maximum number of columns accepted on any single row.
pub const DEFAULT_MAX_COLS: usize = 256;

/// Lightweight error returned by [`BoundedDelimitedReader`] and [`split_delimited_line`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TabularError {
    /// Raw UTF-8 payload exceeded the configured byte ceiling.
    PayloadTooLarge {
        /// Configured byte limit.
        max_bytes: usize,
        /// Actual UTF-8 byte length of the input payload.
        actual_bytes: usize,
    },
    /// Non-empty data row count exceeded the configured row ceiling.
    TooManyRows {
        /// Configured row limit.
        max_rows: usize,
    },
    /// A single row exceeded the configured column ceiling.
    TooManyColumns {
        /// 1-based line number in the input text.
        line_number: usize,
        /// Configured column limit.
        max_cols: usize,
    },
    /// A quoted CSV field was not closed before the end of the line.
    UnterminatedQuote {
        /// 1-based line number in the input text.
        line_number: usize,
    },
}

impl fmt::Display for TabularError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PayloadTooLarge {
                max_bytes,
                actual_bytes,
            } => write!(
                f,
                "Tabular payload exceeds {max_bytes} byte limit ({actual_bytes} bytes)"
            ),
            Self::TooManyRows { max_rows } => {
                write!(f, "Tabular payload exceeds maximum of {max_rows} rows")
            }
            Self::TooManyColumns {
                line_number,
                max_cols,
            } => write!(
                f,
                "Line {line_number}: row exceeds maximum of {max_cols} columns"
            ),
            Self::UnterminatedQuote { line_number } => {
                write!(f, "Line {line_number}: unterminated quoted CSV field")
            }
        }
    }
}

impl std::error::Error for TabularError {}

impl From<TabularError> for String {
    fn from(value: TabularError) -> Self {
        value.to_string()
    }
}

/// A single parsed row from [`BoundedDelimitedReader`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DelimitedRow {
    /// 1-based line number from the original input text.
    pub line_number: usize,
    /// Trimmed field values in column order.
    pub fields: Vec<String>,
}

/// Configurable bounded CSV/TSV parser for headless CLI and GUI imports.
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
        Self::new()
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
    /// Returns [`TabularError`] if `raw` exceeds `max_bytes`, `max_rows`, or `max_cols`,
    /// or contains an unterminated quoted field.
    pub fn parse_rows(&self, raw: &str) -> Result<Vec<DelimitedRow>, TabularError> {
        if raw.len() > self.max_bytes {
            return Err(TabularError::PayloadTooLarge {
                max_bytes: self.max_bytes,
                actual_bytes: raw.len(),
            });
        }
        let clean = strip_utf8_bom(raw);
        let mut rows = Vec::new();
        for (idx, raw_line) in clean.lines().enumerate() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || (self.skip_comments && trimmed.starts_with('#')) {
                continue;
            }
            if rows.len() >= self.max_rows {
                return Err(TabularError::TooManyRows {
                    max_rows: self.max_rows,
                });
            }
            let delim = self
                .delimiter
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
///
/// # Errors
/// Returns [`TabularError::TooManyColumns`] if the row exceeds `max_cols`, or
/// [`TabularError::UnterminatedQuote`] if a quoted field is not closed before end-of-line.
pub fn split_delimited_line(
    line: &str,
    delimiter: char,
    max_cols: usize,
    line_number: usize,
) -> Result<Vec<String>, TabularError> {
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
                return Err(TabularError::TooManyColumns {
                    line_number,
                    max_cols,
                });
            }
            current.clear();
        } else {
            current.push(ch);
        }
    }
    if in_quotes {
        return Err(TabularError::UnterminatedQuote { line_number });
    }
    fields.push(current.trim().to_string());
    Ok(fields)
}
