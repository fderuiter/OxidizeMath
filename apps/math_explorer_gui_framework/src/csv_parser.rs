//! Bounded CSV and TSV parsing utilities for GUI data import workflows.
//!
//! Enforces strict byte, row, and column ceilings to prevent UI stalls or unbounded
//! memory growth when importing untrusted user files on native or WebAssembly targets.

use crate::web_io::strip_utf8_bom;
use std::fmt;

/// Default maximum input size accepted by [`parse_delimited_rows`] (4 MiB).
pub const DEFAULT_MAX_CSV_BYTES: usize = 4 * 1024 * 1024;
/// Default maximum number of data rows accepted by [`parse_delimited_rows`].
pub const DEFAULT_MAX_CSV_ROWS: usize = 100_000;
/// Default maximum number of columns per row accepted by [`parse_delimited_rows`].
pub const DEFAULT_MAX_CSV_COLS: usize = 256;

/// Delimiter selection policy for [`DelimitedConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Delimiter {
    /// Comma-separated values (`,`).
    Comma,
    /// Tab-separated values (`\t`).
    Tab,
    /// Automatically choose `\t` if the first non-empty non-comment line contains a tab
    /// outside quotes, otherwise `,`.
    Auto,
}

/// Resource bounds and formatting options for bounded CSV/TSV parsing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DelimitedConfig {
    /// Maximum allowed UTF-8 byte length of the input payload.
    pub max_bytes: usize,
    /// Maximum allowed number of parsed non-empty rows (excluding skipped comments).
    pub max_rows: usize,
    /// Maximum allowed number of columns per row.
    pub max_cols: usize,
    /// Delimiter detection or override mode.
    pub delimiter: Delimiter,
    /// When `true`, lines whose trimmed text starts with `#` are skipped.
    pub skip_comments: bool,
    /// When `true`, leading and trailing whitespace is trimmed from each field.
    pub trim_fields: bool,
}

impl Default for DelimitedConfig {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_MAX_CSV_BYTES,
            max_rows: DEFAULT_MAX_CSV_ROWS,
            max_cols: DEFAULT_MAX_CSV_COLS,
            delimiter: Delimiter::Auto,
            skip_comments: true,
            trim_fields: true,
        }
    }
}

/// Structured error returned by bounded CSV/TSV parsing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CsvParseError {
    /// Input byte length exceeded [`DelimitedConfig::max_bytes`].
    InputTooLarge {
        /// Actual byte length.
        bytes: usize,
        /// Configured ceiling.
        max_bytes: usize,
    },
    /// Row count exceeded [`DelimitedConfig::max_rows`].
    TooManyRows {
        /// Configured ceiling.
        max_rows: usize,
    },
    /// Column count on `line` exceeded [`DelimitedConfig::max_cols`].
    TooManyColumns {
        /// 1-based line number.
        line: usize,
        /// Configured ceiling.
        max_cols: usize,
    },
    /// Unclosed double-quoted field on `line`.
    UnclosedQuote {
        /// 1-based line number.
        line: usize,
    },
    /// Failed to parse a finite floating-point number at `(line, col)`.
    InvalidFloat {
        /// 1-based line number.
        line: usize,
        /// 1-based column index.
        col: usize,
        /// Offending token.
        token: String,
    },
}

impl fmt::Display for CsvParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputTooLarge { bytes, max_bytes } => {
                write!(
                    f,
                    "CSV/TSV input too large ({bytes} bytes > {max_bytes} byte limit)"
                )
            }
            Self::TooManyRows { max_rows } => {
                write!(f, "CSV/TSV input exceeded maximum row limit ({max_rows})")
            }
            Self::TooManyColumns { line, max_cols } => {
                write!(f, "Line {line}: exceeded maximum column limit ({max_cols})")
            }
            Self::UnclosedQuote { line } => write!(f, "Line {line}: unclosed quoted field"),
            Self::InvalidFloat { line, col, token } => {
                write!(
                    f,
                    "Line {line}, column {col}: invalid finite number '{token}'"
                )
            }
        }
    }
}

impl std::error::Error for CsvParseError {}

/// A single parsed row paired with its 1-based source line number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedRow {
    /// 1-based line number in the original text.
    pub line_number: usize,
    /// Extracted field values.
    pub fields: Vec<String>,
}

/// Result of parsing a bounded CSV/TSV document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedTable {
    /// Effective delimiter character (`','` or `'\t'`).
    pub delimiter: char,
    /// Parsed rows in source order.
    pub rows: Vec<ParsedRow>,
}

fn detect_delimiter(input: &str, config: &DelimitedConfig) -> char {
    match config.delimiter {
        Delimiter::Comma => ',',
        Delimiter::Tab => '\t',
        Delimiter::Auto => {
            for raw_line in input.lines() {
                let trimmed = raw_line.trim();
                if trimmed.is_empty() || (config.skip_comments && trimmed.starts_with('#')) {
                    continue;
                }
                if trimmed.contains('\t') && !trimmed.contains(',') {
                    return '\t';
                }
                if trimmed.contains('\t')
                    && trimmed.matches('\t').count() >= trimmed.matches(',').count()
                {
                    return '\t';
                }
                return ',';
            }
            ','
        }
    }
}

/// Parses a single CSV/TSV line with RFC-4180 quote handling and a strict `max_cols` bound.
pub fn parse_delimited_line(
    line: &str,
    line_number: usize,
    delimiter: char,
    max_cols: usize,
    trim_fields: bool,
) -> Result<Vec<String>, CsvParseError> {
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
            if fields.len() + 1 >= max_cols {
                return Err(CsvParseError::TooManyColumns {
                    line: line_number,
                    max_cols,
                });
            }
            let val = if trim_fields {
                current.trim().to_string()
            } else {
                std::mem::take(&mut current)
            };
            current.clear();
            fields.push(val);
        } else {
            current.push(ch);
        }
    }

    if in_quotes {
        return Err(CsvParseError::UnclosedQuote { line: line_number });
    }
    let val = if trim_fields {
        current.trim().to_string()
    } else {
        current
    };
    fields.push(val);
    Ok(fields)
}

/// Parses a bounded CSV or TSV document into rows with source line numbers.
pub fn parse_delimited_rows(
    raw_input: &str,
    config: &DelimitedConfig,
) -> Result<ParsedTable, CsvParseError> {
    if raw_input.len() > config.max_bytes {
        return Err(CsvParseError::InputTooLarge {
            bytes: raw_input.len(),
            max_bytes: config.max_bytes,
        });
    }
    let input = strip_utf8_bom(raw_input);
    let delimiter = detect_delimiter(input, config);
    let mut rows = Vec::new();

    for (idx, raw_line) in input.lines().enumerate() {
        let line_number = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || (config.skip_comments && trimmed.starts_with('#')) {
            continue;
        }
        if rows.len() >= config.max_rows {
            return Err(CsvParseError::TooManyRows {
                max_rows: config.max_rows,
            });
        }
        let fields = parse_delimited_line(
            raw_line,
            line_number,
            delimiter,
            config.max_cols,
            config.trim_fields,
        )?;
        rows.push(ParsedRow {
            line_number,
            fields,
        });
    }

    Ok(ParsedTable { delimiter, rows })
}

/// Parses bounded CSV/TSV rows where every field is a finite `f64`, optionally skipping a non-numeric header row.
pub fn parse_numeric_rows(
    raw_input: &str,
    config: &DelimitedConfig,
    skip_non_numeric_header: bool,
) -> Result<Vec<Vec<f64>>, CsvParseError> {
    let table = parse_delimited_rows(raw_input, config)?;
    let mut out = Vec::with_capacity(table.rows.len());

    for (row_idx, row) in table.rows.iter().enumerate() {
        let mut parsed = Vec::with_capacity(row.fields.len());
        let mut bad: Option<(usize, &str)> = None;
        for (col_idx, field) in row.fields.iter().enumerate() {
            match field.parse::<f64>() {
                Ok(v) if v.is_finite() => parsed.push(v),
                _ => {
                    bad = Some((col_idx + 1, field.as_str()));
                    break;
                }
            }
        }
        if let Some((col, token)) = bad {
            if skip_non_numeric_header && row_idx == 0 {
                continue;
            }
            return Err(CsvParseError::InvalidFloat {
                line: row.line_number,
                col,
                token: token.to_string(),
            });
        }
        out.push(parsed);
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_csv_and_tsv_with_bom_quotes_and_comments() {
        let csv = "\u{feff}# comment\n\"time, s\",status,arm\n1.5,1,\"A \"\"1\"\"\"\n2.0,0,B\n";
        let table = parse_delimited_rows(csv, &DelimitedConfig::default()).unwrap();
        assert_eq!(table.delimiter, ',');
        assert_eq!(table.rows.len(), 3);
        assert_eq!(table.rows[0].fields, vec!["time, s", "status", "arm"]);
        assert_eq!(table.rows[1].fields, vec!["1.5", "1", "A \"1\""]);

        let tsv = "x\ty\n1.0\t2.5\n3.0\t4.5\n";
        let nums = parse_numeric_rows(tsv, &DelimitedConfig::default(), true).unwrap();
        assert_eq!(nums, vec![vec![1.0, 2.5], vec![3.0, 4.5]]);
    }

    #[test]
    fn enforces_byte_row_column_and_finite_bounds() {
        let cfg = DelimitedConfig {
            max_bytes: 16,
            max_rows: 2,
            max_cols: 2,
            ..DelimitedConfig::default()
        };
        assert!(matches!(
            parse_delimited_rows("12345678901234567", &cfg),
            Err(CsvParseError::InputTooLarge { .. })
        ));
        assert!(matches!(
            parse_delimited_rows("1,2\n3,4\n5,6", &cfg),
            Err(CsvParseError::TooManyRows { max_rows: 2 })
        ));
        assert!(matches!(
            parse_delimited_rows("1,2,3", &cfg),
            Err(CsvParseError::TooManyColumns {
                line: 1,
                max_cols: 2
            })
        ));
        assert!(matches!(
            parse_numeric_rows("1.0,NaN", &DelimitedConfig::default(), false),
            Err(CsvParseError::InvalidFloat {
                line: 1,
                col: 2,
                ..
            })
        ));
    }
}
