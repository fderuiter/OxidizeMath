//! RFC 4180 tokenization, delimiter detection, and tabular layout classification for CSV/TSV imports.

use std::collections::{HashMap, HashSet};

use super::{MAX_CSV_IMPORT_SERIES, unescape_formula_label};

/// Parse a single delimited text line into tokens, respecting RFC 4180 quoted strings.
#[must_use]
pub fn split_line(line: &str, delimiter: char) -> Vec<String> {
    split_line_bounded(line, delimiter, usize::MAX).0
}

pub(super) fn split_line_bounded(
    line: &str,
    delimiter: char,
    max_tokens: usize,
) -> (Vec<String>, bool) {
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

pub(super) fn detect_delimiter(first_line: &str) -> char {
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

pub(super) fn parse_num(raw: &str, allow_decimal_comma: bool) -> Option<f64> {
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

pub(super) enum TableLayout {
    Grouped3Col,
    IdXY3Col { series_name: String },
    Wide { series_names: Vec<String> },
}

fn is_id_column_header(h0: &str) -> bool {
    matches!(
        h0.trim().to_ascii_lowercase().as_str(),
        "id" | "#" | "index" | "idx" | "row" | "row_id" | "sample_id" | "point_id"
    )
}

pub(super) fn classify_header(
    first_tokens: Vec<String>,
    allow_decimal_comma: bool,
) -> (Vec<String>, bool) {
    let all_numeric = first_tokens
        .iter()
        .all(|t| parse_num(t, allow_decimal_comma).is_some());
    if all_numeric {
        return (Vec::new(), false);
    }
    let headerless_labeled_triple = first_tokens.len() >= 3
        && parse_num(&first_tokens[0], allow_decimal_comma).is_none()
        && first_tokens[1..]
            .iter()
            .all(|t| parse_num(t, allow_decimal_comma).is_some());
    if headerless_labeled_triple {
        (Vec::new(), false)
    } else {
        (first_tokens, true)
    }
}

pub(super) fn detect_3col_layout(
    headers: &[String],
    sample_rows: &[Vec<String>],
    allow_decimal_comma: bool,
) -> Option<TableLayout> {
    let h0 = headers.first().map_or("", |s| s.trim());
    let h1 = headers.get(1).map_or("", |s| s.trim());
    let h2 = headers.get(2).map_or("", |s| s.trim());
    let is_xy = h1.eq_ignore_ascii_case("x") && h2.eq_ignore_ascii_case("y");
    let is_id = is_id_column_header(h0);
    let is_dataset_export = h0.eq_ignore_ascii_case("dataset") && is_xy;

    let mut seen_all = HashSet::new();
    let mut seen_non_num = HashSet::new();
    let (mut valid_rows, mut all_non_num) = (0_usize, true);
    let (mut any_rep, mut non_num_rep) = (false, false);

    for row in sample_rows {
        if row.len() >= 3
            && !row[0].trim().is_empty()
            && parse_num(&row[1], allow_decimal_comma).is_some()
            && parse_num(&row[2], allow_decimal_comma).is_some()
        {
            valid_rows += 1;
            let c0 = row[0].trim();
            if !seen_all.insert(c0) {
                any_rep = true;
            }
            if parse_num(c0, allow_decimal_comma).is_none() {
                if !seen_non_num.insert(c0) {
                    non_num_rep = true;
                }
            } else {
                all_non_num = false;
            }
        }
    }

    if !is_id
        && (non_num_rep
            || (is_xy && any_rep)
            || (is_dataset_export && valid_rows > 0 && all_non_num))
    {
        return Some(TableLayout::Grouped3Col);
    }
    if valid_rows > 0 && (is_xy || all_non_num) {
        let series_name = if !h2.is_empty() && !h2.eq_ignore_ascii_case("y") {
            unescape_formula_label(h2)
        } else {
            "Imported Dataset".to_owned()
        };
        return Some(TableLayout::IdXY3Col { series_name });
    }
    None
}

pub(super) fn build_wide_names(headers: &[String], max_cols: usize) -> (Vec<String>, bool) {
    let raw_y_cols = max_cols.saturating_sub(1);
    let truncated = raw_y_cols > MAX_CSV_IMPORT_SERIES;
    let y_cols = raw_y_cols.min(MAX_CSV_IMPORT_SERIES);
    if y_cols <= 1 {
        let name = headers
            .get(1)
            .map(|s| unescape_formula_label(s.trim()))
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("y"))
            .unwrap_or_else(|| "Imported Dataset".to_owned());
        return (vec![name], truncated);
    }
    let mut names = Vec::with_capacity(y_cols);
    let mut counts: HashMap<String, usize> = HashMap::with_capacity(y_cols);
    for col in 1..=y_cols {
        let base = headers
            .get(col)
            .map(|s| unescape_formula_label(s.trim()))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("Series {col}"));
        let entry = counts.entry(base.clone()).or_insert(0);
        *entry += 1;
        if *entry == 1 {
            names.push(base);
        } else {
            names.push(format!("{base} ({entry})"));
        }
    }
    (names, truncated)
}
