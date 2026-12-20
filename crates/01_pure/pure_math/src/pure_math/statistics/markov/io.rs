//! Bounded UTF-8/BOM CSV and JSON sequence/matrix parsers for Markov chains and HMMs.
// [cite:clinical_trials_statistics]

use thiserror::Error;

/// Maximum HMM observation sequence length accepted on import.
pub const MAX_OBSERVATION_SEQUENCE_LEN: usize = 16_384;

/// Maximum UTF-8 byte size (`1 MiB`) accepted for headless Markov CSV/JSON imports.
pub const MAX_MARKOV_IMPORT_BYTES: usize = 1_048_576;

/// Target Markov model kind used when dispatching CSV imports via [`import_file_str`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MarkovImportMode {
    /// Discrete HMM observation symbol sequence.
    Hmm,
    /// Continuous-time Markov chain generator rate matrix.
    Ctmc,
    /// Discrete-time absorbing Markov chain transition matrix.
    AbsorbingDtmc,
}

/// Parsed payload returned by [`import_file_str`].
#[derive(Debug, Clone, PartialEq)]
pub enum MarkovImportData {
    /// Validated HMM observation symbol indices (`0..symbol_names.len()`).
    HmmObservations(Vec<usize>),
    /// Validated numeric matrix rows (generator for CTMC or transition matrix for DTMC).
    NumericMatrix(Vec<Vec<f64>>),
}

/// Typed errors returned by Markov CSV/JSON importers.
#[derive(Debug, Clone, PartialEq, Eq, Error, math_diagnostics::Diagnostic)]
pub enum MarkovIoError {
    /// Input payload was empty or contained no data rows.
    #[error("Imported Markov file is empty")]
    EmptyPayload,
    /// Input payload exceeded [`MAX_MARKOV_IMPORT_BYTES`].
    #[error(
        "Markov file size ({bytes} bytes) exceeds maximum limit ({MAX_MARKOV_IMPORT_BYTES} bytes)"
    )]
    PayloadTooLarge {
        /// Actual UTF-8 byte size.
        bytes: usize,
    },
    /// Observation sequence length exceeded [`MAX_OBSERVATION_SEQUENCE_LEN`].
    #[error("Observation count exceeds cap ({MAX_OBSERVATION_SEQUENCE_LEN})")]
    ObservationLimitExceeded,
    /// Invalid observation symbol, out-of-bounds index, or malformed CSV/JSON syntax.
    #[error("{0}")]
    InvalidFormat(String),
}

/// Resolves a single observation symbol token by case-insensitive label or numeric index.
pub fn resolve_symbol_token(token: &str, symbol_names: &[String]) -> Result<usize, MarkovIoError> {
    let trimmed = token.trim().trim_matches('"');
    if trimmed.is_empty() {
        return Err(MarkovIoError::InvalidFormat(
            "Empty observation token".to_string(),
        ));
    }
    if let Some(idx) = symbol_names
        .iter()
        .position(|s| s.eq_ignore_ascii_case(trimmed))
    {
        return Ok(idx);
    }
    let idx = trimmed.parse::<usize>().map_err(|_| {
        MarkovIoError::InvalidFormat(format!("Unknown observation symbol '{trimmed}'"))
    })?;
    if idx >= symbol_names.len() {
        return Err(MarkovIoError::InvalidFormat(format!(
            "Observation index {idx} out of bounds for {} symbols",
            symbol_names.len()
        )));
    }
    Ok(idx)
}

fn is_obs_csv_header(cols: &[&str], symbol_names: &[String]) -> bool {
    let first = cols
        .first()
        .map(|s| s.trim().trim_matches('"'))
        .unwrap_or("");
    if resolve_symbol_token(first, symbol_names).is_ok() {
        return false;
    }
    matches!(
        first.to_ascii_lowercase().as_str(),
        "step" | "t" | "time" | "index" | "observation" | "obs" | "symbol"
    )
}

fn is_index_column_header(raw: &str) -> bool {
    matches!(
        raw.trim().trim_matches('"').to_ascii_lowercase().as_str(),
        "step" | "t" | "time" | "index"
    )
}

fn has_sequential_out_of_alphabet_index_col(
    rows: &[(usize, Vec<&str>)],
    alphabet_len: usize,
) -> bool {
    if rows.len() < 2 || rows.iter().any(|(_, cols)| cols.len() != 2) {
        return false;
    }
    let mut prev: Option<usize> = None;
    let mut has_out_of_alphabet = false;
    for (_, cols) in rows {
        let Ok(step) = cols[0].trim().trim_matches('"').parse::<usize>() else {
            return false;
        };
        if let Some(p) = prev
            && step != p.saturating_add(1)
        {
            return false;
        }
        prev = Some(step);
        if step >= alphabet_len {
            has_out_of_alphabet = true;
        }
    }
    has_out_of_alphabet
}

fn split_delimited_rows(raw: &str) -> Result<Vec<(usize, Vec<String>)>, MarkovIoError> {
    if raw.len() > MAX_MARKOV_IMPORT_BYTES {
        return Err(MarkovIoError::PayloadTooLarge { bytes: raw.len() });
    }
    let cleaned = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut delimiter: Option<char> = None;
    let mut rows = Vec::new();
    for (idx, line) in cleaned.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let delim = *delimiter.get_or_insert_with(|| {
            if trimmed.contains('\t') && !trimmed.contains(',') {
                '\t'
            } else if trimmed.contains(';') && !trimmed.contains(',') {
                ';'
            } else {
                ','
            }
        });
        let fields: Vec<String> = trimmed
            .split(delim)
            .map(|cell| cell.trim().trim_matches('"').to_string())
            .collect();
        rows.push((idx + 1, fields));
    }
    Ok(rows)
}

/// Parses an HMM observation sequence from CSV/TSV text (optional header and step-index column).
pub fn parse_hmm_observations_csv(
    raw: &str,
    symbol_names: &[String],
) -> Result<Vec<usize>, MarkovIoError> {
    let parsed_rows = split_delimited_rows(raw)?;
    let mut rows: Vec<(usize, Vec<&str>)> = Vec::new();
    let mut explicit_index_header = false;
    let mut checked_header = false;

    for (line_number, fields) in &parsed_rows {
        let cols: Vec<&str> = fields.iter().map(String::as_str).collect();
        if !checked_header {
            checked_header = true;
            if is_obs_csv_header(&cols, symbol_names) {
                explicit_index_header = cols.len() == 2 && is_index_column_header(cols[0]);
                continue;
            }
        }
        rows.push((*line_number, cols));
    }

    let skip_col0 = explicit_index_header
        || has_sequential_out_of_alphabet_index_col(&rows, symbol_names.len());
    let mut out = Vec::new();
    for (line_num, cols) in rows {
        let slice = if skip_col0 && cols.len() == 2 {
            &cols[1..]
        } else {
            &cols[..]
        };
        for col in slice {
            let sym = resolve_symbol_token(col, symbol_names)
                .map_err(|e| MarkovIoError::InvalidFormat(format!("Line {line_num}: {e}")))?;
            out.push(sym);
            if out.len() > MAX_OBSERVATION_SEQUENCE_LEN {
                return Err(MarkovIoError::ObservationLimitExceeded);
            }
        }
    }
    if out.is_empty() {
        return Err(MarkovIoError::InvalidFormat(
            "CSV contained no observations".to_string(),
        ));
    }
    Ok(out)
}

/// Parses a numeric transition or generator matrix from CSV/TSV text (optional non-numeric header).
pub fn parse_numeric_matrix_csv(raw: &str) -> Result<Vec<Vec<f64>>, MarkovIoError> {
    let parsed_rows = split_delimited_rows(raw)?;
    let mut rows = Vec::new();
    for (row_idx, (line_number, cols)) in parsed_rows.iter().enumerate() {
        if row_idx == 0 && cols.first().is_some_and(|c| c.parse::<f64>().is_err()) {
            continue;
        }
        let mut row = Vec::with_capacity(cols.len());
        for col in cols {
            let val = col.parse::<f64>().map_err(|_| {
                MarkovIoError::InvalidFormat(format!(
                    "Line {line_number}: invalid numeric matrix entry '{col}'"
                ))
            })?;
            if !val.is_finite() {
                return Err(MarkovIoError::InvalidFormat(format!(
                    "Line {line_number}: non-finite numeric matrix entry '{col}'"
                )));
            }
            row.push(val);
        }
        rows.push(row);
    }
    if rows.is_empty() {
        return Err(MarkovIoError::InvalidFormat(
            "CSV matrix is empty".to_string(),
        ));
    }
    Ok(rows)
}

/// Parses a JSON observation array (`[0, 1, "Make", ...]`) without external JSON dependencies.
pub fn parse_hmm_observations_json(
    raw: &str,
    symbol_names: &[String],
) -> Result<Vec<usize>, MarkovIoError> {
    if raw.len() > MAX_MARKOV_IMPORT_BYTES {
        return Err(MarkovIoError::PayloadTooLarge { bytes: raw.len() });
    }
    let cleaned = raw.strip_prefix('\u{feff}').unwrap_or(raw).trim();
    let bytes = cleaned.as_bytes();
    let mut pos = 0;
    let skip_ws = |p: &mut usize| {
        while *p < bytes.len() && bytes[*p].is_ascii_whitespace() {
            *p += 1;
        }
    };
    skip_ws(&mut pos);
    if bytes.get(pos) != Some(&b'[') {
        return Err(MarkovIoError::InvalidFormat(
            "Invalid JSON observation array: expected '['".to_string(),
        ));
    }
    pos += 1;
    skip_ws(&mut pos);
    if bytes.get(pos) == Some(&b']') {
        return Err(MarkovIoError::InvalidFormat(format!(
            "JSON observation count (0) must be in [1, {MAX_OBSERVATION_SEQUENCE_LEN}]"
        )));
    }
    let mut out = Vec::new();
    loop {
        skip_ws(&mut pos);
        let sym = parse_json_obs_element(bytes, &mut pos, out.len() + 1, symbol_names)?;
        out.push(sym);
        if out.len() > MAX_OBSERVATION_SEQUENCE_LEN {
            return Err(MarkovIoError::ObservationLimitExceeded);
        }
        skip_ws(&mut pos);
        match bytes.get(pos) {
            Some(b',') => pos += 1,
            Some(b']') => {
                pos += 1;
                skip_ws(&mut pos);
                if pos != bytes.len() {
                    return Err(MarkovIoError::InvalidFormat(
                        "Invalid JSON observation array: trailing tokens".to_string(),
                    ));
                }
                return Ok(out);
            }
            _ => {
                return Err(MarkovIoError::InvalidFormat(
                    "Invalid JSON observation array: expected ',' or ']'".to_string(),
                ));
            }
        }
    }
}

fn parse_json_obs_element(
    bytes: &[u8],
    pos: &mut usize,
    entry_no: usize,
    symbol_names: &[String],
) -> Result<usize, MarkovIoError> {
    if bytes.get(*pos) == Some(&b'"') {
        *pos += 1;
        let mut label = String::new();
        while *pos < bytes.len() {
            let b = bytes[*pos];
            *pos += 1;
            if b == b'"' {
                return resolve_symbol_token(&label, symbol_names)
                    .map_err(|e| MarkovIoError::InvalidFormat(format!("Entry {entry_no}: {e}")));
            }
            if b == b'\\' {
                if *pos >= bytes.len() {
                    break;
                }
                label.push(bytes[*pos] as char);
                *pos += 1;
            } else {
                label.push(b as char);
            }
        }
        return Err(MarkovIoError::InvalidFormat(
            "Invalid JSON observation array: unterminated string".to_string(),
        ));
    }
    let start = *pos;
    while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
        *pos += 1;
    }
    if start == *pos {
        return Err(MarkovIoError::InvalidFormat(format!(
            "Entry {entry_no}: expected integer index or quoted label"
        )));
    }
    let tok = std::str::from_utf8(&bytes[start..*pos]).map_err(|_| {
        MarkovIoError::InvalidFormat("Invalid UTF-8 in JSON observation array".to_string())
    })?;
    let idx = tok.parse::<usize>().map_err(|_| {
        MarkovIoError::InvalidFormat(format!("Entry {entry_no}: invalid integer '{tok}'"))
    })?;
    if idx >= symbol_names.len() {
        return Err(MarkovIoError::InvalidFormat(format!(
            "Entry {entry_no}: symbol {idx} out of bounds"
        )));
    }
    Ok(idx)
}

/// Imports a UTF-8 or UTF-8 BOM-prefixed Markov CSV or JSON observation array payload.
pub fn import_file_str(
    raw: &str,
    mode: MarkovImportMode,
    symbol_names: &[String],
) -> Result<MarkovImportData, MarkovIoError> {
    if raw.len() > MAX_MARKOV_IMPORT_BYTES {
        return Err(MarkovIoError::PayloadTooLarge { bytes: raw.len() });
    }
    let cleaned = raw.strip_prefix('\u{feff}').unwrap_or(raw).trim();
    if cleaned.is_empty() {
        return Err(MarkovIoError::EmptyPayload);
    }
    if cleaned.starts_with('[') {
        return parse_hmm_observations_json(cleaned, symbol_names)
            .map(MarkovImportData::HmmObservations);
    }
    match mode {
        MarkovImportMode::Hmm => {
            parse_hmm_observations_csv(cleaned, symbol_names).map(MarkovImportData::HmmObservations)
        }
        MarkovImportMode::Ctmc | MarkovImportMode::AbsorbingDtmc => {
            parse_numeric_matrix_csv(cleaned).map(MarkovImportData::NumericMatrix)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_markov_import_hmm_csv_json_and_matrix() {
        let symbols = vec!["Miss".to_string(), "Make".to_string()];
        let csv = "\u{feff}step,obs\n0,Miss\n1,Make\n2,1\n";
        let MarkovImportData::HmmObservations(obs) =
            import_file_str(csv, MarkovImportMode::Hmm, &symbols).expect("hmm csv")
        else {
            panic!("expected HmmObservations");
        };
        assert_eq!(obs, vec![0, 1, 1]);

        let json = r#"[0, "Make", "miss"]"#;
        let MarkovImportData::HmmObservations(obs_json) =
            import_file_str(json, MarkovImportMode::Hmm, &symbols).expect("hmm json")
        else {
            panic!("expected HmmObservations");
        };
        assert_eq!(obs_json, vec![0, 1, 0]);

        let mat_csv = "s0,s1\n0.7,0.3\n0.4,0.6\n";
        let MarkovImportData::NumericMatrix(rows) =
            import_file_str(mat_csv, MarkovImportMode::AbsorbingDtmc, &symbols).expect("mat")
        else {
            panic!("expected NumericMatrix");
        };
        assert_eq!(rows.len(), 2);
        assert!((rows[0][0] - 0.7).abs() < 1e-12);
    }
}
