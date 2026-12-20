//! Bounded zero-dependency JSON parser for Vietoris-Rips point clouds.
// [cite:graph_parameters_rust]

use super::io::{
    ImportedCloud, MAX_VIETORIS_RIPS_POINTS, PointCloudIoError, finalize_imported_rows,
};
use crate::pure_math::statistics::tda::MAX_TDA_DIMENSION;

struct JsonScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonScanner<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), PointCloudIoError> {
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(PointCloudIoError::InvalidFormat(format!(
                "Invalid point-cloud JSON: expected '{}' at byte {}",
                expected as char, self.pos
            )))
        }
    }

    fn parse_f64(&mut self) -> Result<f64, PointCloudIoError> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let token = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| PointCloudIoError::InvalidFormat("Invalid UTF-8 in JSON".to_string()))?;
        let val = token.parse::<f64>().map_err(|_| {
            PointCloudIoError::InvalidFormat(format!("Invalid point-cloud JSON number '{token}'"))
        })?;
        if !val.is_finite() {
            return Err(PointCloudIoError::InvalidFormat(
                "Non-finite coordinate in point-cloud JSON".to_string(),
            ));
        }
        Ok(val)
    }

    fn parse_row(&mut self) -> Result<Vec<f64>, PointCloudIoError> {
        self.expect_byte(b'[')?;
        let mut row = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(row);
        }
        loop {
            if row.len() > MAX_TDA_DIMENSION {
                return Err(PointCloudIoError::DimensionOutOfRange {
                    line: 1,
                    columns: row.len() + 1,
                });
            }
            row.push(self.parse_f64()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(row);
                }
                _ => {
                    return Err(PointCloudIoError::InvalidFormat(
                        "Invalid point-cloud JSON: expected ',' or ']' in coordinate array"
                            .to_string(),
                    ));
                }
            }
        }
    }

    fn parse_matrix(&mut self) -> Result<Vec<Vec<f64>>, PointCloudIoError> {
        self.expect_byte(b'[')?;
        let mut rows = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(rows);
        }
        loop {
            if rows.len() >= MAX_VIETORIS_RIPS_POINTS {
                return Err(PointCloudIoError::PointLimitExceeded {
                    count: rows.len() + 1,
                });
            }
            rows.push(self.parse_row()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(rows);
                }
                _ => {
                    return Err(PointCloudIoError::InvalidFormat(
                        "Invalid point-cloud JSON: expected ',' or ']' in points array".to_string(),
                    ));
                }
            }
        }
    }
}

pub(super) fn parse_json_point_cloud(trimmed: &str) -> Result<ImportedCloud, PointCloudIoError> {
    let mut scanner = JsonScanner::new(trimmed);
    let rows = match scanner.peek() {
        Some(b'[') => scanner.parse_matrix()?,
        Some(b'{') => {
            scanner.expect_byte(b'{')?;
            scanner.skip_ws();
            let rest = &trimmed[scanner.pos..];
            let Some(after_key) = rest.strip_prefix("\"points\"") else {
                return Err(PointCloudIoError::InvalidFormat(
                    "Invalid point-cloud JSON: expected top-level array or {\"points\": [...]}"
                        .to_string(),
                ));
            };
            scanner.pos = trimmed.len() - after_key.len();
            scanner.expect_byte(b':')?;
            let matrix = scanner.parse_matrix()?;
            scanner.expect_byte(b'}')?;
            matrix
        }
        _ => {
            return Err(PointCloudIoError::InvalidFormat(
                "Invalid point-cloud JSON: expected '[' or '{'".to_string(),
            ));
        }
    };
    if scanner.peek().is_some() {
        return Err(PointCloudIoError::InvalidFormat(
            "Invalid point-cloud JSON: unexpected trailing characters".to_string(),
        ));
    }
    finalize_imported_rows(rows)
}
