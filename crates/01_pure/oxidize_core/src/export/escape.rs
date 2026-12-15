//! RFC 4180 + CWE-1236 CSV escaping, RFC 8259 JSON string escaping, and UTF-8 BOM stripping.

use std::fmt::Write as _;

/// Strips a leading UTF-8 byte-order mark (`U+FEFF`) if present.
#[inline]
#[must_use]
pub fn strip_utf8_bom(text: &str) -> &str {
    text.strip_prefix('\u{feff}').unwrap_or(text)
}

/// Sanitizes a CSV field value under RFC 4180 and mitigates spreadsheet formula injection (CWE-1236).
///
/// Prefixes formula trigger characters (`=`, `+`, `-`, `@`, `\t`, `\r`, or whitespace-prefixed
/// `=`, `+`, `-`, `@`) with a single quote, and wraps fields containing commas, double quotes,
/// formula characters, or line breaks in RFC 4180 double quotes.
#[must_use]
pub fn escape_csv_field(field: &str) -> String {
    let starts_with_formula = field.starts_with(['=', '+', '-', '@', '\t', '\r'])
        || (field.starts_with(char::is_whitespace)
            && field.trim_start().starts_with(['=', '+', '-', '@']));
    let has_formula_char = field.contains(['=', '+', '-', '@']);

    let content = if starts_with_formula {
        format!("'{field}")
    } else {
        field.to_string()
    };

    let needs_quotes = starts_with_formula
        || has_formula_char
        || field.contains(',')
        || field.contains('"')
        || field.contains('\n')
        || field.contains('\r');

    if needs_quotes {
        let escaped = content.replace('"', "\"\"");
        format!("\"{escaped}\"")
    } else {
        content
    }
}

/// Escapes special JSON string characters under RFC 8259.
#[must_use]
pub fn escape_json_string(input: &str) -> String {
    let mut escaped = String::with_capacity(input.len());
    for c in input.chars() {
        match c {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            '\x08' => escaped.push_str("\\b"),
            '\x0C' => escaped.push_str("\\f"),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(escaped, "\\u{:04x}", c as u32);
            }
            c => escaped.push(c),
        }
    }
    escaped
}
