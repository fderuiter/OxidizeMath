use crate::toml_lite::{strip_toml_comment, unquote_str_slice};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(super) struct ParsedSections {
    /// Normalized non-comment lines per section header (preserving order for `[[...]]` arrays).
    pub(super) raw_lines: BTreeMap<String, Vec<String>>,
    /// Key-value maps for flat table sections.
    pub(super) kv_tables: BTreeMap<String, BTreeMap<String, String>>,
    /// Sections that contained malformed or multi-line entries incompatible with key-level diffing.
    pub(super) complex_sections: BTreeSet<String>,
}

pub(super) fn parse_toml_sections(src: &str) -> ParsedSections {
    let mut parsed = ParsedSections::default();
    let mut current = String::new();
    let mut nesting: i32 = 0;

    for raw_line in src.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if nesting == 0 && line.starts_with('[') && line.ends_with(']') {
            let header = line.trim_start_matches('[').trim_end_matches(']').trim();
            current = header.to_string();
            parsed.raw_lines.entry(current.clone()).or_default();
            if line.starts_with("[[") {
                parsed
                    .raw_lines
                    .entry(current.clone())
                    .or_default()
                    .push(line.to_string());
            }
            continue;
        }
        parsed
            .raw_lines
            .entry(current.clone())
            .or_default()
            .push(line.to_string());

        let prev_nesting = nesting;
        update_bracket_nesting(line, &mut nesting);
        if prev_nesting != 0 || nesting != 0 {
            parsed.complex_sections.insert(current.clone());
            continue;
        }
        if let Some((raw_k, raw_v)) = line.split_once('=') {
            let key = normalize_toml_key(raw_k);
            let val = raw_v.trim().to_string();
            if key.is_empty() || val.is_empty() {
                parsed.complex_sections.insert(current.clone());
            } else {
                parsed
                    .kv_tables
                    .entry(current.clone())
                    .or_default()
                    .insert(key, val);
            }
        } else {
            parsed.complex_sections.insert(current.clone());
        }
    }
    parsed
}

pub(super) fn normalize_toml_key(raw_key: &str) -> String {
    unquote_str_slice(raw_key)
        .unwrap_or_else(|| raw_key.trim())
        .to_string()
}

fn update_bracket_nesting(line: &str, depth: &mut i32) {
    let mut in_quotes = false;
    let mut escaped = false;
    for ch in line.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            escaped = true;
        } else if ch == '"' {
            in_quotes = !in_quotes;
        } else if !in_quotes {
            if ch == '[' || ch == '{' {
                *depth += 1;
            } else if ch == ']' || ch == '}' {
                *depth = (*depth - 1).max(0);
            }
        }
    }
}

pub(super) fn collect_changed_keys(
    head: Option<&BTreeMap<String, String>>,
    staged: Option<&BTreeMap<String, String>>,
) -> Vec<String> {
    let mut keys = BTreeSet::new();
    if let Some(m) = head {
        keys.extend(m.keys().cloned());
    }
    if let Some(m) = staged {
        keys.extend(m.keys().cloned());
    }
    keys.into_iter()
        .filter(|k| head.and_then(|m| m.get(k)) != staged.and_then(|m| m.get(k)))
        .collect()
}

pub(super) fn parse_array_table_entries(
    lines: &[String],
    header: &str,
) -> Option<BTreeMap<BTreeMap<String, String>, usize>> {
    let mut counts: BTreeMap<BTreeMap<String, String>, usize> = BTreeMap::new();
    let mut current: Option<BTreeMap<String, String>> = None;
    for line in lines {
        if line == header {
            if let Some(entry) = current.replace(BTreeMap::new()) {
                *counts.entry(entry).or_insert(0) += 1;
            }
            continue;
        }
        let entry = current.as_mut()?;
        let (raw_k, raw_v) = line.split_once('=')?;
        let key = normalize_toml_key(raw_k);
        let val = raw_v.trim().to_string();
        if key.is_empty() || val.is_empty() || entry.insert(key, val).is_some() {
            return None;
        }
    }
    if let Some(entry) = current {
        *counts.entry(entry).or_insert(0) += 1;
    }
    Some(counts)
}
