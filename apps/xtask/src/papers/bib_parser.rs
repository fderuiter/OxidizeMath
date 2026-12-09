//! Pure-Rust BibTeX parser for `papers/references.bib` (zero external dependencies).

use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct BibEntry {
    pub key: String,
    pub author: String,
    pub title: String,
    pub venue: String,
    pub year: String,
    pub doi: String,
    pub url: String,
}

impl BibEntry {
    pub(super) fn format_citation_text(&self) -> String {
        let mut parts = Vec::new();
        if !self.author.is_empty() {
            parts.push(self.author.clone());
        }
        if !self.title.is_empty() {
            parts.push(format!("\"{}\"", self.title));
        }
        if !self.venue.is_empty() {
            parts.push(self.venue.clone());
        }
        if !self.year.is_empty() {
            parts.push(format!("({})", self.year));
        }
        if !self.doi.is_empty() {
            parts.push(format!("doi:{}", self.doi));
        }
        if parts.is_empty() {
            self.key.clone()
        } else {
            parts.join(". ")
        }
    }
}

/// Parses a `.bib` file into a deterministic `BTreeMap` keyed by BibTeX citation key.
pub(super) fn parse_bibtex(input: &str) -> BTreeMap<String, BibEntry> {
    let mut entries = BTreeMap::new();
    let bytes = input.as_bytes();
    let mut idx = 0usize;

    while idx < bytes.len() {
        let Some(rel_at) = input[idx..].find('@') else {
            break;
        };
        idx += rel_at + 1;
        let Some(rel_brace) = input[idx..].find('{') else {
            break;
        };
        let entry_type = input[idx..idx + rel_brace].trim().to_ascii_lowercase();
        idx += rel_brace + 1;
        let Some((block, next_idx)) = extract_balanced_block(input, idx) else {
            break;
        };
        idx = next_idx;
        if matches!(entry_type.as_str(), "comment" | "preamble" | "string") {
            continue;
        }
        if let Some(entry) = parse_entry_block(block) {
            entries.insert(entry.key.clone(), entry);
        }
    }
    entries
}

fn extract_balanced_block(input: &str, start: usize) -> Option<(&str, usize)> {
    let mut depth = 1usize;
    for (offset, ch) in input[start..].char_indices() {
        if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
            if depth == 0 {
                return Some((&input[start..start + offset], start + offset + 1));
            }
        }
    }
    None
}

fn parse_entry_block(block: &str) -> Option<BibEntry> {
    let comma = block.find(',')?;
    let key = block[..comma].trim().to_string();
    if key.is_empty() {
        return None;
    }
    let mut entry = BibEntry {
        key,
        ..BibEntry::default()
    };
    let mut rest = &block[comma + 1..];
    while let Some(eq) = rest.find('=') {
        let field_name = rest[..eq]
            .trim()
            .trim_start_matches(',')
            .trim()
            .to_ascii_lowercase();
        let after_eq = rest[eq + 1..].trim_start();
        let (val, consumed) = read_bib_value(after_eq);
        let cleaned = clean_bib_value(&val);
        match field_name.as_str() {
            "author" => entry.author = cleaned,
            "title" => entry.title = cleaned,
            "journal" | "booktitle" | "publisher" if entry.venue.is_empty() => {
                entry.venue = cleaned;
            }
            "year" => entry.year = cleaned,
            "doi" => entry.doi = cleaned,
            "url" => entry.url = cleaned,
            _ => {}
        }
        rest = after_eq[consumed..].trim_start();
        if let Some(stripped) = rest.strip_prefix(',') {
            rest = stripped;
        }
    }
    Some(entry)
}

fn read_bib_value(s: &str) -> (String, usize) {
    if let Some(after_open) = s.strip_prefix('{') {
        let mut depth = 1usize;
        for (i, ch) in after_open.char_indices() {
            if ch == '{' {
                depth += 1;
            } else if ch == '}' {
                depth -= 1;
                if depth == 0 {
                    return (after_open[..i].to_string(), i + 2);
                }
            }
        }
        return (after_open.to_string(), s.len());
    }
    if let Some(after_quote) = s.strip_prefix('"') {
        let mut escaped = false;
        for (i, ch) in after_quote.char_indices() {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                return (after_quote[..i].to_string(), i + 2);
            }
        }
        return (after_quote.to_string(), s.len());
    }
    let end = s.find([',', '\n']).unwrap_or(s.len());
    (s[..end].trim().to_string(), end)
}

fn clean_bib_value(s: &str) -> String {
    s.replace(['{', '}'], "")
        .replace("\\&", "&")
        .replace('\n', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}
