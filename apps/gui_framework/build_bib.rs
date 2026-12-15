//! Build-time compiler turning `papers/references.bib` into a compact static Rust slice
//! (`OUT_DIR/bib_entries.rs`) so runtime builds embed zero raw BibTeX bytes.
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::build_stage::write_if_changed;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

const BIB_STOP_WORDS: &[&str] = &[
    "a", "an", "and", "by", "for", "from", "in", "into", "of", "on", "the", "to", "via", "with",
];

fn normalize_bibtex_accents(text: &str) -> String {
    let stripped = text
        .replace("\\\"", "")
        .replace("\\'", "")
        .replace("\\`", "")
        .replace("\\^", "")
        .replace("\\~", "")
        .replace("\\c", "")
        .replace("\\l", "l");
    let mut out = String::with_capacity(stripped.len());
    for ch in stripped.chars() {
        match ch {
            'ä' | 'á' | 'à' | 'â' | 'ã' | 'å' | 'Ä' | 'Á' | 'À' | 'Â' | 'Ã' | 'Å' => {
                out.push('a')
            }
            'ë' | 'é' | 'è' | 'ê' | 'Ë' | 'É' | 'È' | 'Ê' => out.push('e'),
            'ï' | 'í' | 'ì' | 'î' | 'Ï' | 'Í' | 'Ì' | 'Î' => out.push('i'),
            'ö' | 'ó' | 'ò' | 'ô' | 'õ' | 'ø' | 'ő' | 'Ö' | 'Ó' | 'Ò' | 'Ô' | 'Õ' | 'Ø' | 'Ő' => {
                out.push('o')
            }
            'ü' | 'ú' | 'ù' | 'û' | 'ű' | 'Ü' | 'Ú' | 'Ù' | 'Û' | 'Ű' => out.push('u'),
            'ç' | 'ć' | 'č' | 'Ç' | 'Ć' | 'Č' => out.push('c'),
            'ñ' | 'ń' | 'Ñ' | 'Ń' => out.push('n'),
            'ł' | 'Ł' => out.push('l'),
            'ś' | 'š' | 'Ś' | 'Š' => out.push('s'),
            'ź' | 'ż' | 'ž' | 'Ź' | 'Ż' | 'Ž' => out.push('z'),
            'ß' => out.push_str("ss"),
            other => out.push(other),
        }
    }
    out
}

fn title_content_words(text: &str) -> Vec<String> {
    normalize_bibtex_accents(text)
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_ascii_lowercase)
        .filter(|w| !BIB_STOP_WORDS.contains(&w.as_str()))
        .collect()
}

fn find_arxiv_id(text: &str) -> Option<String> {
    let idx = text.to_ascii_lowercase().find("arxiv:")?;
    let id: String = text[idx + 6..]
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '/' | '-'))
        .collect();
    let trimmed = id.trim_end_matches('.');
    (trimmed.len() >= 7 && trimmed.chars().any(|c| c.is_ascii_digit())).then(|| trimmed.to_string())
}

fn find_http_url(text: &str) -> Option<String> {
    let start = text.find("https://").or_else(|| text.find("http://"))?;
    let url: String = text[start..]
        .chars()
        .take_while(|c| {
            !c.is_whitespace() && !matches!(c, '}' | ')' | ']' | '>' | '"' | '\'' | '\\')
        })
        .collect();
    let trimmed = url.trim_end_matches(['.', ',', ';']);
    (trimmed.len() > 10).then(|| trimmed.to_string())
}

struct ParsedBibEntry {
    key: String,
    norm_title_words: Vec<String>,
    authors: Vec<String>,
    year: String,
    ambiguous_author_year: bool,
    unique_coauthors: Vec<String>,
    unique_title_words: Vec<String>,
    label: String,
    url: String,
}

fn read_balanced_braces(chars: &[char], mut idx: usize) -> Option<(String, usize)> {
    let mut depth = 1_usize;
    let start = idx;
    while idx < chars.len() {
        if chars[idx] == '{' {
            depth += 1;
        } else if chars[idx] == '}' {
            depth -= 1;
            if depth == 0 {
                let inner: String = chars[start..idx].iter().collect();
                return Some((inner, idx + 1));
            }
        }
        idx += 1;
    }
    None
}

fn read_bib_field_value(chars: &[char], i: &mut usize) -> Option<String> {
    let len = chars.len();
    if *i >= len {
        return None;
    }
    if chars[*i] == '{' {
        let (raw, next_i) = read_balanced_braces(chars, *i + 1)?;
        *i = next_i;
        Some(raw)
    } else if chars[*i] == '"' {
        let start = *i + 1;
        *i += 1;
        while *i < len && chars[*i] != '"' {
            *i += 1;
        }
        let raw: String = chars[start..(*i).min(len)].iter().collect();
        *i = (*i + 1).min(len);
        Some(raw)
    } else {
        let start = *i;
        while *i < len && !chars[*i].is_whitespace() && chars[*i] != ',' && chars[*i] != '}' {
            *i += 1;
        }
        Some(chars[start..*i].iter().collect())
    }
}

fn parse_bib_fields(body: &str) -> BTreeMap<String, String> {
    let chars: Vec<char> = body.chars().collect();
    let (mut i, len) = (0, chars.len());
    let mut fields = BTreeMap::new();
    while i < len {
        while i < len && !chars[i].is_ascii_alphabetic() {
            i += 1;
        }
        let key_start = i;
        while i < len && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '-') {
            i += 1;
        }
        if key_start == i {
            break;
        }
        let field_name: String = chars[key_start..i].iter().collect();
        while i < len && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= len || chars[i] != '=' {
            continue;
        }
        i += 1;
        while i < len && chars[i].is_whitespace() {
            i += 1;
        }
        let Some(val) = read_bib_field_value(&chars, &mut i) else {
            break;
        };
        let cleaned = val.replace(['{', '}'], "");
        fields.insert(
            field_name.to_ascii_lowercase(),
            cleaned.split_whitespace().collect::<Vec<_>>().join(" "),
        );
    }
    fields
}

fn resolve_bib_url(key: &str, fields: &BTreeMap<String, String>) -> Option<(String, String)> {
    if let Some(raw_doi) = fields.get("doi") {
        let doi = raw_doi
            .trim()
            .trim_start_matches("https://doi.org/")
            .trim_start_matches("http://doi.org/")
            .trim();
        if !doi.is_empty() {
            return Some((format!("DOI: {doi}"), format!("https://doi.org/{doi}")));
        }
    }
    if let Some(eprint) = fields.get("eprint") {
        let id = eprint.trim().trim_start_matches("arXiv:").trim();
        if !id.is_empty() {
            return Some((format!("arXiv:{id}"), format!("https://arxiv.org/abs/{id}")));
        }
    }
    for field in ["journal", "howpublished", "note", "pages", "url"] {
        if let Some(val) = fields.get(field) {
            if let Some(id) = find_arxiv_id(val) {
                return Some((format!("arXiv:{id}"), format!("https://arxiv.org/abs/{id}")));
            }
            if let Some(url) = find_http_url(val) {
                return Some((format!("Reference ({key})"), url));
            }
        }
    }
    None
}

fn extract_author_surnames(author_field: &str) -> Vec<String> {
    let folded = normalize_bibtex_accents(author_field);
    let mut out = Vec::new();
    for raw_person in folded.split(" and ") {
        let person = raw_person.trim();
        if person.is_empty() || person.eq_ignore_ascii_case("others") {
            continue;
        }
        let raw_surname = if let Some((before_comma, _)) = person.split_once(',') {
            before_comma.split_whitespace().last().unwrap_or("")
        } else {
            person.split_whitespace().last().unwrap_or("")
        };
        let norm: String = raw_surname
            .chars()
            .filter(|c| c.is_ascii_alphabetic())
            .collect::<String>()
            .to_ascii_lowercase();
        if !norm.is_empty() && !out.contains(&norm) {
            out.push(norm);
        }
    }
    out
}

fn populate_disambiguation(entries: &mut [ParsedBibEntry]) {
    let mut groups: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
    for (idx, entry) in entries.iter().enumerate() {
        if let Some(first) = entry.authors.first() {
            if !first.is_empty() && entry.year.len() == 4 {
                groups
                    .entry((first.clone(), entry.year.clone()))
                    .or_default()
                    .push(idx);
            }
        }
    }
    for indices in groups.values() {
        if indices.len() < 2 {
            continue;
        }
        for &idx in indices {
            let mut coauthors: Vec<String> = entries[idx]
                .authors
                .iter()
                .skip(1)
                .filter(|ca| {
                    indices
                        .iter()
                        .all(|&other| other == idx || !entries[other].authors.contains(ca))
                })
                .cloned()
                .collect();
            coauthors.sort();
            coauthors.dedup();
            let mut title_words: Vec<String> = entries[idx]
                .norm_title_words
                .iter()
                .filter(|tw| {
                    tw.len() >= 4
                        && indices.iter().all(|&other| {
                            other == idx || !entries[other].norm_title_words.contains(tw)
                        })
                })
                .cloned()
                .collect();
            title_words.sort();
            title_words.dedup();
            entries[idx].ambiguous_author_year = true;
            entries[idx].unique_coauthors = coauthors;
            entries[idx].unique_title_words = title_words;
        }
    }
}

fn parse_bibtex_entries(raw_bib: &str) -> Vec<ParsedBibEntry> {
    let mut entries = Vec::new();
    for chunk in raw_bib.split('@').skip(1) {
        let Some((header, rest)) = chunk.split_once('{') else {
            continue;
        };
        if header.trim().eq_ignore_ascii_case("comment") {
            continue;
        }
        let Some((key, body)) = rest.split_once(',') else {
            continue;
        };
        let key = key.trim();
        let fields = parse_bib_fields(body);
        let Some((label, url)) = resolve_bib_url(key, &fields) else {
            continue;
        };
        let title = fields.get("title").map(String::as_str).unwrap_or("");
        let author = fields.get("author").map(String::as_str).unwrap_or("");
        let year = fields
            .get("year")
            .map(|y| y.trim().to_string())
            .unwrap_or_default();
        entries.push(ParsedBibEntry {
            key: key.to_ascii_lowercase(),
            norm_title_words: title_content_words(title),
            authors: extract_author_surnames(author),
            year,
            ambiguous_author_year: false,
            unique_coauthors: Vec::new(),
            unique_title_words: Vec::new(),
            label,
            url,
        });
    }
    entries.sort_by(|a, b| a.key.cmp(&b.key).then_with(|| a.url.cmp(&b.url)));
    populate_disambiguation(&mut entries);
    entries
}

fn write_str_slice(out: &mut String, items: &[String]) {
    out.push_str("&[");
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{item:?}");
    }
    out.push(']');
}

fn emit_bib_entries_rs(entries: &[ParsedBibEntry]) -> String {
    let mut out = String::from("const BIB_ENTRIES: &[BibEntry] = &[\n");
    for entry in entries {
        out.push_str("    BibEntry {\n");
        let _ = writeln!(out, "        key: {:?},", entry.key);
        out.push_str("        norm_title_words: ");
        write_str_slice(&mut out, &entry.norm_title_words);
        out.push_str(",\n        authors: ");
        write_str_slice(&mut out, &entry.authors);
        let _ = writeln!(out, ",\n        year: {:?},", entry.year);
        let _ = writeln!(
            out,
            "        ambiguous_author_year: {},",
            entry.ambiguous_author_year
        );
        out.push_str("        unique_coauthors: ");
        write_str_slice(&mut out, &entry.unique_coauthors);
        out.push_str(",\n        unique_title_words: ");
        write_str_slice(&mut out, &entry.unique_title_words);
        let _ = writeln!(out, ",\n        label: {:?},", entry.label);
        let _ = writeln!(out, "        url: {:?},", entry.url);
        out.push_str("    },\n");
    }
    out.push_str("];\n");
    out
}

/// Parses `bib_rel` at build time and writes deterministic static Rust entries to `dst_path`.
pub fn generate_bib_entries(bib_rel: &str, dst_path: &Path) {
    println!("cargo:rerun-if-changed=build_bib.rs");
    let src = Path::new(bib_rel);
    let raw = if src.is_file() {
        println!("cargo:rerun-if-changed={bib_rel}");
        fs::read_to_string(src).unwrap_or_default()
    } else {
        String::new()
    };
    let entries = parse_bibtex_entries(&raw);
    let generated = emit_bib_entries_rs(&entries);
    write_if_changed(dst_path, generated.as_bytes());
}
