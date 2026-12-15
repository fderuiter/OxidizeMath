//! Compact build-time BibTeX table, DOI, arXiv, and external reference link matching for
//! [`super::resolve_citation_reference_links`].

use super::ExternalCitationLink;
use std::collections::BTreeSet;

struct BibEntry {
    key: &'static str,
    norm_title_words: &'static [&'static str],
    authors: &'static [&'static str],
    year: &'static str,
    ambiguous_author_year: bool,
    unique_coauthors: &'static [&'static str],
    unique_title_words: &'static [&'static str],
    label: &'static str,
    url: &'static str,
}

include!(concat!(env!("OUT_DIR"), "/bib_entries.rs"));

const STOP_WORDS: &[&str] = &[
    "a", "an", "and", "by", "for", "from", "in", "into", "of", "on", "the", "to", "via", "with",
];

#[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
fn fold_ascii_char(ch: char, out: &mut String) {
    match ch {
        'ä' | 'á' | 'à' | 'â' | 'ã' | 'å' | 'Ä' | 'Á' | 'À' | 'Â' | 'Ã' | 'Å' => {
            out.push('a')
        }
        'ë' | 'é' | 'è' | 'ê' | 'Ë' | 'É' | 'È' | 'Ê' => out.push('e'),
        'ï' | 'í' | 'ì' | 'î' | 'Ï' | 'Í' | 'Ì' | 'Î' => out.push('i'),
        'ö' | 'ó' | 'ò' | 'ô' | 'õ' | 'ø' | 'ő' | 'Ö' | 'Ó' | 'Ò' | 'Ô' | 'Õ' | 'Ø' | 'Ő' =>
        {
            out.push('o');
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

fn fold_bibtex_accents(text: &str) -> String {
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
        fold_ascii_char(ch, &mut out);
    }
    out
}

fn content_words(text: &str) -> Vec<String> {
    let folded = fold_bibtex_accents(text);
    folded
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_ascii_lowercase)
        .filter(|w| !STOP_WORDS.contains(&w.as_str()))
        .collect()
}

fn extract_arxiv_id(text: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let idx = lower.find("arxiv:")?;
    let after = &text[idx + 6..];
    let id: String = after
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '.' || *c == '/' || *c == '-')
        .collect();
    let trimmed = id.trim_end_matches('.');
    (trimmed.len() >= 7 && trimmed.chars().any(|c| c.is_ascii_digit())).then(|| trimmed.to_string())
}

fn extract_http_url(text: &str) -> Option<String> {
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

fn clause_tokens(clause: &str) -> Vec<String> {
    let folded = fold_bibtex_accents(clause);
    let mut tokens = content_words(&folded);
    for raw in folded.split_whitespace() {
        let joined: String = raw
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .collect::<String>()
            .to_ascii_lowercase();
        if joined.len() >= 3 && !tokens.contains(&joined) {
            tokens.push(joined);
        }
    }
    tokens
}

fn raw_key_tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
        .filter(|w| w.len() >= 4)
        .map(str::to_ascii_lowercase)
        .collect()
}

fn contains_word_subsequence(haystack: &[String], needle: &[&str]) -> bool {
    if needle.len() < 3 || needle.len() > haystack.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|w| w.iter().zip(needle).all(|(a, b)| a == b))
}

fn extract_inline_citation_links(citation: &str) -> Vec<ExternalCitationLink> {
    let mut links = Vec::new();
    if let Some(id) = extract_arxiv_id(citation) {
        links.push(ExternalCitationLink {
            label: format!("arXiv:{id}"),
            url: format!("https://arxiv.org/abs/{id}"),
        });
    }
    let mut search_from = 0_usize;
    while let Some(rel) = citation[search_from..].find("10.") {
        let idx = search_from + rel;
        let candidate: String = citation[idx..]
            .chars()
            .take_while(|c| !c.is_whitespace() && !matches!(c, ')' | ']' | ';' | ','))
            .collect();
        let doi = candidate.trim_end_matches('.');
        if doi.contains('/') && doi.len() >= 8 {
            links.push(ExternalCitationLink {
                label: format!("DOI: {doi}"),
                url: format!("https://doi.org/{doi}"),
            });
        }
        search_from = idx + candidate.len().max(3);
    }
    if let Some(url) = extract_http_url(citation) {
        if !url.contains("doi.org/") && !url.contains("arxiv.org/") {
            links.push(ExternalCitationLink {
                label: "External Reference".to_string(),
                url,
            });
        }
    }
    links
}

fn clause_contains(clause: &[String], target: &str) -> bool {
    clause.iter().any(|tok| tok == target)
}

fn clause_matches_author_year(entry: &BibEntry, clause: &[String]) -> bool {
    let Some(&first) = entry.authors.first() else {
        return false;
    };
    if entry.year.len() != 4
        || !clause_contains(clause, entry.year)
        || !clause_contains(clause, first)
    {
        return false;
    }
    let short_surname_ok = first.len() >= 3
        || entry
            .authors
            .iter()
            .skip(1)
            .any(|ca| clause_contains(clause, ca))
        || entry
            .norm_title_words
            .iter()
            .any(|tw| tw.len() >= 4 && clause_contains(clause, tw));
    if !short_surname_ok {
        return false;
    }
    if !entry.ambiguous_author_year {
        return true;
    }
    entry
        .unique_coauthors
        .iter()
        .any(|ca| clause_contains(clause, ca))
        || entry
            .unique_title_words
            .iter()
            .any(|tw| clause_contains(clause, tw))
}

fn entry_matches_citation(
    entry: &BibEntry,
    key_tokens: &[String],
    cit_words: &[String],
    clauses: &[Vec<String>],
) -> bool {
    let explicit_key = entry.key.len() >= 5
        && (entry.key.chars().any(|c| c.is_ascii_digit())
            || entry.key.contains('_')
            || entry.key.contains('-'))
        && clause_contains(key_tokens, entry.key);
    if explicit_key || contains_word_subsequence(cit_words, entry.norm_title_words) {
        return true;
    }
    clauses
        .iter()
        .any(|clause| clause_matches_author_year(entry, clause))
}

/// Matches a citation string against pre-parsed `papers/references.bib` DOI, arXiv, and URL entries.
#[doc(hidden)]
pub fn resolve_citation_reference_links(citation: &str) -> Vec<ExternalCitationLink> {
    if citation.trim().is_empty() {
        return Vec::new();
    }
    let key_tokens = raw_key_tokens(citation);
    let cit_words = content_words(citation);
    let clauses: Vec<Vec<String>> = citation.split(';').map(clause_tokens).collect();
    let mut seen_urls = BTreeSet::new();
    let mut out = Vec::new();

    for link in extract_inline_citation_links(citation) {
        if seen_urls.insert(link.url.clone()) {
            out.push(link);
        }
    }
    for entry in BIB_ENTRIES {
        if entry_matches_citation(entry, &key_tokens, &cit_words, &clauses)
            && seen_urls.insert(entry.url.to_string())
        {
            out.push(ExternalCitationLink {
                label: entry.label.to_string(),
                url: entry.url.to_string(),
            });
        }
    }
    out
}
