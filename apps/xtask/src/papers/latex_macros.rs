//! LaTeX preprocessing helpers for HTML paper compilation: comment stripping,
//! document body extraction, and zero-argument `\newcommand` macro expansion.

use super::html_inline::take_balanced_until_brace;
use std::collections::BTreeMap;

/// Strips unescaped `%` comments from each line of a LaTeX source document.
pub(super) fn strip_latex_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        let mut escaped = false;
        let mut cut = line.len();
        for (i, ch) in line.char_indices() {
            if escaped {
                escaped = false;
                continue;
            }
            if ch == '\\' {
                escaped = true;
            } else if ch == '%' {
                cut = i;
                break;
            }
        }
        out.push_str(&line[..cut]);
        out.push('\n');
    }
    out
}

/// Extracts the slice between `\begin{document}` and `\end{document}`.
pub(super) fn extract_document_body(src: &str) -> &str {
    let start = src
        .find("\\begin{document}")
        .map(|i| i + "\\begin{document}".len())
        .unwrap_or(0);
    let end = src[start..]
        .find("\\end{document}")
        .map(|i| start + i)
        .unwrap_or(src.len());
    &src[start..end]
}

/// Parses zero-argument `\newcommand` / `\renewcommand` definitions from the LaTeX preamble.
pub(super) fn parse_zero_arg_newcommands(src: &str) -> BTreeMap<String, String> {
    let preamble = src
        .find("\\begin{document}")
        .map(|i| &src[..i])
        .unwrap_or("");
    let mut macros = BTreeMap::new();
    for line in preamble.lines() {
        let trimmed = line.trim();
        let rest = trimmed
            .strip_prefix("\\newcommand*")
            .or_else(|| trimmed.strip_prefix("\\newcommand"))
            .or_else(|| trimmed.strip_prefix("\\renewcommand*"))
            .or_else(|| trimmed.strip_prefix("\\renewcommand"));
        let Some(rest) = rest else {
            continue;
        };
        let rest = rest.trim_start();
        let Some(after_open) = rest.strip_prefix('{') else {
            continue;
        };
        let (name_raw, used_name) = take_balanced_until_brace(after_open);
        let Some(cmd_name) = name_raw.trim().strip_prefix('\\') else {
            continue;
        };
        if cmd_name.is_empty() || !cmd_name.chars().all(|c| c.is_ascii_alphabetic()) {
            continue;
        }
        let after_name = after_open[used_name..].trim_start();
        // Only expand zero-argument macros (skip `[1]`, `[2]`, etc. except `[0]`).
        let after_argc = if let Some(opt) = after_name.strip_prefix('[') {
            let Some((argc, tail)) = opt.split_once(']') else {
                continue;
            };
            if argc.trim() != "0" {
                continue;
            }
            tail.trim_start()
        } else {
            after_name
        };
        let Some(after_body_open) = after_argc.strip_prefix('{') else {
            continue;
        };
        let (body, _) = take_balanced_until_brace(after_body_open);
        macros.insert(cmd_name.to_string(), body.to_string());
    }
    macros
}

/// Expands zero-argument preamble macros at LaTeX command boundaries.
pub(super) fn expand_zero_arg_macros(src: &str, macros: &BTreeMap<String, String>) -> String {
    if macros.is_empty() {
        return src.to_string();
    }
    let mut out = String::with_capacity(src.len());
    let mut pos = 0usize;
    let bytes = src.as_bytes();
    while pos < bytes.len() {
        if bytes[pos] == b'\\' {
            let after_slash = &src[pos + 1..];
            let name_len = after_slash
                .find(|c: char| !c.is_ascii_alphabetic())
                .unwrap_or(after_slash.len());
            if name_len > 0 {
                let name = &after_slash[..name_len];
                if let Some(expansion) = macros.get(name) {
                    out.push_str(expansion);
                    pos += 1 + name_len;
                    continue;
                }
            }
        }
        let ch = src[pos..].chars().next().unwrap();
        out.push(ch);
        pos += ch.len_utf8();
    }
    out
}
