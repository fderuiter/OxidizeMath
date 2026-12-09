//! Inline LaTeX-to-HTML5 + MathML renderer and bibliography citation collector.

use super::bib_parser::BibEntry;
use super::index_html::escape_html;
use super::latex_math::render_mathml;
use std::collections::BTreeMap;

pub(super) struct CompileState<'a> {
    pub bib: &'a BTreeMap<String, BibEntry>,
    pub cited_keys: Vec<String>,
    pub sim_count: usize,
}

impl<'a> CompileState<'a> {
    pub(super) fn new(bib: &'a BTreeMap<String, BibEntry>) -> Self {
        Self {
            bib,
            cited_keys: Vec::new(),
            sim_count: 0,
        }
    }

    pub(super) fn cite_number(&mut self, key: &str) -> usize {
        if let Some(pos) = self.cited_keys.iter().position(|k| k == key) {
            pos + 1
        } else {
            self.cited_keys.push(key.to_string());
            self.cited_keys.len()
        }
    }
}

pub(super) fn render_inline(src: &str, state: &mut CompileState<'_>) -> String {
    let mut out = String::with_capacity(src.len());
    let mut pos = 0usize;
    let bytes = src.as_bytes();

    while pos < bytes.len() {
        let rest = &src[pos..];
        if let Some((fragment, consumed)) = try_render_inline_math(rest) {
            out.push_str(&fragment);
            pos += consumed;
            continue;
        }
        if rest.starts_with('\\') {
            let (fragment, consumed) = render_inline_command(rest, state);
            out.push_str(&fragment);
            pos += consumed;
            continue;
        }
        if let Some((entity, consumed)) = try_render_typography(rest) {
            out.push_str(entity);
            pos += consumed;
            continue;
        }
        let ch = rest.chars().next().unwrap();
        match ch {
            '~' => out.push_str("&nbsp;"),
            '{' | '}' => {}
            _ => out.push_str(&escape_html(&ch.to_string())),
        }
        pos += ch.len_utf8();
    }
    out
}

fn try_render_inline_math(rest: &str) -> Option<(String, usize)> {
    if let Some(after) = rest.strip_prefix("$$") {
        let end = after.find("$$")?;
        return Some((render_mathml(&after[..end], true), 4 + end));
    }
    if let Some(after) = rest.strip_prefix("\\[") {
        let end = after.find("\\]")?;
        return Some((render_mathml(&after[..end], true), 4 + end));
    }
    if let Some(after) = rest.strip_prefix('$') {
        let end = find_unescaped_dollar(after)?;
        return Some((render_mathml(&after[..end], false), 2 + end));
    }
    if let Some(after) = rest.strip_prefix("\\(") {
        let end = after.find("\\)")?;
        return Some((render_mathml(&after[..end], false), 4 + end));
    }
    None
}

fn try_render_typography(rest: &str) -> Option<(&'static str, usize)> {
    if rest.starts_with("---") {
        Some(("&mdash;", 3))
    } else if rest.starts_with("--") {
        Some(("&ndash;", 2))
    } else if rest.starts_with("``") {
        Some(("&ldquo;", 2))
    } else if rest.starts_with("''") {
        Some(("&rdquo;", 2))
    } else {
        None
    }
}

fn find_unescaped_dollar(s: &str) -> Option<usize> {
    let mut escaped = false;
    for (i, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
        } else if ch == '$' {
            return Some(i);
        }
    }
    None
}

fn render_inline_command(rest: &str, state: &mut CompileState<'_>) -> (String, usize) {
    let after_slash = &rest[1..];
    let Some(first) = after_slash.chars().next() else {
        return (String::new(), 1);
    };
    if !first.is_ascii_alphabetic() {
        let out = match first {
            '%' | '_' | '&' | '$' | '#' | '{' | '}' => escape_html(&first.to_string()),
            '\\' => "<br>".to_string(),
            ',' | ';' | ' ' => " ".to_string(),
            _ => String::new(),
        };
        return (out, 1 + first.len_utf8());
    }
    let name_len = after_slash
        .find(|c: char| !c.is_ascii_alphabetic())
        .unwrap_or(after_slash.len());
    let name = &after_slash[..name_len];
    let mut consumed = 1 + name_len;
    let mut tail = &rest[consumed..];
    if tail.starts_with('[')
        && let Some(close) = tail.find(']')
    {
        consumed += close + 1;
        tail = &rest[consumed..];
    }
    dispatch_inline_command(name, tail, consumed, state)
}

fn dispatch_inline_command(
    name: &str,
    tail: &str,
    consumed: usize,
    state: &mut CompileState<'_>,
) -> (String, usize) {
    match name {
        "textbf" | "mathbf" => wrap_braced(tail, consumed, "strong", state),
        "textit" | "emph" => wrap_braced(tail, consumed, "em", state),
        "texttt" => wrap_braced(tail, consumed, "code", state),
        "cite" | "citep" | "citet" => render_cite_command(tail, consumed, state),
        "href" => render_href_command(tail, consumed, state),
        "url" => render_url_command(tail, consumed),
        "ref" | "eqref" | "autoref" => take_braced_arg(tail).map_or_else(
            || (String::new(), consumed),
            |(arg, used)| {
                (
                    format!("<code>{}</code>", escape_html(arg)),
                    consumed + used,
                )
            },
        ),
        "label" => take_braced_arg(tail).map_or_else(
            || (String::new(), consumed),
            |(_, used)| (String::new(), consumed + used),
        ),
        "caption" | "centering" | "noindent" | "footnotesize" | "small" | "large" => {
            (String::new(), consumed)
        }
        _ => take_braced_arg(tail).map_or_else(
            || (String::new(), consumed),
            |(arg, used)| (render_inline(arg, state), consumed + used),
        ),
    }
}

fn wrap_braced(
    tail: &str,
    consumed: usize,
    tag: &str,
    state: &mut CompileState<'_>,
) -> (String, usize) {
    if let Some((arg, used)) = take_braced_arg(tail) {
        let inner = if tag == "code" {
            escape_html(&arg.replace("\\_", "_"))
        } else {
            render_inline(arg, state)
        };
        (format!("<{tag}>{inner}</{tag}>"), consumed + used)
    } else {
        (String::new(), consumed)
    }
}

fn render_cite_command(
    tail: &str,
    consumed: usize,
    state: &mut CompileState<'_>,
) -> (String, usize) {
    let Some((keys_raw, used)) = take_braced_arg(tail) else {
        return (String::new(), consumed);
    };
    let mut links = Vec::new();
    for key in keys_raw.split(',').map(str::trim).filter(|k| !k.is_empty()) {
        let num = state.cite_number(key);
        links.push(format!(
            "<a class=\"cite-ref\" href=\"#ref-{num}\">[{num}]</a>"
        ));
    }
    (links.join(" "), consumed + used)
}

fn render_href_command(
    tail: &str,
    consumed: usize,
    state: &mut CompileState<'_>,
) -> (String, usize) {
    let Some((url, u1)) = take_braced_arg(tail) else {
        return (String::new(), consumed);
    };
    let Some((label, u2)) = take_braced_arg(&tail[u1..]) else {
        return (escape_html(url), consumed + u1);
    };
    let text = render_inline(label, state);
    if is_safe_href(url) {
        (
            format!(
                "<a href=\"{}\" target=\"_blank\" rel=\"noopener\">{text}</a>",
                escape_html(url)
            ),
            consumed + u1 + u2,
        )
    } else {
        (text, consumed + u1 + u2)
    }
}

fn render_url_command(tail: &str, consumed: usize) -> (String, usize) {
    let Some((url, used)) = take_braced_arg(tail) else {
        return (String::new(), consumed);
    };
    let esc = escape_html(url);
    if is_safe_href(url) {
        (
            format!("<a href=\"{esc}\" target=\"_blank\" rel=\"noopener\">{esc}</a>"),
            consumed + used,
        )
    } else {
        (format!("<code>{esc}</code>"), consumed + used)
    }
}

fn is_safe_href(url: &str) -> bool {
    let trimmed = url.trim();
    trimmed.starts_with("https://")
        || trimmed.starts_with("http://")
        || trimmed.starts_with("./")
        || trimmed.starts_with("../")
        || trimmed.starts_with('#')
}

pub(super) fn take_braced_arg(s: &str) -> Option<(&str, usize)> {
    let ws = s.len() - s.trim_start().len();
    let rest = &s[ws..];
    if !rest.starts_with('{') {
        return None;
    }
    let (inner, len) = take_balanced_until_brace(&rest[1..]);
    Some((inner, ws + 1 + len))
}

pub(super) fn take_balanced_until_brace(s: &str) -> (&str, usize) {
    let mut depth = 1usize;
    for (i, ch) in s.char_indices() {
        if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
            if depth == 0 {
                return (&s[..i], i + 1);
            }
        }
    }
    (s, s.len())
}

pub(super) fn render_references_section(state: &CompileState<'_>) -> String {
    if state.cited_keys.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "<section id=\"references\"><h2>References</h2><ol class=\"references-list\">\n",
    );
    for (idx, key) in state.cited_keys.iter().enumerate() {
        let num = idx + 1;
        let text = state
            .bib
            .get(key)
            .map(BibEntry::format_citation_text)
            .unwrap_or_else(|| key.clone());
        out.push_str(&format!(
            "  <li id=\"ref-{num}\">{}</li>\n",
            escape_html(&text)
        ));
    }
    out.push_str("</ol></section>\n");
    out
}
