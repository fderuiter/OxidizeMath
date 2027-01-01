//! Deterministic pure-Rust LaTeX-to-HTML5 + Presentation MathML compiler.
//!
//! Compiles `papers/*.tex` manuscripts with resolved `papers/references.bib` citations
//! and lazy same-origin WebAssembly simulation sandboxes into `papers/output/html/`,
//! `papers/output/pages-html/`, and `docs/papers/`. Zero external crate dependencies.

use super::bib_parser::{BibEntry, parse_bibtex};
use super::html_inline::{
    CompileState, render_inline, render_references_section, take_balanced_until_brace,
};
use super::index_html::{
    IndexTarget, encode_uri_component, escape_html, extract_latex_command,
    extract_latex_environment_raw, format_title_from_stem,
};
use super::latex_macros::{
    expand_zero_arg_macros, extract_document_body, parse_zero_arg_newcommands, strip_latex_comments,
};
use super::latex_math::render_mathml;
use super::paper_embed_js::{PAPER_CSS, PAPER_EMBED_JS};
use super::sim_embeds::{
    fallback_embed_for_stem, parse_custom_sim_macro, render_sim_sandbox_figure,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

const PAPER_HTML_CSP: &str = "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; frame-src 'self'; base-uri 'none'; form-action 'none'";
pub(super) const HOSTED_MATH_EXPLORER_URL: &str =
    "https://fderuiter.github.io/OxidizeMath/index.html";

fn init_html_output_dir(dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("Failed to create {}: {e}", dir.display()))?;
    fs::write(dir.join("paper-embed.js"), PAPER_EMBED_JS)
        .map_err(|e| format!("Failed to write {}/paper-embed.js: {e}", dir.display()))
}

fn nav_links_for_target(target: IndexTarget) -> (&'static str, &'static str) {
    match target {
        IndexTarget::GitHubPages => ("./index.html", "../index.html"),
        IndexTarget::Archive => ("../index.html", HOSTED_MATH_EXPLORER_URL),
    }
}

/// Compiles all `tex_files` to HTML5 + MathML into `output_dir/html` (archive links),
/// `output_dir/pages-html` (GitHub Pages links), and `docs_papers_dir` (GitHub Pages links).
pub(super) fn compile_all_papers_html(
    papers_dir: &Path,
    tex_files: &[PathBuf],
    output_dir: &Path,
    docs_papers_dir: Option<&Path>,
) -> Result<usize, String> {
    let bib_path = papers_dir.join("references.bib");
    let bib_raw = fs::read_to_string(&bib_path).unwrap_or_default();
    let bib = parse_bibtex(&bib_raw);

    let html_out = output_dir.join("html");
    let pages_html_out = output_dir.join("pages-html");
    init_html_output_dir(&html_out)?;
    init_html_output_dir(&pages_html_out)?;
    if let Some(docs_dir) = docs_papers_dir {
        init_html_output_dir(docs_dir)?;
    }

    for tex_path in tex_files {
        let stem = super::validate_tex_input_path(tex_path)?;
        let content = fs::read_to_string(tex_path)
            .map_err(|e| format!("Failed to read {}: {e}", tex_path.display()))?;
        let file_name = format!("{stem}.html");
        let archive_html = compile_tex_to_html(&stem, &content, &bib, IndexTarget::Archive);
        let pages_html = compile_tex_to_html(&stem, &content, &bib, IndexTarget::GitHubPages);
        fs::write(html_out.join(&file_name), &archive_html)
            .map_err(|e| format!("Failed to write {file_name}: {e}"))?;
        fs::write(pages_html_out.join(&file_name), &pages_html)
            .map_err(|e| format!("Failed to write pages-html {file_name}: {e}"))?;
        if let Some(docs_dir) = docs_papers_dir {
            fs::write(docs_dir.join(&file_name), &pages_html)
                .map_err(|e| format!("Failed to write docs {file_name}: {e}"))?;
        }
    }
    Ok(tex_files.len())
}

/// Compiles a single LaTeX manuscript string into a deterministic accessible HTML5 document.
pub(super) fn compile_tex_to_html(
    stem: &str,
    latex: &str,
    bib: &BTreeMap<String, BibEntry>,
    target: IndexTarget,
) -> String {
    let stripped = strip_latex_comments(latex);
    let title =
        extract_latex_command(&stripped, "\\title").unwrap_or_else(|| format_title_from_stem(stem));
    let author = extract_latex_command(&stripped, "\\author")
        .unwrap_or_else(|| "OxidizeMath Project".to_string());
    let date = extract_latex_command(&stripped, "\\date").unwrap_or_default();
    let preamble_macros = parse_zero_arg_newcommands(&stripped);
    let abstract_raw = extract_latex_environment_raw(&stripped, "abstract")
        .map(|raw| expand_zero_arg_macros(&raw, &preamble_macros));

    let body_src = expand_zero_arg_macros(extract_document_body(&stripped), &preamble_macros);
    let mut state = CompileState::new(bib);
    let abstract_html = abstract_raw.map(|abs| {
        format!(
            "<section class=\"abstract-box\" aria-label=\"Abstract\"><h2>Abstract</h2><p>{}</p></section>",
            render_inline(&abs, &mut state)
        )
    });
    let body_html = render_body_blocks(&body_src, &mut state, target);

    let fallback_sim_html = if state.sim_count == 0 {
        state.sim_count += 1;
        render_sim_sandbox_figure(&fallback_embed_for_stem(stem), state.sim_count, target)
    } else {
        String::new()
    };

    let refs_html = render_references_section(&state);

    assemble_html_document(
        stem,
        &title,
        &author,
        &date,
        abstract_html.as_deref().unwrap_or(""),
        &body_html,
        &fallback_sim_html,
        &refs_html,
        target,
    )
}

#[allow(clippy::too_many_arguments)]
fn assemble_html_document(
    stem: &str,
    title: &str,
    author: &str,
    date: &str,
    abstract_html: &str,
    body_html: &str,
    fallback_sim_html: &str,
    refs_html: &str,
    target: IndexTarget,
) -> String {
    let esc_title = escape_html(title);
    let esc_author = escape_html(author);
    let esc_date = escape_html(date);
    let enc_stem = escape_html(&encode_uri_component(stem));
    let (catalog_href, explorer_href) = nav_links_for_target(target);
    let date_part = if esc_date.is_empty() || esc_date.contains("\\today") {
        String::new()
    } else {
        format!(" &bull; {esc_date}")
    };

    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta http-equiv="Content-Security-Policy" content="{PAPER_HTML_CSP}">
  <title>{esc_title} — OxidizeMath</title>
  <style>{PAPER_CSS}</style>
  <script defer src="./paper-embed.js"></script>
</head>
<body>
  <a class="skip-link" href="#paper-main">Skip to manuscript content</a>
  <div id="paper-a11y-status" class="sr-only" role="status" aria-live="polite"></div>
  <div class="page">
    <nav class="top-nav" aria-label="Paper navigation">
      <a class="nav-link" href="{catalog_href}">&larr; Papers Catalog</a>
      <a class="nav-link" href="{explorer_href}">Launch Full Math Explorer</a>
      <a class="nav-link" href="../{enc_stem}.pdf" target="_blank" rel="noopener">Download PDF</a>
      <a class="nav-link" href="https://github.com/fderuiter/OxidizeMath/blob/main/papers/{enc_stem}.tex" target="_blank" rel="noopener noreferrer">View LaTeX Source</a>
      <a class="nav-link" href="https://github.com/fderuiter/OxidizeMath" target="_blank" rel="noopener noreferrer">GitHub Repository</a>
      <a class="nav-link" href="https://github.com/fderuiter/OxidizeMath#quick-start" target="_blank" rel="noopener noreferrer">Quick Start</a>
    </nav>
    <header class="paper-header">
      <h1 class="paper-title">{esc_title}</h1>
      <div class="paper-meta">By {esc_author}{date_part} &bull; <code>papers/{enc_stem}.tex</code></div>
    </header>
    <main id="paper-main">
      {abstract_html}
      <article>
{body_html}
{fallback_sim_html}
{refs_html}
      </article>
    </main>
    <footer>
      <p>Compiled deterministically from <code>papers/{enc_stem}.tex</code> by OxidizeMath (HTML5 + Presentation MathML).</p>
    </footer>
  </div>
</body>
</html>
"##
    )
}

fn render_body_blocks(body: &str, state: &mut CompileState<'_>, target: IndexTarget) -> String {
    let lines: Vec<&str> = body.lines().collect();
    let mut out = String::new();
    let mut para = Vec::<&str>::new();
    let mut idx = 0usize;

    while idx < lines.len() {
        let trimmed = lines[idx].trim();
        if trimmed.is_empty() {
            flush_paragraph(&mut para, &mut out, state);
            idx += 1;
            continue;
        }
        if is_ignored_directive(trimmed) {
            idx += 1;
            continue;
        }
        if let Some(spec) = parse_custom_sim_macro(trimmed) {
            flush_paragraph(&mut para, &mut out, state);
            state.sim_count += 1;
            out.push_str(&render_sim_sandbox_figure(&spec, state.sim_count, target));
            idx += 1;
            continue;
        }
        if let Some(heading_html) = try_render_heading(trimmed, state) {
            flush_paragraph(&mut para, &mut out, state);
            out.push_str(&heading_html);
            idx += 1;
            continue;
        }
        if let Some((env_html, next_idx)) = try_render_environment(&lines, idx, state, target) {
            flush_paragraph(&mut para, &mut out, state);
            out.push_str(&env_html);
            idx = next_idx;
            continue;
        }
        if let Some((math_html, next_idx)) = try_render_bracket_math(&lines, idx) {
            flush_paragraph(&mut para, &mut out, state);
            out.push_str(&math_html);
            idx = next_idx;
            continue;
        }
        para.push(trimmed);
        idx += 1;
    }
    flush_paragraph(&mut para, &mut out, state);
    out
}

fn is_ignored_directive(trimmed: &str) -> bool {
    trimmed == "\\maketitle"
        || trimmed == "\\tableofcontents"
        || trimmed == "\\newpage"
        || trimmed == "\\clearpage"
        || trimmed.starts_with("\\bibliographystyle{")
        || trimmed.starts_with("\\bibliography{")
        || trimmed.starts_with("\\label{")
        || trimmed.starts_with("\\vspace")
        || trimmed.starts_with("\\hspace")
}

fn flush_paragraph(para: &mut Vec<&str>, out: &mut String, state: &mut CompileState<'_>) {
    if para.is_empty() {
        return;
    }
    let joined = para.join(" ");
    para.clear();
    let rendered = render_inline(&joined, state);
    if !rendered.trim().is_empty() {
        out.push_str("<p>");
        out.push_str(rendered.trim());
        out.push_str("</p>\n");
    }
}

fn try_render_heading(trimmed: &str, state: &mut CompileState<'_>) -> Option<String> {
    let prefixes = [
        ("\\subsubsection*{", "h4"),
        ("\\subsubsection{", "h4"),
        ("\\subsection*{", "h3"),
        ("\\subsection{", "h3"),
        ("\\section*{", "h2"),
        ("\\section{", "h2"),
    ];
    for (prefix, tag) in prefixes {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            let (title, _) = take_balanced_until_brace(rest);
            let rendered = render_inline(title, state);
            return Some(format!("<{tag}>{rendered}</{tag}>\n"));
        }
    }
    None
}

fn try_render_environment(
    lines: &[&str],
    start_idx: usize,
    state: &mut CompileState<'_>,
    target: IndexTarget,
) -> Option<(String, usize)> {
    let trimmed = lines[start_idx].trim();
    let rest = trimmed.strip_prefix("\\begin{")?;
    let end_brace = rest.find('}')?;
    let env = &rest[..end_brace];
    let end_marker = format!("\\end{{{env}}}");

    let mut collected = Vec::new();
    let first_after = rest[end_brace + 1..].trim();
    if let Some(pos) = first_after.find(&end_marker) {
        collected.push(first_after[..pos].trim());
        let html = render_env_content(env, &collected.join("\n"), state, target);
        return Some((html, start_idx + 1));
    }
    if !first_after.is_empty() {
        collected.push(first_after);
    }

    let mut idx = start_idx + 1;
    while idx < lines.len() {
        if let Some(pos) = lines[idx].find(&end_marker) {
            let before = lines[idx][..pos].trim();
            if !before.is_empty() {
                collected.push(before);
            }
            let html = render_env_content(env, &collected.join("\n"), state, target);
            return Some((html, idx + 1));
        }
        collected.push(lines[idx]);
        idx += 1;
    }
    None
}

fn render_env_content(
    env: &str,
    content: &str,
    state: &mut CompileState<'_>,
    target: IndexTarget,
) -> String {
    match env {
        "abstract" | "figure" | "figure*" => String::new(),
        "equation" | "equation*" | "align" | "align*" | "gather" | "gather*" | "multline"
        | "multline*" => format!(
            "<div class=\"math-display\">{}</div>\n",
            render_mathml(content, true)
        ),
        "itemize" => render_list(content, "ul", state),
        "enumerate" => render_list(content, "ol", state),
        "verbatim" | "lstlisting" | "minted" => {
            format!("<pre><code>{}</code></pre>\n", escape_html(content))
        }
        "tabular" => render_tabular(content, state),
        "table" | "table*" => render_body_blocks(content, state, target),
        "theorem" | "lemma" | "proposition" | "corollary" | "definition" | "remark" | "example"
        | "proof" | "algorithm" => {
            let label = capitalize_first(env);
            let inner = render_body_blocks(content, state, target);
            format!(
                "<section class=\"env-box\"><span class=\"env-label\">{label}</span>{inner}</section>\n"
            )
        }
        _ => render_body_blocks(content, state, target),
    }
}

fn render_list(content: &str, tag: &str, state: &mut CompileState<'_>) -> String {
    let mut out = format!("<{tag}>\n");
    for part in content.split("\\item").skip(1) {
        let item = part.trim();
        let item = item
            .strip_prefix('[')
            .and_then(|r| r.split_once(']').map(|(_, rest)| rest.trim()))
            .unwrap_or(item);
        if !item.is_empty() {
            out.push_str("  <li>");
            out.push_str(render_inline(item, state).trim());
            out.push_str("</li>\n");
        }
    }
    out.push_str(&format!("</{tag}>\n"));
    out
}

fn render_tabular(content: &str, state: &mut CompileState<'_>) -> String {
    let mut out = String::from("<div class=\"paper-table-wrap\"><table class=\"paper-table\">\n");
    let mut first_row = true;
    for raw_row in content.split("\\\\") {
        let cleaned = raw_row
            .replace("\\hline", "")
            .replace("\\toprule", "")
            .replace("\\midrule", "")
            .replace("\\bottomrule", "");
        let row = cleaned.trim();
        if row.is_empty() || row.starts_with('{') {
            continue;
        }
        let cell_tag = if first_row { "th" } else { "td" };
        first_row = false;
        out.push_str("  <tr>");
        for cell in row.split('&') {
            out.push_str(&format!(
                "<{cell_tag}>{}</{cell_tag}>",
                render_inline(cell.trim(), state)
            ));
        }
        out.push_str("</tr>\n");
    }
    out.push_str("</table></div>\n");
    out
}

fn try_render_bracket_math(lines: &[&str], start_idx: usize) -> Option<(String, usize)> {
    let trimmed = lines[start_idx].trim();
    let (open, close) = if trimmed.starts_with("\\[") {
        ("\\[", "\\]")
    } else if trimmed.starts_with("$$") {
        ("$$", "$$")
    } else {
        return None;
    };
    let after = &trimmed[open.len()..];
    if let Some(pos) = after.find(close) {
        let html = format!(
            "<div class=\"math-display\">{}</div>\n",
            render_mathml(&after[..pos], true)
        );
        return Some((html, start_idx + 1));
    }
    let mut buf = String::from(after);
    let mut idx = start_idx + 1;
    while idx < lines.len() {
        if let Some(pos) = lines[idx].find(close) {
            buf.push('\n');
            buf.push_str(&lines[idx][..pos]);
            let html = format!(
                "<div class=\"math-display\">{}</div>\n",
                render_mathml(&buf, true)
            );
            return Some((html, idx + 1));
        }
        buf.push('\n');
        buf.push_str(lines[idx]);
        idx += 1;
    }
    None
}

fn capitalize_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
    }
}
