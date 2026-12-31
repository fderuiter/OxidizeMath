use super::bib_parser::parse_bibtex;
use super::collect_tex_inputs;
use super::html_compiler::{compile_all_papers_html, compile_tex_to_html};
use super::index_html::IndexTarget;
use super::latex_math::render_mathml;
use super::paper_embed_js::PAPER_EMBED_JS;
use std::fs;
use std::path::Path;

#[test]
fn test_mathml_compiler_handles_fractions_scripts_and_symbols() {
    let mml = render_mathml(r"\frac{\alpha^2 + \beta_i}{\sqrt{x}} \le \infty", true);
    assert!(
        mml.starts_with("<math xmlns=\"http://www.w3.org/1998/Math/MathML\" display=\"block\">")
    );
    assert!(mml.contains("<mfrac>"));
    assert!(mml.contains("<msqrt>"));
    assert!(mml.contains("<msup>"));
    assert!(mml.contains("<msub>"));
    assert!(mml.contains("&#x3B1;"));
    assert!(mml.contains("&#x2264;"));
    assert!(mml.contains("&#x221E;"));
}

#[test]
fn test_mathml_compiler_supports_unified_commands_without_mtext_leaks() {
    let samples = [
        r"a \equiv b \pmod{p}",
        r"\{ x \mid x \in \mathbb{R} \}",
        r"\bigl( \lfloor x \rfloor + \lceil y \rceil \bigr)",
        r"A \odot B + \iint_D f \, dA + \widehat{W} + M^\top + \ddots",
        r"\sinh(x) + \cosh(x) + \arcsin(x) + \arccos(x) + \arctan(x)",
        r"a \not\equiv b + 90\deg + \sqrt[3]{x}",
        r"\begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}",
    ];
    for sample in samples {
        let mml = render_mathml(sample, true);
        assert!(
            !mml.contains("<mtext>\\"),
            "Leaked raw LaTeX command in MathML for {sample:?}: {mml}"
        );
    }
    assert!(render_mathml(r"\sqrt[3]{x}", false).contains("<mroot>"));
    assert!(render_mathml(r"\begin{bmatrix} 1 & 2 \end{bmatrix}", true).contains("<mtable>"));
}

#[test]
fn test_bibtex_parser_and_custom_and_fallback_embeds() {
    let bib = parse_bibtex(
        r#"
@article{einstein1905,
  author = {Albert Einstein},
  title = {{On the Electrodynamics of Moving Bodies}},
  journal = {Annalen der Physik},
  year = {1905},
}
"#,
    );
    assert!(bib.contains_key("einstein1905"));

    let custom_tex = r#"
\documentclass{article}
\title{Custom Paper}
\author{Alice}
\begin{document}
\begin{abstract}Testing $E = mc^2$ and \cite{einstein1905}.\end{abstract}
\section{Introduction}
See \cite{einstein1905}.
\oxidizesim{quantum}{WavePacketTool}{tunneling}{k0=5.0}
\end{document}
"#;
    let html_custom = compile_tex_to_html(
        "quantum_mechanics",
        custom_tex,
        &bib,
        IndexTarget::GitHubPages,
    );
    assert!(html_custom.contains("<math "));
    assert!(html_custom.contains("href=\"#ref-1\""));
    assert!(html_custom.contains("Albert Einstein"));
    assert!(html_custom.contains("data-tab=\"quantum\""));
    assert!(html_custom.contains("data-tool=\"WavePacketTool\""));
    assert!(html_custom.contains("data-state=\"k0=5.0\""));
    assert!(html_custom.contains("<script defer src=\"./paper-embed.js\"></script>"));
    assert!(!html_custom.contains("<script>"));

    let fallback_tex = r#"
\documentclass{article}
\title{Fallback Paper}
\begin{document}
\section{Overview}
Body text with \[ \int_0^1 x^2 \, dx = \frac{1}{3} \].
\end{document}
"#;
    let html_fallback =
        compile_tex_to_html("chaos_theory", fallback_tex, &bib, IndexTarget::GitHubPages);
    assert!(html_fallback.contains("data-tab=\"chaos\""));
    assert!(html_fallback.contains("data-tool=\"AttractorPlotter\""));
    assert!(html_fallback.contains("<mfrac>"));
}

#[test]
fn test_target_aware_navigation_links_for_archive_and_github_pages() {
    let bib = parse_bibtex("");
    let tex = r#"
\documentclass{article}
\title{Target Links}
\begin{document}
\section{Intro}
Hello.
\end{document}
"#;
    let pages = compile_tex_to_html("target_links", tex, &bib, IndexTarget::GitHubPages);
    assert!(pages.contains(r#"<a class="nav-link" href="./index.html">&larr; Papers Catalog</a>"#));
    assert!(
        pages.contains(r#"<a class="nav-link" href="../index.html">Launch Full Math Explorer</a>"#)
    );
    assert!(pages.contains(r#"<a class="nav-link" href="../target_links.pdf""#));

    let archive = compile_tex_to_html("target_links", tex, &bib, IndexTarget::Archive);
    assert!(
        archive.contains(r#"<a class="nav-link" href="../index.html">&larr; Papers Catalog</a>"#)
    );
    assert!(archive.contains(
        r#"<a class="nav-link" href="https://fderuiter.github.io/OxidizeMath/index.html">Launch Full Math Explorer</a>"#
    ));
    assert!(archive.contains(r#"<a class="nav-link" href="../target_links.pdf""#));
}

#[test]
fn test_abstract_citations_number_first_and_include_abstract_only_references() {
    let bib = parse_bibtex(
        r#"
@article{abs_only,
  author = {Ada Lovelace},
  title = {{Abstract-Only Study}},
  journal = {Analytical Notes},
  year = {1843},
}
@article{shared_key,
  author = {Christian Komusiewicz},
  title = {{Data-Driven Graph Parameters}},
  journal = {Algorithmica},
  year = {2020},
}
@article{body_key,
  author = {Marek Cygan},
  title = {{Parameterized Algorithms}},
  journal = {Springer},
  year = {2015},
}
"#,
    );
    let tex = r#"
\documentclass{article}
\title{Citation Ordering}
\begin{document}
\begin{abstract}
Inspired by \cite{abs_only} and \cite{shared_key}.
\end{abstract}
\section{Introduction}
Foundation \cite{body_key} and follow-up \cite{shared_key}.
\end{document}
"#;
    let html = compile_tex_to_html("citation_order", tex, &bib, IndexTarget::GitHubPages);
    assert!(
        html.contains(
            r##"Inspired by <a class="cite-ref" href="#ref-1">[1]</a> and <a class="cite-ref" href="#ref-2">[2]</a>."##
        ),
        "Abstract citations must be numbered [1] and [2] in reading order:\n{html}"
    );
    assert!(
        html.contains(
            r##"Foundation <a class="cite-ref" href="#ref-3">[3]</a> and follow-up <a class="cite-ref" href="#ref-2">[2]</a>."##
        ),
        "Body citations must follow abstract numbering:\n{html}"
    );
    assert!(
        html.contains(r#"<li id="ref-1">"#) && html.contains("Ada Lovelace"),
        "Abstract-only citation must appear in References as #ref-1"
    );
    assert!(
        html.contains(r#"<li id="ref-2">"#) && html.contains("Christian Komusiewicz"),
        "Shared abstract+body citation must appear in References as #ref-2"
    );
    assert!(
        html.contains(r#"<li id="ref-3">"#) && html.contains("Marek Cygan"),
        "Body-only citation must appear in References as #ref-3"
    );
}

fn assert_compiled_paper_outputs(out1: &Path, out2: &Path, docs_out: &Path, stem: &str) {
    let h1 = fs::read_to_string(out1.join(format!("html/{stem}.html"))).unwrap();
    let h2 = fs::read_to_string(out2.join(format!("html/{stem}.html"))).unwrap();
    let hp1 = fs::read_to_string(out1.join(format!("pages-html/{stem}.html"))).unwrap();
    let hp2 = fs::read_to_string(out2.join(format!("pages-html/{stem}.html"))).unwrap();
    let hd = fs::read_to_string(docs_out.join(format!("{stem}.html"))).unwrap();
    assert_eq!(
        h1, h2,
        "Archive HTML output must be deterministic for {stem}"
    );
    assert_eq!(
        hp1, hp2,
        "GitHub Pages HTML output must be deterministic for {stem}"
    );
    assert_eq!(
        hp1, hd,
        "docs/papers HTML must match output/pages-html for {stem}"
    );
    assert!(
        h1.contains(r#"href="../index.html">&larr; Papers Catalog</a>"#),
        "archive HTML missing ../index.html catalog link in {stem}"
    );
    assert!(
        hp1.contains(r#"href="./index.html">&larr; Papers Catalog</a>"#),
        "pages HTML missing ./index.html catalog link in {stem}"
    );
    assert!(
        h1.contains("class=\"sim-sandbox\""),
        "missing sandbox in {stem}"
    );
    assert!(
        h1.contains("paper-embed.js"),
        "missing paper-embed.js in {stem}"
    );
    assert!(
        !h1.contains("<mtext>\\"),
        "raw LaTeX command leaked into <mtext> in compiled paper {stem}"
    );
    assert!(
        h1.contains(r#"href="https://github.com/fderuiter/OxidizeMath" target="_blank" rel="noopener noreferrer">GitHub Repository</a>"#),
        "missing GitHub Repository .top-nav link in {stem}"
    );
    assert!(
        h1.contains(r#"href="https://github.com/fderuiter/OxidizeMath#quick-start" target="_blank" rel="noopener noreferrer">Quick Start</a>"#),
        "missing Quick Start .top-nav link in {stem}"
    );
}

#[test]
fn test_compile_all_repo_papers_html_is_deterministic_and_complete() {
    let repo_papers = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../papers");
    let tex_files = collect_tex_inputs(&repo_papers).expect("repo papers must collect");
    assert!(tex_files.len() >= 29);

    let tmp = std::env::temp_dir().join(format!("oxidize_html_papers_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let out1 = tmp.join("run1");
    let out2 = tmp.join("run2");
    let docs_out = tmp.join("docs_papers");

    let n1 = compile_all_papers_html(&repo_papers, &tex_files, &out1, Some(&docs_out))
        .expect("first HTML compilation must succeed");
    let n2 = compile_all_papers_html(&repo_papers, &tex_files, &out2, None)
        .expect("second HTML compilation must succeed");
    assert_eq!(n1, tex_files.len());
    assert_eq!(n2, tex_files.len());

    assert_eq!(
        fs::read_to_string(out1.join("html/paper-embed.js")).unwrap(),
        PAPER_EMBED_JS
    );
    assert_eq!(
        fs::read_to_string(out1.join("pages-html/paper-embed.js")).unwrap(),
        PAPER_EMBED_JS
    );
    assert_eq!(
        fs::read_to_string(docs_out.join("paper-embed.js")).unwrap(),
        PAPER_EMBED_JS
    );

    for tex in &tex_files {
        let stem = tex.file_stem().unwrap().to_string_lossy();
        assert_compiled_paper_outputs(&out1, &out2, &docs_out, &stem);
    }

    let quasiperfect = fs::read_to_string(out1.join("html/quasiperfect_alcf.html")).unwrap();
    assert!(
        quasiperfect.contains("<msup><mn>10</mn><mn>50</mn></msup>"),
        "quasiperfect_alcf abstract must preserve braces in 10^{{50}}"
    );
    assert!(
        !quasiperfect.contains("\\mathcalO") && !quasiperfect.contains("\\mathcalP"),
        "quasiperfect_alcf abstract must not strip braces from \\mathcal{{O}} / \\mathcal{{P}}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_paper_embed_js_sandbox_focus_escape_and_docs_sync() {
    assert!(
        PAPER_EMBED_JS.contains("allow-scripts allow-same-origin allow-downloads"),
        "paper-embed.js must include allow-downloads in iframe sandbox"
    );
    assert!(
        PAPER_EMBED_JS.contains("referrerpolicy', 'no-referrer'"),
        "paper-embed.js must preserve no-referrer guard"
    );
    assert!(
        PAPER_EMBED_JS.contains("launchBtn.focus()"),
        "paper-embed.js closeFigure must restore keyboard focus to .sim-launch-btn"
    );
    assert!(
        PAPER_EMBED_JS.contains("event.key === 'Escape'"),
        "paper-embed.js wireFigures must bind an Escape key handler"
    );

    let repo_docs_js =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/papers/paper-embed.js");
    let committed_js =
        fs::read_to_string(&repo_docs_js).expect("docs/papers/paper-embed.js must exist");
    assert_eq!(
        committed_js, PAPER_EMBED_JS,
        "docs/papers/paper-embed.js must stay in sync with PAPER_EMBED_JS"
    );
}

const PAPER_EMBED_URL_HARNESS: &str = r#"
const assert = require('node:assert/strict');
const vm = require('node:vm');
const scriptCode = process.env.PAPER_EMBED_JS;

function runLaunch(attrs, pageHref = 'https://fderuiter.github.io/OxidizeMath/papers/quantum_mechanics.html') {
  const pageUrl = new URL(pageHref);
  let clickHandler = null;
  let appendedIframe = null;
  const viewport = {
    innerHTML: '',
    querySelector: () => appendedIframe,
    appendChild(node) { appendedIframe = node; return node; },
  };
  const launchBtn = {
    disabled: false,
    textContent: '',
    setAttribute() {},
    addEventListener(ev, fn) { if (ev === 'click') clickHandler = fn; },
    focus() {},
  };
  const closeBtn = { hidden: true, addEventListener() {} };
  const figure = {
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; },
    setAttribute() {},
    removeAttribute() {},
    querySelector(sel) {
      if (sel === '[data-sim-viewport]') return viewport;
      if (sel === '.sim-launch-btn') return launchBtn;
      if (sel === '.sim-close-btn') return closeBtn;
      if (sel === '.sim-title') return { textContent: 'Wave Simulator' };
      return null;
    },
  };
  const sandbox = {
    URL,
    Error,
    encodeURIComponent,
    window: { location: { href: pageUrl.href, origin: pageUrl.origin } },
    document: {
      readyState: 'complete',
      getElementById: () => null,
      querySelectorAll: () => [figure],
      addEventListener() {},
      createElement: () => ({ setAttribute() {}, remove() {} }),
    },
  };
  vm.runInNewContext(scriptCode, sandbox);
  clickHandler();
  return appendedIframe.src;
}

const okDefault = runLaunch({ 'data-app-base': '..', 'data-tab': 'quantum', 'data-tool': 'WavePacketTool', 'data-state': 'k0=5.0' });
assert.equal(okDefault, 'https://fderuiter.github.io/OxidizeMath/index.html#tab=quantum&tool=WavePacketTool&state=k0%3D5.0');

const okTrailingSlash = runLaunch({ 'data-app-base': '../', 'data-tab': 'chaos', 'data-tool': 'AttractorPlotter' });
assert.equal(okTrailingSlash, 'https://fderuiter.github.io/OxidizeMath/index.html#tab=chaos&tool=AttractorPlotter');

for (const badBase of [
  'javascript:alert(1)',
  'data:text/html,<script>alert(1)</script>',
  'https://evil.example',
  '//evil.example',
  '/absolute/path',
  '..\\evil',
  '  ',
]) {
  assert.throws(() => runLaunch({ 'data-app-base': badBase, 'data-tab': 'quantum' }), /Refusing/, `expected rejection for ${badBase}`);
}
assert.throws(
  () => runLaunch({ 'data-app-base': '..', 'data-tab': 'quantum' }, 'file:///tmp/papers/quantum.html'),
  /Refusing cross-origin or non-HTTP\(S\)/,
);
"#;

#[test]
fn test_paper_embed_js_build_same_origin_embed_url_validation() {
    let output = std::process::Command::new("node")
        .arg("-e")
        .arg(PAPER_EMBED_URL_HARNESS)
        .env("PAPER_EMBED_JS", PAPER_EMBED_JS)
        .output()
        .expect("node must be available to verify PAPER_EMBED_JS");
    assert!(
        output.status.success(),
        "paper-embed.js URL validation harness failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
