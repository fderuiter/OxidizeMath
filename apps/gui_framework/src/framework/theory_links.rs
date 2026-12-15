#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{InteractiveTool, SimulationFramework, ToolMetadata};
use crate::tabs::traceability::{paper_tex_url, render_paper_links, TraceabilityTab};
use eframe::egui;
use std::collections::BTreeSet;
use std::sync::OnceLock;

/// Static paper-coverage lookup table registered by the leaf application crate via [`inventory`].
#[doc(hidden)]
pub struct PaperCoverageProvider {
    /// Sorted `(paper_name, linked_modules)` entries used by [`resolve_portal_paper_links`].
    pub entries: &'static [(&'static str, &'static [&'static str])],
}

inventory::collect!(PaperCoverageProvider);

static REGISTERED_PAPER_COVERAGE: OnceLock<&'static [(&'static str, &'static [&'static str])]> =
    OnceLock::new();

/// Registers the precomputed compact paper-coverage table at application startup.
pub fn register_paper_coverage_table(entries: &'static [(&'static str, &'static [&'static str])]) {
    let _ = REGISTERED_PAPER_COVERAGE.set(entries);
}

fn resolve_paper_coverage_entries() -> Option<&'static [(&'static str, &'static [&'static str])]> {
    if let Some(&entries) = REGISTERED_PAPER_COVERAGE.get() {
        return Some(entries);
    }
    inventory::iter::<PaperCoverageProvider>
        .into_iter()
        .next()
        .map(|provider| provider.entries)
}

fn fallback_paper_coverage() -> &'static [(String, Vec<String>)] {
    static FALLBACK: OnceLock<Vec<(String, Vec<String>)>> = OnceLock::new();
    FALLBACK.get_or_init(|| {
        #[cfg(not(target_arch = "wasm32"))]
        let reg = {
            let ws_root = crate::tabs::traceability::scanner::canonical_workspace_root();
            oxidize_traceability::traceability::MaturityRegistry::load_or_embedded(
                ws_root.as_deref(),
            )
        };
        #[cfg(target_arch = "wasm32")]
        let reg = oxidize_traceability::traceability::MaturityRegistry::embedded();
        let mut map: std::collections::BTreeMap<String, Vec<String>> =
            std::collections::BTreeMap::new();
        for (module, target) in reg.links {
            if !target.starts_with("spec:") && !target.starts_with("registry:") {
                map.entry(target).or_default().push(module);
            }
        }
        for modules in map.values_mut() {
            modules.sort();
            modules.dedup();
        }
        map.into_iter().collect()
    })
}

#[path = "theory_links_bib.rs"]
mod bib;

#[doc(hidden)]
pub use bib::resolve_citation_reference_links;

/// Staged academic paper Interactive HTML, PDF, and `.tex` source URLs resolved for a tool or domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedPaperLink {
    pub paper_name: String,
    pub html_url: Option<String>,
    pub pdf_url: Option<String>,
    pub tex_url: Option<String>,
}

/// External DOI, arXiv, or web reference link matched from a tool citation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalCitationLink {
    pub label: String,
    pub url: String,
}

fn camel_or_space_to_snake(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 4);
    let mut prev_lower_or_digit = false;
    for ch in input.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            if ch.is_ascii_uppercase() && prev_lower_or_digit && !out.ends_with('_') {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
            prev_lower_or_digit = ch.is_ascii_lowercase() || ch.is_ascii_digit();
        } else if !out.is_empty() && !out.ends_with('_') {
            out.push('_');
            prev_lower_or_digit = false;
        }
    }
    out.trim_matches('_').to_string()
}

pub(crate) fn tool_module_tokens(tool_id: &str) -> Vec<String> {
    let snake = camel_or_space_to_snake(tool_id);
    let mut tokens = vec![tool_id.trim().to_ascii_lowercase(), snake.clone()];
    for suffix in ["_tool", "_widget", "_viewer", "_plotter", "_simulator"] {
        if let Some(stem) = snake.strip_suffix(suffix) {
            if !stem.is_empty() {
                tokens.push(stem.to_string());
            }
        }
    }
    if let Some(meta) = crate::tab_metadata::tool_descriptor_by_id(tool_id) {
        tokens.extend(meta.module_tokens.iter().map(|s| (*s).to_string()));
    }
    tokens
}

pub(crate) fn domain_module_tokens(domain: &str) -> Vec<String> {
    let canonical = crate::tab_metadata::resolve_canonical_slug(domain);
    let clean = canonical.trim().to_ascii_lowercase();
    let mut tokens = Vec::new();
    if !clean.is_empty() {
        tokens.push(clean);
    }
    tokens.extend(
        crate::tab_metadata::tab_module_tokens(domain)
            .iter()
            .map(|s| (*s).to_string()),
    );
    tokens
}

pub(crate) fn tool_paper_tokens(tool_id: &str) -> Vec<String> {
    crate::tab_metadata::tool_descriptor_by_id(tool_id).map_or_else(Vec::new, |meta| {
        meta.paper_tokens.iter().map(|s| (*s).to_string()).collect()
    })
}

pub(crate) fn domain_paper_tokens(domain: &str) -> Vec<String> {
    crate::tab_metadata::tab_paper_tokens(domain)
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

fn match_tex_papers<P, M, S>(paper_coverage: &[(P, S)], tokens: &[String]) -> Vec<String>
where
    P: AsRef<str>,
    M: AsRef<str>,
    S: AsRef<[M]>,
{
    if tokens.is_empty() {
        return Vec::new();
    }
    let mut matched: Vec<String> = paper_coverage
        .iter()
        .filter(|(paper_name, modules)| {
            let name = paper_name.as_ref();
            !name.starts_with("spec:")
                && !name.starts_with("registry:")
                && modules
                    .as_ref()
                    .iter()
                    .any(|m| tokens.iter().any(|t| m.as_ref().eq_ignore_ascii_case(t)))
        })
        .map(|(paper_name, _)| paper_name.as_ref().to_string())
        .collect();
    matched.sort();
    matched
}

fn resolve_matched_papers<P, M, S>(
    paper_coverage: &[(P, S)],
    tool_id: &str,
    domain: &str,
) -> (Vec<String>, Vec<String>)
where
    P: AsRef<str>,
    M: AsRef<str>,
    S: AsRef<[M]>,
{
    let mut primary = match_tex_papers(paper_coverage, &tool_paper_tokens(tool_id));
    if primary.is_empty() {
        primary = match_tex_papers(paper_coverage, &tool_module_tokens(tool_id));
    }
    let mut secondary = match_tex_papers(paper_coverage, &domain_paper_tokens(domain));
    if secondary.is_empty() {
        secondary = match_tex_papers(paper_coverage, &domain_module_tokens(domain));
    }
    (primary, secondary)
}

/// Resolves hosted PDF and `.tex` links for `(tool_id, domain)` against the static paper coverage table.
pub fn resolve_portal_paper_links(tool_id: &str, domain: &str) -> Vec<ResolvedPaperLink> {
    let (primary, secondary) = if let Some(table) = resolve_paper_coverage_entries() {
        resolve_matched_papers(table, tool_id, domain)
    } else {
        resolve_matched_papers(fallback_paper_coverage(), tool_id, domain)
    };

    let mut seen = BTreeSet::new();
    primary
        .into_iter()
        .chain(secondary)
        .filter(|name| seen.insert(name.clone()))
        .filter_map(|paper_name| {
            let html_url = TraceabilityTab::paper_html_url(&paper_name);
            let pdf_url = TraceabilityTab::paper_url(&paper_name);
            let tex_url = paper_tex_url(&paper_name);
            (html_url.is_some() || pdf_url.is_some() || tex_url.is_some()).then_some(
                ResolvedPaperLink {
                    paper_name,
                    html_url,
                    pdf_url,
                    tex_url,
                },
            )
        })
        .collect()
}

/// Renders hosted paper PDF, `.tex` source, and external DOI/arXiv citation links in the Theory Context Portal.
pub(crate) fn render_portal_links_for_framework(
    framework: &SimulationFramework,
    ui: &mut egui::Ui,
    tool: &dyn InteractiveTool,
    citation: &str,
) {
    let active_meta: Option<&ToolMetadata> = framework
        .session
        .selected_tool_index
        .and_then(|idx| framework.available_tools.get(idx).copied());
    let tool_id = active_meta.map_or_else(|| tool.name(), |m| m.id);
    let fallback_domain = if framework.domain.is_empty() {
        tool.domain()
    } else {
        framework.domain.as_str()
    };
    let domain = active_meta.map_or(fallback_domain, |m| m.domain);

    let paper_links = resolve_portal_paper_links(tool_id, domain);
    let ext_links = resolve_citation_reference_links(citation);
    if paper_links.is_empty() && ext_links.is_empty() {
        return;
    }

    ui.add_space(4.0);
    for paper in &paper_links {
        let stem = paper.paper_name.trim_end_matches(".tex");
        let pdf_label = format!("📄 View PDF ({stem}.pdf)");
        render_paper_links(
            ui,
            paper.html_url.as_deref(),
            paper.pdf_url.as_deref(),
            paper.tex_url.as_deref(),
            &pdf_label,
        );
    }
    if !ext_links.is_empty() {
        ui.horizontal_wrapped(|ui| {
            for ext in &ext_links {
                ui.hyperlink_to(format!("🔗 {}", ext.label), &ext.url);
            }
        });
    }
}
