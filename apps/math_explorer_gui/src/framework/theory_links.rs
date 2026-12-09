#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{InteractiveTool, SimulationFramework, ToolMetadata};
use crate::tabs::traceability::{
    embedded_traceability_report, paper_tex_url, render_paper_links, TraceabilityTab,
};
use eframe::egui;
use std::collections::BTreeSet;

#[path = "theory_links_bib.rs"]
mod bib;

pub(crate) use bib::resolve_citation_reference_links;

/// Staged academic paper Interactive HTML, PDF, and `.tex` source URLs resolved for a tool or domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedPaperLink {
    pub paper_name: String,
    pub html_url: Option<String>,
    pub pdf_url: Option<String>,
    pub tex_url: Option<String>,
}

/// External DOI, arXiv, or web reference link matched from a tool citation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExternalCitationLink {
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

fn match_tex_papers(
    paper_coverage: &std::collections::HashMap<String, Vec<String>>,
    tokens: &[String],
) -> Vec<String> {
    if tokens.is_empty() {
        return Vec::new();
    }
    let mut matched: Vec<String> = paper_coverage
        .iter()
        .filter(|(paper_name, modules)| {
            !paper_name.starts_with("spec:")
                && !paper_name.starts_with("registry:")
                && modules
                    .iter()
                    .any(|m| tokens.iter().any(|t| m.eq_ignore_ascii_case(t)))
        })
        .map(|(paper_name, _)| paper_name.clone())
        .collect();
    matched.sort();
    matched
}

/// Resolves hosted PDF and `.tex` links for `(tool_id, domain)` against `traceability_manifest.json`.
pub(crate) fn resolve_portal_paper_links(tool_id: &str, domain: &str) -> Vec<ResolvedPaperLink> {
    let Ok(report) = embedded_traceability_report() else {
        return Vec::new();
    };
    let mut primary = match_tex_papers(&report.paper_coverage, &tool_paper_tokens(tool_id));
    if primary.is_empty() {
        primary = match_tex_papers(&report.paper_coverage, &tool_module_tokens(tool_id));
    }
    let mut secondary = match_tex_papers(&report.paper_coverage, &domain_paper_tokens(domain));
    if secondary.is_empty() {
        secondary = match_tex_papers(&report.paper_coverage, &domain_module_tokens(domain));
    }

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
