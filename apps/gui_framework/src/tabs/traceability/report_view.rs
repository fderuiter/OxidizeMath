//! Scrollable maturity, diagnostics, and paper-matrix rendering helpers for [`super::TraceabilityTab`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::proof_panel::render_paper_links;
use super::web_snapshot::{paper_tex_url, PaperStatus, ReadyReportData};
use eframe::egui;
use oxidizemath::scientific_metadata::theory::MaturityTier;
use std::collections::{BTreeMap, HashMap};

fn count_tiers(tiers: &BTreeMap<String, MaturityTier>) -> (usize, usize, usize) {
    let mut cert = 0;
    let mut val = 0;
    let mut exp = 0;
    for tier in tiers.values() {
        match tier {
            MaturityTier::Certified => cert += 1,
            MaturityTier::Validated => val += 1,
            MaturityTier::Experimental => exp += 1,
        }
    }
    (cert, val, exp)
}

pub(super) fn render_maturity_summary(ui: &mut egui::Ui, data: &ReadyReportData<'_>) {
    use crate::framework::maturity_badge::render_maturity_badge;

    if data.crate_maturity_tiers.is_empty() && data.module_maturity_tiers.is_empty() {
        return;
    }
    ui.separator();
    ui.strong("Maturity Qualification Tiers");
    if !data.crate_maturity_tiers.is_empty() {
        let (c_cert, c_val, c_exp) = count_tiers(data.crate_maturity_tiers);
        ui.horizontal_wrapped(|ui| {
            ui.label("Crates:");
            render_maturity_badge(ui, MaturityTier::Certified, true, "Certified crates");
            ui.label(format!("{c_cert}"));
            render_maturity_badge(ui, MaturityTier::Validated, true, "Validated crates");
            ui.label(format!("{c_val}"));
            render_maturity_badge(ui, MaturityTier::Experimental, true, "Experimental crates");
            ui.label(format!("{c_exp}"));
        });
    }
    if !data.module_maturity_tiers.is_empty() {
        let (m_cert, m_val, m_exp) = count_tiers(data.module_maturity_tiers);
        ui.horizontal_wrapped(|ui| {
            ui.label("Modules:");
            render_maturity_badge(ui, MaturityTier::Certified, true, "Certified modules");
            ui.label(format!("{m_cert}"));
            render_maturity_badge(ui, MaturityTier::Validated, true, "Validated modules");
            ui.label(format!("{m_val}"));
            render_maturity_badge(ui, MaturityTier::Experimental, true, "Experimental modules");
            ui.label(format!("{m_exp}"));
        });
    }
}

pub(super) fn render_crate_maturity_section(
    ui: &mut egui::Ui,
    crate_tiers: &BTreeMap<String, MaturityTier>,
) {
    if crate_tiers.is_empty() {
        return;
    }
    ui.add_space(6.0);
    egui::CollapsingHeader::new("Crate Maturity Registry")
        .default_open(false)
        .show(ui, |ui| {
            for (crate_name, &tier) in crate_tiers {
                ui.horizontal(|ui| {
                    crate::framework::maturity_badge::render_maturity_badge(
                        ui, tier, true, crate_name,
                    );
                    ui.monospace(crate_name);
                });
            }
        });
}

pub(super) fn render_diagnostics(
    ui: &mut egui::Ui,
    orphaned_papers: &[String],
    unlinked_code: &[String],
    invalid_links: &[(String, String)],
    palette: &crate::app::SemanticPalette,
    paper_pdf_fn: fn(&str) -> Option<String>,
) {
    if !orphaned_papers.is_empty() {
        ui.add_space(10.0);
        ui.heading(egui::RichText::new("Orphaned Papers (No Code)").color(palette.error));
        for p in orphaned_papers {
            ui.horizontal(|ui| {
                ui.label(p);
                let html = super::TraceabilityTab::paper_html_url(p);
                let pdf = paper_pdf_fn(p);
                let tex = paper_tex_url(p);
                render_paper_links(
                    ui,
                    html.as_deref(),
                    pdf.as_deref(),
                    tex.as_deref(),
                    "📄 View PDF",
                );
            });
        }
    }
    if !unlinked_code.is_empty() {
        ui.add_space(10.0);
        ui.heading(egui::RichText::new("Unlinked Code Modules (No Paper)").color(palette.error));
        for c in unlinked_code {
            ui.label(c);
        }
    }
    if !invalid_links.is_empty() {
        ui.add_space(10.0);
        ui.heading(egui::RichText::new("Naming Mismatches / Invalid Cites").color(palette.error));
        for (c, p) in invalid_links {
            ui.label(format!("{c} cites invalid paper: {p}"));
        }
    }
}

pub(super) fn render_matrix_section(
    ui: &mut egui::Ui,
    papers_map: &HashMap<String, PaperStatus>,
    module_tiers: &BTreeMap<String, MaturityTier>,
    palette: &crate::app::SemanticPalette,
    paper_pdf_fn: fn(&str) -> Option<String>,
) {
    ui.add_space(10.0);
    ui.heading("Traceability Matrix");

    let mut papers: Vec<_> = papers_map.values().collect();
    papers.sort_by(|a, b| a.name.cmp(&b.name));

    for p in papers {
        let paper_tier = p
            .linked_code
            .iter()
            .filter_map(|code| module_tiers.get(code).copied())
            .min();
        ui.horizontal(|ui| {
            if let Some(tier) = paper_tier {
                crate::framework::maturity_badge::render_maturity_badge(ui, tier, true, &p.name);
            }
            ui.collapsing(&p.name, |ui| {
                let html = super::TraceabilityTab::paper_html_url(&p.name);
                let pdf = paper_pdf_fn(&p.name);
                let tex = paper_tex_url(&p.name);
                render_paper_links(
                    ui,
                    html.as_deref(),
                    pdf.as_deref(),
                    tex.as_deref(),
                    "📄 View PDF Online",
                );
                if p.linked_code.is_empty() {
                    ui.label(egui::RichText::new("No implementation found").color(palette.error));
                } else {
                    for code in &p.linked_code {
                        let tier = module_tiers
                            .get(code)
                            .copied()
                            .unwrap_or(MaturityTier::Experimental);
                        ui.horizontal(|ui| {
                            crate::framework::maturity_badge::render_maturity_badge(
                                ui, tier, true, code,
                            );
                            ui.label(code);
                        });
                    }
                }
            });
        });
    }
}
