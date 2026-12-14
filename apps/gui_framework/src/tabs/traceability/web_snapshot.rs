#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use eframe::egui;
pub use oxidize_traceability::traceability::{
    TraceabilityManifestPayload, TraceabilityReport, VerificationCertificate,
};
use std::collections::HashMap;
use std::sync::OnceLock;

/// Document-relative path to the precomputed traceability manifest in `dist/`.
#[cfg(any(target_arch = "wasm32", test, feature = "test-support"))]
pub const MANIFEST_REL_URL: &str = "./traceability_manifest.json";
const GITHUB_PAPERS_BASE: &str = "https://github.com/fderuiter/OxidizeMath/blob/main/papers";
const GITHUB_PROOFS_BASE: &str =
    "https://github.com/fderuiter/OxidizeMath/blob/main/proofs/OxidizeMath";

/// Per-paper coverage entry rendered inside [`super::TraceabilityTab`].
#[derive(Clone)]
#[doc(hidden)]
pub struct PaperStatus {
    pub name: String,
    pub linked_code: Vec<String>,
}

/// Parses a `traceability_manifest.json` payload into a [`TraceabilityReport`] and optional [`VerificationCertificate`].
pub fn parse_manifest_json(
    raw: &str,
) -> Result<(TraceabilityReport, Option<VerificationCertificate>), crate::GuiError> {
    serde_json::from_str::<TraceabilityManifestPayload>(raw)
        .map(|payload| (payload.report, payload.certificate))
        .map_err(|err| crate::GuiError::codec(format!("Invalid traceability_manifest.json: {err}")))
}

/// Parses a `Verification_Certificate.json` payload into a [`VerificationCertificate`].
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn parse_certificate_json(raw: &str) -> Result<VerificationCertificate, String> {
    serde_json::from_str::<VerificationCertificate>(raw)
        .map_err(|err| format!("Invalid Verification_Certificate.json: {err}"))
}

/// Validates that a web fetch path is document-relative (`./...`) without parent traversal.
#[cfg(any(target_arch = "wasm32", test, feature = "test-support"))]
pub fn is_relative_same_origin_url(url: &str) -> bool {
    url.starts_with("./")
        && !url.contains('\\')
        && !url.contains("://")
        && !url.split('/').any(|seg| seg == "..")
}

/// Returns the canonical GitHub `.tex` source link for a tracked academic paper.
pub fn paper_tex_url(name: &str) -> Option<String> {
    let clean = name.strip_prefix("papers/").unwrap_or(name);
    if clean.starts_with("spec:") || clean.starts_with("registry:") || clean.is_empty() {
        return None;
    }
    let stem = clean
        .strip_suffix(".tex")
        .or_else(|| clean.strip_suffix(".pdf"))
        .unwrap_or(clean);
    (!stem.is_empty()).then(|| format!("{GITHUB_PAPERS_BASE}/{stem}.tex"))
}

/// Returns the canonical GitHub `.lean` source link for a Lean 4 proof module.
pub fn lean_proof_url(module_name: &str) -> Option<String> {
    let clean = module_name.trim_start_matches('/');
    if clean.is_empty() || clean.contains("..") || !clean.ends_with(".lean") {
        return None;
    }
    Some(format!("{GITHUB_PROOFS_BASE}/{clean}"))
}

/// Loads `Verification_Certificate.json` from Cargo's verification output directory or a local directory,
/// falling back to the build-time embedded certificate when inspecting the active workspace.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_local_certificate(base_dir: &str) -> Option<VerificationCertificate> {
    let mut candidates = Vec::new();
    if base_dir.is_empty() {
        if let Some(target_dir) = std::env::var_os("CARGO_TARGET_DIR") {
            candidates.push(
                std::path::PathBuf::from(target_dir)
                    .join("verification/Verification_Certificate.json"),
            );
        }
        candidates.push(std::path::PathBuf::from(
            "target/verification/Verification_Certificate.json",
        ));
        candidates.push(std::path::PathBuf::from("Verification_Certificate.json"));
    } else {
        let base = std::path::Path::new(base_dir);
        candidates.push(base.join("target/verification/Verification_Certificate.json"));
        candidates.push(base.join("Verification_Certificate.json"));
        if let Some(target_dir) = std::env::var_os("CARGO_TARGET_DIR") {
            candidates.push(
                std::path::PathBuf::from(target_dir)
                    .join("verification/Verification_Certificate.json"),
            );
        }
    }
    for candidate in candidates {
        if let Ok(raw) = std::fs::read_to_string(candidate) {
            if let Ok(cert) = parse_certificate_json(&raw) {
                return Some(cert);
            }
        }
    }
    let is_active_workspace = base_dir.is_empty()
        || super::scanner::canonical_workspace_root().is_some_and(|ws| {
            std::path::Path::new(base_dir)
                .canonicalize()
                .is_ok_and(|cand| cand == ws)
        });
    if is_active_workspace {
        return embedded_traceability().ok().and_then(|(_, cert)| cert);
    }
    None
}

/// Static manifest provider registered by the leaf application crate via [`inventory`].
#[doc(hidden)]
pub struct TraceabilityManifestProvider {
    /// Precomputed `traceability_manifest.json` payload embedded by the leaf application crate.
    pub json: &'static str,
}

inventory::collect!(TraceabilityManifestProvider);

static REGISTERED_MANIFEST_JSON: OnceLock<&'static str> = OnceLock::new();

/// Lightweight fallback manifest used when `gui_framework` is tested standalone without a
/// registered application manifest provider.
const FALLBACK_MANIFEST_JSON: &str =
    r#"{"scanned_files":1,"crate_maturity_tiers":{"gui_framework":"Experimental"}}"#;

/// Registers the precomputed `traceability_manifest.json` payload at application startup.
pub fn register_embedded_manifest_json(json: &'static str) {
    let _ = REGISTERED_MANIFEST_JSON.set(json);
}

fn resolve_embedded_manifest_json() -> &'static str {
    if let Some(&json) = REGISTERED_MANIFEST_JSON.get() {
        return json;
    }
    if let Some(provider) = inventory::iter::<TraceabilityManifestProvider>
        .into_iter()
        .next()
    {
        return provider.json;
    }
    FALLBACK_MANIFEST_JSON
}

/// Returns the precomputed [`TraceabilityReport`] on both native and `wasm32` targets.
#[doc(hidden)]
pub fn embedded_traceability_report() -> Result<TraceabilityReport, crate::GuiError> {
    embedded_traceability().map(|(report, _)| report)
}

/// Returns the precomputed traceability report and certificate on native and `wasm32`.
#[doc(hidden)]
pub fn embedded_traceability(
) -> Result<(TraceabilityReport, Option<VerificationCertificate>), crate::GuiError> {
    static CACHE: OnceLock<
        Result<(TraceabilityReport, Option<VerificationCertificate>), crate::GuiError>,
    > = OnceLock::new();
    CACHE
        .get_or_init(|| parse_manifest_json(resolve_embedded_manifest_json()))
        .clone()
}

/// Fetches `./traceability_manifest.json` via [`oxidize_traceability::vfs::WasmVfs`] on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub(crate) async fn fetch_web_traceability(
) -> Result<(TraceabilityReport, Option<VerificationCertificate>), String> {
    use oxidize_traceability::vfs::{VirtualFileSystem, WasmVfs};

    if !is_relative_same_origin_url(MANIFEST_REL_URL) {
        return Err(format!(
            "Refusing non-relative manifest URL: {MANIFEST_REL_URL}"
        ));
    }
    let raw = WasmVfs
        .read_to_string(MANIFEST_REL_URL)
        .await
        .map_err(|err| format!("Failed loading {MANIFEST_REL_URL}: {err}"))?;
    parse_manifest_json(&raw).map_err(|err| err.to_string())
}

/// Renders precomputed or local `Verification_Certificate.json` metrics in the health summary.
pub fn render_certificate_metrics(
    ui: &mut egui::Ui,
    cert: Option<&VerificationCertificate>,
    live_proof_bindings: &std::collections::BTreeMap<
        String,
        oxidize_traceability::traceability::LeanProofBinding,
    >,
    palette: &crate::app::SemanticPalette,
) {
    let Some(cert) = cert else {
        return;
    };
    ui.separator();
    super::proof_panel::render_certificate_signature_status(ui, cert, palette);
    ui.label(format!(
        "Native Execution Coverage: {:.1}% | WASM Path Coverage: {:.1}%",
        cert.native_execution_coverage_pct, cert.wasm_path_coverage_pct
    ));
    ui.label(format!(
        "Assertion Density: {:.2} total | {:.2} verified | {:.2} unverified",
        cert.total_assertion_density,
        cert.verified_modules_density,
        cert.unverified_modules_density
    ));
    render_pyramid_summary(ui, cert, live_proof_bindings, palette);
}

fn render_pyramid_summary(
    ui: &mut egui::Ui,
    cert: &VerificationCertificate,
    live_proof_bindings: &std::collections::BTreeMap<
        String,
        oxidize_traceability::traceability::LeanProofBinding,
    >,
    palette: &crate::app::SemanticPalette,
) {
    if cert.certified_solvers == 0 && cert.tier_counts.is_empty() {
        return;
    }
    ui.add_space(4.0);
    ui.label(egui::RichText::new("6-Tier Scientific Verification Pyramid").strong());
    ui.label(format!(
        "Certified Solvers: {} | Max Interval Width: {:.3e}",
        cert.certified_solvers, cert.max_interval_width
    ));
    ui.horizontal_wrapped(|ui| {
        for tier_key in oxidize_traceability::traceability::CANONICAL_PYRAMID_TIERS {
            let count = cert.tier_counts.get(tier_key).copied().unwrap_or(0);
            let tier_color = if count > 0 {
                palette.success
            } else {
                palette.warning
            };
            ui.label(
                egui::RichText::new(format!("{tier_key}: {count}"))
                    .color(tier_color)
                    .monospace(),
            );
        }
    });
    super::proof_panel::render_interval_and_proof_details(ui, cert, live_proof_bindings);
}

pub use super::proof_panel::render_paper_links;

/// Borrowed view of ready scan state rendered by [`render_ready_report`].
pub(super) struct ReadyReportData<'a> {
    pub papers_map: &'a HashMap<String, PaperStatus>,
    pub orphaned_papers: &'a [String],
    pub unlinked_code: &'a [String],
    pub invalid_links: &'a [(String, String)],
    pub crate_maturity_tiers: &'a std::collections::BTreeMap<
        String,
        oxidizemath::scientific_metadata::theory::MaturityTier,
    >,
    pub module_maturity_tiers: &'a std::collections::BTreeMap<
        String,
        oxidizemath::scientific_metadata::theory::MaturityTier,
    >,
    pub live_proof_bindings: &'a std::collections::BTreeMap<
        String,
        oxidize_traceability::traceability::LeanProofBinding,
    >,
    pub certificate: Option<&'a VerificationCertificate>,
}

fn count_tiers(
    tiers: &std::collections::BTreeMap<
        String,
        oxidizemath::scientific_metadata::theory::MaturityTier,
    >,
) -> (usize, usize, usize) {
    use oxidizemath::scientific_metadata::theory::MaturityTier;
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

fn render_maturity_summary(ui: &mut egui::Ui, data: &ReadyReportData<'_>) {
    use crate::framework::maturity_badge::render_maturity_badge;
    use oxidizemath::scientific_metadata::theory::MaturityTier;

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

fn render_crate_maturity_section(
    ui: &mut egui::Ui,
    crate_tiers: &std::collections::BTreeMap<
        String,
        oxidizemath::scientific_metadata::theory::MaturityTier,
    >,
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

/// Renders the scrollable `Ready` traceability summary, diagnostics, and paper matrix.
pub(super) fn render_ready_report(
    ui: &mut egui::Ui,
    data: &ReadyReportData<'_>,
    paper_pdf_fn: fn(&str) -> Option<String>,
) {
    let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
    egui::ScrollArea::vertical().show(ui, |ui| {
        egui::CollapsingHeader::new("System Health & Alignment")
            .default_open(true)
            .show(ui, |ui| {
                let full_parity = !data.papers_map.is_empty()
                    && data.orphaned_papers.is_empty()
                    && data.unlinked_code.is_empty()
                    && data.invalid_links.is_empty();
                if full_parity {
                    ui.label(egui::RichText::new("100% Parity Achieved").color(palette.success));
                } else {
                    ui.label(egui::RichText::new("Partial Alignment").color(palette.warning));
                }
                ui.label(format!("Total Papers: {}", data.papers_map.len()));
                render_maturity_summary(ui, data);
                render_certificate_metrics(
                    ui,
                    data.certificate,
                    data.live_proof_bindings,
                    &palette,
                );
            });

        render_crate_maturity_section(ui, data.crate_maturity_tiers);
        render_diagnostics(
            ui,
            data.orphaned_papers,
            data.unlinked_code,
            data.invalid_links,
            &palette,
            paper_pdf_fn,
        );
        render_matrix_section(
            ui,
            data.papers_map,
            data.module_maturity_tiers,
            &palette,
            paper_pdf_fn,
        );
    });
}

fn render_diagnostics(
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

fn render_matrix_section(
    ui: &mut egui::Ui,
    papers_map: &HashMap<String, PaperStatus>,
    module_tiers: &std::collections::BTreeMap<
        String,
        oxidizemath::scientific_metadata::theory::MaturityTier,
    >,
    palette: &crate::app::SemanticPalette,
    paper_pdf_fn: fn(&str) -> Option<String>,
) {
    use oxidizemath::scientific_metadata::theory::MaturityTier;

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

#[cfg(any(target_arch = "wasm32", test))]
pub(super) fn resolve_web_fetch_with_embedded_fallback(
    fetch_res: Result<
        (
            oxidize_traceability::traceability::TraceabilityReport,
            Option<VerificationCertificate>,
        ),
        String,
    >,
) -> Result<
    (
        oxidize_traceability::traceability::TraceabilityReport,
        Option<VerificationCertificate>,
    ),
    String,
> {
    match fetch_res {
        Ok(pair) => Ok(pair),
        Err(fetch_err) => embedded_traceability_report()
            .map(|report| (report, embedded_traceability().ok().and_then(|(_, c)| c)))
            .map_err(|_| fetch_err),
    }
}
