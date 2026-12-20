#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;
use std::collections::HashMap;

mod presets;
mod report_view;
pub use presets::*;
#[cfg(test)]
mod offline_fallback_tests;
#[doc(hidden)]
pub mod proof_panel;
#[doc(hidden)]
pub mod scanner;
#[doc(hidden)]
pub mod web_snapshot;

#[cfg(all(any(test, feature = "test-support"), not(target_arch = "wasm32")))]
pub use scanner::execute_workspace_scan;
#[cfg(not(target_arch = "wasm32"))]
#[doc(hidden)]
pub use web_snapshot::embedded_traceability_report;
#[doc(hidden)]
pub use web_snapshot::PaperStatus;
#[cfg(any(test, feature = "test-support"))]
pub use web_snapshot::{is_relative_same_origin_url, MANIFEST_REL_URL};
pub use web_snapshot::{paper_tex_url, render_paper_links};

/// Interactive traceability and scientific verification dashboard tab.
#[derive(Default)]
pub struct TraceabilityTab {
    #[doc(hidden)]
    pub papers: HashMap<String, PaperStatus>,
    #[doc(hidden)]
    pub orphaned_papers: Vec<String>,
    unlinked_code: Vec<String>,
    invalid_links: Vec<(String, String)>,
    crate_maturity_tiers:
        std::collections::BTreeMap<String, oxidizemath::scientific_metadata::theory::MaturityTier>,
    module_maturity_tiers:
        std::collections::BTreeMap<String, oxidizemath::scientific_metadata::theory::MaturityTier>,
    live_proof_bindings:
        std::collections::BTreeMap<String, oxidize_traceability::traceability::LeanProofBinding>,
    #[doc(hidden)]
    pub repo_path: Option<String>,
    user_picked_repo: bool,
    #[doc(hidden)]
    pub report_rx: Option<
        std::sync::mpsc::Receiver<
            Result<oxidize_traceability::traceability::TraceabilityReport, String>,
        >,
    >,
    cert_rx: Option<std::sync::mpsc::Receiver<Option<web_snapshot::VerificationCertificate>>>,
    #[doc(hidden)]
    pub certificate: Option<web_snapshot::VerificationCertificate>,
    #[doc(hidden)]
    pub has_initial_scan: bool,
    /// Current traceability scan and manifest state.
    pub state: TraceabilityScanState,
}

#[allow(missing_docs)]
impl TraceabilityTab {
    #[cfg(test)]
    pub fn retry(&mut self) {
        self.refresh();
    }

    #[cfg(test)]
    pub fn error_message(&self) -> Option<&str> {
        self.state.error()
    }

    /// Returns `true` if `manifest` declares a `[workspace]` section header.
    #[cfg(all(any(test, feature = "test-support"), not(target_arch = "wasm32")))]
    #[oxidizemath::verified_engine::verified]
    pub fn has_workspace_header(manifest: &str) -> bool {
        scanner::has_workspace_header(manifest)
    }

    /// Resolves the canonical workspace root directory when running host tests.
    #[cfg(all(any(test, feature = "test-support"), not(target_arch = "wasm32")))]
    #[oxidizemath::verified_engine::verified]
    pub fn canonical_workspace_root() -> Option<std::path::PathBuf> {
        scanner::canonical_workspace_root()
    }

    /// Joins relative path segments onto `base` for traceability path tests.
    #[cfg(all(any(test, feature = "test-support"), not(target_arch = "wasm32")))]
    #[oxidizemath::verified_engine::verified]
    pub fn join_relative_segments(base: &std::path::Path, rel: &str) -> std::path::PathBuf {
        scanner::join_relative_segments(base, rel)
    }

    #[oxidizemath::verified_engine::verified]
    #[doc(hidden)]
    pub fn paper_url_for_target(name: &str, is_wasm: bool) -> Option<String> {
        let trimmed = name.trim();
        let clean = trimmed.strip_prefix("papers/").unwrap_or(trimmed);
        if clean.is_empty() || clean.starts_with("spec:") || clean.starts_with("registry:") {
            return None;
        }
        let base = if is_wasm {
            "."
        } else {
            "https://fderuiter.github.io/OxidizeMath"
        };
        if let Some(stem) = clean.strip_suffix(".tex") {
            (!stem.is_empty()).then(|| format!("{base}/{stem}.pdf"))
        } else if let Some(stem) = clean.strip_suffix(".pdf") {
            (!stem.is_empty()).then(|| format!("{base}/{stem}.pdf"))
        } else {
            Some(format!("{base}/{clean}.pdf"))
        }
    }

    /// Resolves the HTML URL for a paper name given whether the target is WASM.
    #[cfg(any(test, feature = "test-support"))]
    pub fn paper_html_url_for_target(name: &str, is_wasm: bool) -> Option<String> {
        proof_panel::paper_html_url_for_target(name, is_wasm)
    }

    pub fn paper_html_url(name: &str) -> Option<String> {
        proof_panel::paper_html_url_for_target(name, cfg!(target_arch = "wasm32"))
    }

    pub fn paper_url(name: &str) -> Option<String> {
        Self::paper_url_for_target(name, cfg!(target_arch = "wasm32"))
    }

    #[cfg(test)]
    pub fn online_document_url(&self, name: &str) -> Option<String> {
        let clean = name.strip_prefix("papers/").unwrap_or(name);
        let is_tracked = self.papers.keys().any(|k| {
            let k_clean = k.strip_prefix("papers/").unwrap_or(k.as_str());
            k == name || k_clean == clean
        }) || self.orphaned_papers.iter().any(|p| {
            let p_clean = p.strip_prefix("papers/").unwrap_or(p.as_str());
            p == name || p_clean == clean
        });
        is_tracked.then(|| Self::paper_url(name)).flatten()
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn select_directory(&mut self, path: &std::path::Path) {
        match scanner::validate_picked_repo_path(path) {
            Ok(normalized) => {
                self.repo_path = Some(normalized);
                self.user_picked_repo = true;
                self.refresh();
            }
            Err(err) => {
                self.clear_results();
                self.repo_path = None;
                self.user_picked_repo = false;
                self.report_rx = None;
                self.cert_rx = None;
                self.has_initial_scan = true;
                self.state = TraceabilityScanState::Failed(err);
            }
        }
    }

    fn clear_results(&mut self) {
        self.papers.clear();
        self.orphaned_papers.clear();
        self.unlinked_code.clear();
        self.invalid_links.clear();
        self.crate_maturity_tiers.clear();
        self.module_maturity_tiers.clear();
        self.live_proof_bindings.clear();
        self.certificate = None;
    }

    pub fn refresh(&mut self) {
        self.has_initial_scan = true;
        self.clear_results();
        self.repo_path = self
            .repo_path
            .as_deref()
            .and_then(|raw| scanner::revalidate_repo_path(raw, self.user_picked_repo));
        if self.repo_path.is_none() {
            self.user_picked_repo = false;
        }
        self.state = TraceabilityScanState::Scanning;

        let (tx, rx) = std::sync::mpsc::channel();
        let (cert_tx, cert_rx) = std::sync::mpsc::channel();
        self.report_rx = Some(rx);
        self.cert_rx = Some(cert_rx);

        #[cfg(not(target_arch = "wasm32"))]
        scanner::dispatch_native_refresh(self.repo_path.clone(), tx, cert_tx);

        #[cfg(target_arch = "wasm32")]
        wasm_bindgen_futures::spawn_local(async move {
            match web_snapshot::resolve_web_fetch_result(
                web_snapshot::fetch_web_traceability().await,
            ) {
                Ok((report, cert)) => {
                    let _ = cert_tx.send(cert);
                    let _ = tx.send(Ok(report));
                }
                Err(err) => {
                    let _ = tx.send(Err(err));
                }
            }
        });
    }

    #[doc(hidden)]
    pub fn apply_scan_report(
        &mut self,
        report: oxidize_traceability::traceability::TraceabilityReport,
    ) {
        self.clear_results();
        self.orphaned_papers = report
            .orphaned_papers
            .into_iter()
            .filter(|p| !p.starts_with("spec:") && !p.starts_with("registry:"))
            .collect();
        self.unlinked_code = report.unlinked_code;
        self.invalid_links = report.invalid_links;
        self.crate_maturity_tiers = report
            .crate_maturity_tiers
            .into_iter()
            .map(|(k, v)| {
                (
                    k,
                    oxidizemath::scientific_metadata::theory::MaturityTier::parse_label(&v)
                        .unwrap_or_default(),
                )
            })
            .collect();
        self.module_maturity_tiers = report
            .module_maturity_tiers
            .into_iter()
            .map(|(k, v)| {
                (
                    k,
                    oxidizemath::scientific_metadata::theory::MaturityTier::parse_label(&v)
                        .unwrap_or_default(),
                )
            })
            .collect();
        self.live_proof_bindings = report.lean4_proof_bindings;

        for (paper_name, linked_code) in report.paper_coverage {
            if !paper_name.starts_with("spec:") && !paper_name.starts_with("registry:") {
                self.papers.insert(
                    paper_name.clone(),
                    PaperStatus {
                        name: paper_name,
                        linked_code,
                    },
                );
            }
        }

        if self.papers.is_empty() && self.orphaned_papers.is_empty() {
            self.state = TraceabilityScanState::Failed(
                "No academic papers (.tex) were discovered in the repository.".to_string(),
            );
        } else {
            self.state = TraceabilityScanState::Ready;
        }
    }

    fn poll_scan_channels(&mut self) {
        let Some(rx) = &self.report_rx else {
            return;
        };
        match rx.try_recv() {
            Ok(Ok(report)) => {
                self.report_rx = None;
                self.apply_scan_report(report);
                self.certificate = self
                    .cert_rx
                    .as_ref()
                    .and_then(|crx| crx.try_recv().ok())
                    .flatten();
                self.cert_rx = None;
            }
            Ok(Err(err)) => {
                self.state = TraceabilityScanState::Failed(err);
                self.report_rx = None;
                self.cert_rx = None;
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.state = TraceabilityScanState::Failed(
                    "Worker thread disconnected unexpectedly".to_string(),
                );
                self.report_rx = None;
                self.cert_rx = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
    }

    fn render_portal_toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.heading("Theory-to-Code Traceability Portal");
            crate::framework::render_workspace_history_buttons(ui);
            if ui.button("Refresh").clicked() {
                self.refresh();
            }
            self.render_share_link_button(ui);
            #[cfg(not(target_arch = "wasm32"))]
            if ui.button("Select Codebase Directory...").clicked() {
                if let Some(path) = rfd::FileDialog::new().pick_folder() {
                    self.select_directory(&path);
                }
            }

            if let Some(path) = &self.repo_path {
                ui.label(format!("Scanning: {}", path));
            } else {
                ui.label("Scanning: default workspace");
            }
        });
        ui.separator();
    }

    fn render_failed_banner(&mut self, ui: &mut egui::Ui, err: &str) {
        let err_color = crate::app::SemanticPalette::from_visuals(ui.visuals()).error;
        let mut retry_clicked = false;
        #[cfg(not(target_arch = "wasm32"))]
        let mut picked_dir: Option<std::path::PathBuf> = None;

        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.vertical(|ui| {
                ui.label(
                    egui::RichText::new(format!("⚠️ Scan Failed: {}", err))
                        .color(err_color)
                        .strong(),
                );
                ui.horizontal(|ui| {
                    if ui.button("Retry").clicked() {
                        retry_clicked = true;
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    if ui.button("Select Codebase Directory...").clicked() {
                        picked_dir = rfd::FileDialog::new().pick_folder();
                    }
                });
            });
        });

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(path) = picked_dir {
            self.select_directory(&path);
            return;
        }
        if retry_clicked {
            self.refresh();
        }
    }
}

impl ExplorerTab for TraceabilityTab {
    fn name(&self) -> &'static str {
        "Traceability Portal"
    }

    fn state_revision(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.repo_path.hash(&mut h);
        h.finish().max(1)
    }

    fn export_url_preset_json(&self) -> Result<Option<String>, crate::GuiError> {
        self.to_compact_url_json().map(Some)
    }

    fn import_url_preset_json(
        &mut self,
        tool_id: Option<&str>,
        preset_json: Option<&str>,
    ) -> Result<(), crate::GuiError> {
        if let Some(req_tool) = tool_id {
            if !crate::url_state::matches_tab_slug(req_tool, self.url_slug(), self.name()) {
                return Err(crate::GuiError::from(format!(
                    "Tab '{}' does not support sub-tool '{req_tool}'",
                    self.name()
                )));
            }
        }
        if let Some(json_str) = preset_json {
            crate::url_state::validate_url_preset_json(json_str)?;
            self.from_json_str(json_str)?;
        }
        Ok(())
    }

    fn import_workspace_url_preset_json(
        &mut self,
        tool_id: Option<&str>,
        preset_json: Option<&str>,
    ) -> Result<(), crate::GuiError> {
        if let Some(req_tool) = tool_id {
            if !crate::url_state::matches_tab_slug(req_tool, self.url_slug(), self.name()) {
                return Err(crate::GuiError::from(format!(
                    "Tab '{}' does not support sub-tool '{req_tool}'",
                    self.name()
                )));
            }
        }
        if let Some(json_str) = preset_json {
            crate::url_state::validate_workspace_url_preset_json(json_str)?;
            self.from_json_str_with_max_bytes(
                json_str,
                crate::url_state::MAX_DECODED_WORKSPACE_URL_BYTES,
            )?;
        }
        Ok(())
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&TraceabilityState {
            repo_path: self.repo_path.clone(),
        })
        .ok()
    }

    fn load_state(&mut self, state: &str) {
        let validated = serde_json::from_str::<TraceabilityState>(state)
            .ok()
            .and_then(|s| s.repo_path)
            .as_deref()
            .and_then(scanner::validate_session_repo_path);
        self.user_picked_repo = false;
        if self.repo_path != validated {
            self.repo_path = validated;
            self.report_rx = None;
            self.cert_rx = None;
            self.has_initial_scan = false;
            self.state = TraceabilityScanState::Idle;
        }
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_scan_channels();
        if !self.has_initial_scan {
            self.refresh();
        }
        if self.state.is_scanning() {
            ui.ctx().request_repaint();
        }

        egui::CentralPanel::default().show_inside(ui, |ui| {
            self.render_portal_toolbar(ui);
            match self.state.clone() {
                TraceabilityScanState::Scanning => {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Scanning repository via Virtual File System...");
                    });
                }
                TraceabilityScanState::Failed(err) => self.render_failed_banner(ui, &err),
                TraceabilityScanState::Idle => {
                    ui.label("Traceability scan is idle. Click Refresh to scan.");
                }
                TraceabilityScanState::Ready => web_snapshot::render_ready_report(
                    ui,
                    &web_snapshot::ReadyReportData {
                        papers_map: &self.papers,
                        orphaned_papers: &self.orphaned_papers,
                        unlinked_code: &self.unlinked_code,
                        invalid_links: &self.invalid_links,
                        crate_maturity_tiers: &self.crate_maturity_tiers,
                        module_maturity_tiers: &self.module_maturity_tiers,
                        live_proof_bindings: &self.live_proof_bindings,
                        certificate: self.certificate.as_ref(),
                    },
                    Self::paper_url,
                ),
            }
        });
    }
}

inventory::submit! {
    TabDescriptor {
        id: "traceability",
        display_name: "Traceability Portal",
        academic_domain: crate::app::AcademicDomain::AppliedMath,
        legacy_aliases: &["TraceabilityTab"],
        module_tokens: &[],
        paper_tokens: &[],
        order: 34,
        build: || Box::new(TraceabilityTab::default()),
    }
}

#[cfg(test)]
mod traceability_alias_tests {
    use super::*;

    #[test]
    fn test_traceability_tab_accepts_canonical_and_legacy_alias_in_url_preset_import() {
        let mut tab = TraceabilityTab::default();
        assert!(tab.import_url_preset_json(None, None).is_ok());
        assert!(tab
            .import_url_preset_json(Some("traceability"), None)
            .is_ok());
        assert!(tab
            .import_url_preset_json(Some("Traceability Portal"), None)
            .is_ok());
        assert!(
            tab.import_url_preset_json(Some("TraceabilityTab"), None)
                .is_ok(),
            "TraceabilityTab legacy alias must be accepted for backward compatibility"
        );
        assert!(tab
            .import_workspace_url_preset_json(Some("TraceabilityTab"), None)
            .is_ok());
        assert!(tab
            .import_url_preset_json(Some("NonExistentTool"), None)
            .is_err());
    }
}

// [cite:essay]
