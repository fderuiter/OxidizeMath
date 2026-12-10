#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use super::*;
use std::path::PathBuf;
use std::sync::Arc;

/// Supported formats for deferred end-of-frame dataset, figure, code, and 3D exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExportFormat {
    /// Comma-separated values dataset format (`.csv`).
    Csv,
    /// JavaScript Object Notation dataset format (`.json`).
    Json,
    /// High-resolution Portable Network Graphics figure format (`.png`).
    Png,
    /// Scalable Vector Graphics figure format (`.svg`).
    Svg,
    /// Animated Graphics Interchange Format (`.gif`).
    Gif,
    /// 16-bit PCM Waveform Audio File Format (`.wav`).
    Wav,
    /// Parameter-calibrated LaTeX mathematical model document (`.tex`).
    Tex,
    /// Standalone Rust 2024 numerical solver snippet (`.rs`).
    Rust,
    /// Standalone Python 3 (`numpy` / `scipy`) numerical script (`.py`).
    Python,
    /// Binary Stereolithography watertight 3D mesh format (`.stl`).
    Stl,
    /// Polygon File Format for colored 3D meshes and 3DGS splats (`.ply`).
    Ply,
    /// Wavefront 3D mesh format (`.obj`).
    Obj,
    /// Standalone WebGPU Shading Language fragment shader (`.wgsl`).
    Wgsl,
    /// Standalone WebGPU `@compute` kernel shader (`.wgsl`).
    WgslCompute,
    /// Standalone GLSL ES 3.00 / Shadertoy fragment shader (`.glsl`).
    Glsl,
    /// Standalone WebGL2 (`#version 300 es`) fragment shader (`.frag`).
    GlslWebGl2,
    /// Standalone Shadertoy (`mainImage`) fragment shader (`.frag`).
    GlslShadertoy,
}

impl ExportFormat {
    const fn meta(self) -> (&'static str, &'static str, &'static str, &'static str) {
        match self {
            Self::Csv => ("csv", "CSV", "CSV File", "dataset"),
            Self::Json => ("json", "JSON", "JSON File", "dataset"),
            Self::Png => ("png", "PNG", "PNG Image", "figure"),
            Self::Svg => ("svg", "SVG", "SVG Vector Image", "figure"),
            Self::Gif => ("gif", "GIF", "GIF Animation", "animation"),
            Self::Wav => ("wav", "WAV", "WAV Audio", "audio"),
            Self::Tex => ("tex", "LaTeX", "LaTeX Document", "model"),
            Self::Rust => ("rs", "Rust", "Rust Source File", "model"),
            Self::Python => ("py", "Python", "Python Script", "model"),
            Self::Stl => ("stl", "STL", "STL 3D Mesh", "mesh"),
            Self::Ply => ("ply", "PLY", "PLY 3D Model", "mesh"),
            Self::Obj => ("obj", "OBJ", "Wavefront OBJ Mesh", "mesh"),
            Self::Wgsl => ("wgsl", "WGSL", "WGSL Shader", "shader"),
            Self::WgslCompute => (
                "wgsl",
                "Compute WGSL",
                "WebGPU Compute WGSL Shader",
                "compute",
            ),
            Self::Glsl => ("glsl", "GLSL", "GLSL Shader", "shader"),
            Self::GlslWebGl2 => (
                "frag",
                "WebGL2 GLSL",
                "WebGL2 GLSL Fragment Shader",
                "webgl2",
            ),
            Self::GlslShadertoy => (
                "frag",
                "Shadertoy GLSL",
                "Shadertoy Fragment Shader",
                "shadertoy",
            ),
        }
    }

    /// Returns the standard file extension for this format.
    pub(crate) const fn extension(&self) -> &'static str {
        self.meta().0
    }

    /// Returns the uppercase label for display messages.
    pub(crate) const fn label(&self) -> &'static str {
        self.meta().1
    }

    /// Returns the file dialog filter description.
    pub(crate) const fn filter_name(&self) -> &'static str {
        self.meta().2
    }

    /// Returns the filename stem suffix (`dataset`, `figure`, or `animation`).
    pub(crate) const fn stem_suffix(&self) -> &'static str {
        self.meta().3
    }
}

/// Output destination target for deferred simulation dataset and figure export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ExportTarget {
    /// Save serialized dataset or figure to disk via file save dialog or browser download.
    File,
    /// Copy serialized dataset text or rendered figure image directly to the system clipboard.
    Clipboard,
}

/// A deferred export request combining format and output destination target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ExportRequest {
    /// Dataset or figure serialization format.
    pub(crate) format: ExportFormat,
    /// Output destination target.
    pub(crate) target: ExportTarget,
}

/// Inline status feedback for action-bar export operations.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ActionBarExportStatus {
    /// Human-readable confirmation or error message.
    pub(crate) message: String,
    /// Whether this status indicates an error or warning condition.
    pub(crate) is_error: bool,
    /// Optional `egui` timestamp (`ctx.input(|i| i.time)`) when temporary confirmation expires.
    pub(crate) expires_at_time: Option<f64>,
}

/// Type alias for custom export file writer function.
pub(crate) type CustomExportWriter = Arc<dyn Fn(&str, &[u8]) + Send + Sync>;

/// Type alias for custom clipboard text writer function (useful for deterministic testing).
pub(crate) type CustomClipboardWriter =
    Arc<dyn Fn(&str) -> Result<(), crate::GuiError> + Send + Sync>;

/// Manages pending dataset and figure export requests deferred to the end of the rendering frame.
#[derive(Default)]
pub struct ExportQueue {
    target_requests: Vec<ExportRequest>,
    /// Optional directory to directly write exported files (useful in headless/automated test runs).
    pub(crate) destination_dir: Option<PathBuf>,
    /// Optional custom sink callback to receive exported filenames and file bytes.
    pub(crate) custom_writer: Option<CustomExportWriter>,
    /// Optional custom clipboard sink callback to receive serialized text content.
    pub(crate) custom_clipboard_writer: Option<CustomClipboardWriter>,
    /// Retains the last exported filename (for inspection and verification).
    pub(crate) last_exported_filename: Option<String>,
    /// Retains the last exported file or clipboard text content (for CSV/JSON/SVG inspection).
    pub(crate) last_exported_content: Option<String>,
    /// Retains the last exported raw byte payload (for PNG/GIF/SVG/CSV/JSON verification).
    pub(crate) last_exported_bytes: Option<Vec<u8>>,
    /// Retains the last content copied directly to the clipboard.
    pub(crate) last_clipboard_content: Option<String>,
    /// Current inline status feedback for action-bar export actions.
    pub(crate) status: Option<ActionBarExportStatus>,
}

impl std::fmt::Debug for ExportQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExportQueue")
            .field("target_requests", &self.target_requests)
            .field("destination_dir", &self.destination_dir)
            .field("last_exported_filename", &self.last_exported_filename)
            .field("last_exported_content", &self.last_exported_content)
            .field(
                "last_exported_bytes_len",
                &self.last_exported_bytes.as_ref().map(Vec::len),
            )
            .field("last_clipboard_content", &self.last_clipboard_content)
            .field("status", &self.status)
            .finish()
    }
}

impl ExportQueue {
    /// Queues a file export request, preventing duplicates from rapid repeated clicks within the frame.
    pub(crate) fn push(&mut self, format: ExportFormat) -> bool {
        self.push_target(format, ExportTarget::File)
    }

    /// Queues an export request for a specific output target, deduplicating identical `(format, target)` pairs.
    pub(crate) fn push_target(&mut self, format: ExportFormat, target: ExportTarget) -> bool {
        let req = ExportRequest { format, target };
        if self.target_requests.contains(&req) {
            return false;
        }
        self.target_requests.push(req);
        true
    }

    /// Queues a direct CSV dataset export to the system clipboard, deduplicating rapid clicks.
    pub(crate) fn queue_clipboard_export(&mut self) -> bool {
        self.push_target(ExportFormat::Csv, ExportTarget::Clipboard)
    }

    /// Returns `true` if there are no pending export requests.
    pub(crate) fn is_empty(&self) -> bool {
        self.target_requests.is_empty()
    }

    /// Returns the number of pending export requests across all targets.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.target_requests.len()
    }

    /// Returns a slice of all pending target-aware export requests.
    #[cfg(test)]
    pub(crate) fn export_requests(&self) -> &[ExportRequest] {
        &self.target_requests
    }

    /// Drains all pending target-aware export requests from the queue.
    pub(crate) fn drain_requests(&mut self) -> Vec<ExportRequest> {
        std::mem::take(&mut self.target_requests)
    }

    /// Removes any queued requests matching `format`.
    pub(crate) fn remove_format(&mut self, format: ExportFormat) {
        self.target_requests.retain(|req| req.format != format);
    }
}

impl SimulationFramework {
    /// Records an export status message with visual severity styling and dispatches a screen-reader announcement.
    pub(crate) fn set_export_status(
        &mut self,
        severity: ExportStatusSeverity,
        message: impl Into<String>,
    ) {
        let msg = message.into();
        crate::accessibility::announce_status_with_priority(&msg, severity.aria_priority());
        self.export.status_severity = severity;
        self.export.status_message = Some(msg.clone());
        self.export.queue.status = Some(ActionBarExportStatus {
            message: msg,
            is_error: severity != ExportStatusSeverity::Success,
            expires_at_time: None,
        });
    }
}

pub(super) fn materialize_shared_datasets(
    datasets: &[(String, egui_plot::SharedPoints)],
) -> Vec<(String, Vec<[f64; 2]>)> {
    datasets
        .iter()
        .map(|(name, pts)| (name.clone(), pts.to_vec()))
        .collect()
}

impl SimulationFramework {
    /// Queues a dataset or figure file export request for deferred end-of-frame dispatch.
    pub fn queue_export(&mut self, format: ExportFormat) {
        if format == ExportFormat::Gif && self.export.gif_job.is_some() {
            return;
        }
        self.export.queue.push(format);
    }

    /// Queues a direct CSV dataset clipboard export for deferred end-of-frame dispatch.
    pub fn queue_clipboard_export(&mut self) {
        self.export.queue.queue_clipboard_export();
    }

    /// Dispatches all pending export requests with an `egui::Context` for repaint scheduling and async callbacks.
    pub(crate) fn dispatch_pending_exports_with_ctx(&mut self, ctx: &egui::Context) {
        if self.export.queue.is_empty() {
            return;
        }
        let requests = self.export.queue.drain_requests();
        if self.active_tool.is_none() {
            self.set_export_status(
                ExportStatusSeverity::Warning,
                "No active simulation tool available for export.",
            );
            ctx.request_repaint();
            return;
        }
        for req in requests {
            self.dispatch_single_request(req, Some(ctx));
        }
        ctx.request_repaint();
    }

    fn dispatch_single_request(&mut self, req: ExportRequest, ctx: Option<&egui::Context>) {
        match (req.format, req.target) {
            (ExportFormat::Csv | ExportFormat::Json, target) => {
                crate::framework::export_dataset::dispatch_dataset_export(
                    self, req.format, target, ctx,
                );
            }
            (ExportFormat::Png, ExportTarget::File) => {
                crate::framework::export_figure::dispatch_png_export(self)
            }
            (ExportFormat::Png, ExportTarget::Clipboard) => {
                crate::framework::export_figure::dispatch_png_clipboard_export(self, ctx)
            }
            (ExportFormat::Svg, _) => crate::framework::export_figure::dispatch_svg_export(self),
            (ExportFormat::Gif, _) => crate::framework::export_gif_job::start_gif_export(self, ctx),
            (ExportFormat::Wav, _) => crate::framework::export_audio::dispatch_wav_export(self),
            (ExportFormat::Tex | ExportFormat::Rust | ExportFormat::Python, target) => {
                crate::framework::code_export::dispatch_code_export(self, req.format, target, ctx);
            }
            (ExportFormat::Stl | ExportFormat::Ply | ExportFormat::Obj, target) => {
                crate::framework::export_3d::dispatch_3d_export(self, req.format, target, ctx);
            }
            (
                ExportFormat::Wgsl
                | ExportFormat::WgslCompute
                | ExportFormat::Glsl
                | ExportFormat::GlslWebGl2
                | ExportFormat::GlslShadertoy,
                target,
            ) => {
                crate::framework::export_shader::dispatch_shader_export(
                    self, req.format, target, ctx,
                );
            }
        }
    }

    pub fn export_datasets_with_fallback(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        super::export_dataset::export_datasets_with_fallback(self)
    }

    pub fn export_datasets_3d_with_fallback(&self) -> Vec<(String, Vec<[f64; 3]>)> {
        super::export_dataset::export_datasets_3d_with_fallback(self)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn active_gif_progress(&self) -> Option<(usize, usize)> {
        super::export_gif_job::active_gif_progress(self)
    }
    #[cfg(any(test, feature = "test-support"))]
    pub fn cancel_active_gif_export(&mut self, user_initiated: bool) -> bool {
        super::export_gif_job::cancel_active_gif_export(self, user_initiated)
    }
    pub fn queue_shader_clipboard_export(&mut self, format: ExportFormat) {
        super::export_shader::queue_shader_clipboard_export(self, format);
    }
    pub fn trigger_palette_figure_export(&mut self) {
        super::export_shader::trigger_palette_figure_export(self);
    }
    pub fn trigger_palette_preset_export(&mut self) {
        super::export_shader::trigger_palette_preset_export(self);
    }
    pub fn toggle_theory_portal_with_ctx(&mut self, ctx: &egui::Context) {
        super::export_shader::toggle_theory_portal_with_ctx(self, ctx);
    }

    pub fn active_challenge_id(&self) -> Option<&'static str> {
        super::challenge::active_challenge_id(self)
    }

    pub fn launch_challenge_card(
        &mut self,
        card: &crate::starter_gallery::ChallengeCard,
    ) -> Result<(), crate::GuiError> {
        (super::challenge::launch_challenge_card(self, card)).map_err(crate::GuiError::from)
    }

    pub fn launch_challenge_by_id(
        &mut self,
        challenge_id: &str,
        ctx: Option<&egui::Context>,
    ) -> Result<(), crate::GuiError> {
        (super::challenge::launch_challenge_by_id(self, challenge_id, ctx))
            .map_err(crate::GuiError::from)
    }

    pub fn reset_active_challenge_baseline(
        &mut self,
        ctx: Option<&egui::Context>,
    ) -> Result<(), crate::GuiError> {
        (super::challenge::reset_active_challenge_baseline(self, ctx))
            .map_err(crate::GuiError::from)
    }

    pub fn exit_active_challenge(&mut self, ctx: Option<&egui::Context>) {
        super::challenge::exit_active_challenge(self, ctx);
    }

    pub fn active_tool_id(&self) -> Option<&'static str> {
        super::url_share::active_tool_id(self)
    }

    pub fn url_state_revision(&self) -> u64 {
        super::url_share::url_state_revision(self)
    }

    pub fn export_url_preset_json(&self) -> Result<Option<String>, crate::GuiError> {
        (super::url_share::export_url_preset_json(self)).map_err(crate::GuiError::from)
    }

    pub fn export_workspace_url_preset_json(&self) -> Result<Option<String>, crate::GuiError> {
        (super::url_share::export_workspace_url_preset_json(self)).map_err(crate::GuiError::from)
    }

    #[cfg(test)]
    pub fn export_share_url_params(
        &self,
        tab_slug: &str,
    ) -> Result<crate::url_state::ShareUrlParams, crate::GuiError> {
        super::url_share::export_share_url_params(self, tab_slug).map_err(crate::GuiError::from)
    }

    pub fn export_workspace_share_url_params(
        &self,
        tab_slug: &str,
    ) -> Result<crate::url_state::ShareUrlParams, crate::GuiError> {
        (super::url_share::export_workspace_share_url_params(self, tab_slug))
            .map_err(crate::GuiError::from)
    }

    #[cfg(test)]
    pub fn encode_share_fragment_for_tab(&self, tab_slug: &str) -> Result<String, crate::GuiError> {
        super::url_share::encode_share_fragment_for_tab(self, tab_slug)
            .map_err(crate::GuiError::from)
    }

    #[cfg(test)]
    pub fn encode_share_url(&self) -> Result<String, crate::GuiError> {
        super::url_share::encode_share_url(self).map_err(crate::GuiError::from)
    }

    pub fn encode_single_pane_share_url(&self) -> Result<String, crate::GuiError> {
        (super::url_share::encode_single_pane_share_url(self)).map_err(crate::GuiError::from)
    }

    pub fn import_url_preset_json(
        &mut self,
        tool_id: Option<&str>,
        preset_json: Option<&str>,
    ) -> Result<(), crate::GuiError> {
        (super::url_share::import_url_preset_json(self, tool_id, preset_json))
            .map_err(crate::GuiError::from)
    }

    pub fn import_workspace_url_preset_json(
        &mut self,
        tool_id: Option<&str>,
        preset_json: Option<&str>,
    ) -> Result<(), crate::GuiError> {
        (super::url_share::import_workspace_url_preset_json(self, tool_id, preset_json))
            .map_err(crate::GuiError::from)
    }

    pub fn import_url_share_params(
        &mut self,
        params: &crate::url_state::ShareUrlParams,
        ctx: Option<&egui::Context>,
    ) -> Result<(), crate::GuiError> {
        super::url_share::hydrate::import_url_share_params(self, params, ctx)
    }

    pub fn import_workspace_url_share_params(
        &mut self,
        params: &crate::url_state::ShareUrlParams,
        ctx: Option<&egui::Context>,
    ) -> Result<(), crate::GuiError> {
        super::url_share::hydrate::import_workspace_url_share_params(self, params, ctx)
    }
}

#[cfg(all(
    test,
    feature = "ai",
    feature = "applied",
    feature = "biology",
    feature = "climate",
    feature = "epidemiology",
    feature = "physics",
    feature = "pure_math"
))]
#[path = "deferred_export_audit_tests.rs"]
mod deferred_export_audit_tests;

#[cfg(all(
    test,
    feature = "ai",
    feature = "applied",
    feature = "biology",
    feature = "climate",
    feature = "epidemiology",
    feature = "physics",
    feature = "pure_math"
))]
#[path = "deferred_export_adapters_tests.rs"]
mod deferred_export_adapters_tests;
