//! Unified code artifact representation and cold-path `.tex`, `.rs`, and `.py` export dispatch.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::*;
use eframe::egui;

pub use oxidizemath::export::CodeArtifact;

/// Dispatches a deferred `.tex`, `.rs`, or `.py` code export request on the cold export path.
pub(in crate::framework) fn dispatch_code_export(
    fw: &mut SimulationFramework,
    format: ExportFormat,
    target: ExportTarget,
    ctx: Option<&egui::Context>,
) {
    let Some(tool) = &fw.active_tool else {
        return;
    };
    let caps = tool.export_capabilities();
    if !caps.code {
        fw.set_export_status(ExportStatusSeverity::Warning, caps.code_disabled_reason);
        return;
    }
    let tool_name = tool.name().to_string();
    if !tool.has_finite_parameters() {
        fw.set_export_status(
            ExportStatusSeverity::Error,
            format!(
                "Cannot export {} model from {tool_name}: active parameters must be finite.",
                format.label()
            ),
        );
        return;
    }
    let Some(artifact) = tool.export_code_artifact() else {
        fw.set_export_status(
            ExportStatusSeverity::Error,
            format!(
                "Cannot export {} model from {tool_name}: ensure active equation and parameters are valid.",
                format.label()
            ),
        );
        return;
    };
    if let Err(err) = artifact.validate() {
        fw.set_export_status(ExportStatusSeverity::Error, err.to_string());
        return;
    }

    let content = match (format, target) {
        (ExportFormat::Tex, ExportTarget::File) => artifact.to_tex_document(&tool_name),
        (ExportFormat::Tex, ExportTarget::Clipboard) => artifact.calibrated_latex,
        (ExportFormat::Rust, _) => artifact.rust_source,
        (ExportFormat::Python, _) => artifact.python_source,
        _ => return,
    };

    match target {
        ExportTarget::File => {
            let filename =
                crate::framework::export_persistence::build_export_filename(&tool_name, format);
            let bytes = content.as_bytes().to_vec();
            crate::framework::export_persistence::complete_file_export(
                fw,
                format,
                &filename,
                &bytes,
                Some(content),
                format.filter_name(),
                "Code export failed",
            );
        }
        ExportTarget::Clipboard => {
            copy_code_payload_to_clipboard(fw, format.label(), content, ctx);
        }
    }
}

/// Copies an arbitrary code or LaTeX snippet to the clipboard and emits an ARIA live-region confirmation.
pub(in crate::framework) fn copy_code_payload_to_clipboard(
    fw: &mut SimulationFramework,
    label: &'static str,
    content: String,
    ctx: Option<&egui::Context>,
) {
    if content.trim().is_empty() {
        fw.set_export_status(
            ExportStatusSeverity::Error,
            format!("Cannot copy empty {label} payload to clipboard."),
        );
        return;
    }
    if let Some(egui_ctx) = ctx {
        egui_ctx.copy_text(content.clone());
    }
    let res = if let Some(ref writer) = fw.export.queue.custom_clipboard_writer {
        writer(&content)
    } else {
        crate::framework::export_shader::write_system_text_clipboard(fw, label, "", &content, ctx)
    };
    match res {
        Ok(()) => {
            fw.export.queue.last_exported_content = Some(content.clone());
            fw.export.queue.last_clipboard_content = Some(content);
            let msg = if cfg!(target_arch = "wasm32")
                && fw.export.queue.custom_clipboard_writer.is_none()
            {
                format!("Copying {label} to clipboard...")
            } else {
                format!("Copied {label} to clipboard!")
            };
            fw.set_export_status(ExportStatusSeverity::Success, msg);
        }
        Err(err) => {
            fw.set_export_status(
                ExportStatusSeverity::Error,
                format!("Clipboard unavailable ({err}). Please save the exported file to disk."),
            );
        }
    }
}
