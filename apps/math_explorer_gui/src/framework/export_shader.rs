//! Deferred WGSL/GLSL/WebGL2/Shadertoy fragment shader export dispatch, clipboard text helpers, and action-bar UI controls.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::export_ui::export_action_button;
use super::*;
use eframe::egui;
#[cfg(any(feature = "pure_math", feature = "physics"))]
use math_commons::ast::format_glsl_float;
#[cfg(any(feature = "pure_math", feature = "physics"))]
use std::fmt::Write as _;

#[cfg(any(feature = "pure_math", feature = "physics"))]
const COMMON_COMPLEX_SHADER_RESERVED: &[&str] = &[
    "HIGH_CONTRAST",
    "cabs",
    "cacos",
    "carg",
    "casin",
    "catan",
    "catan2",
    "cclamp",
    "ccosh",
    "ccos",
    "cdiv",
    "cexp",
    "cln",
    "clog10",
    "cmax",
    "cmin",
    "cmul",
    "cpow",
    "crect",
    "csinh",
    "csin",
    "csqrt",
    "cstep",
    "ctanh",
    "ctan",
    "cyclic_cosine_palette",
    "ensure_dark_canvas_contrast",
    "fragColor",
    "iResolution",
    "linear_channel_to_srgb",
    "relative_luminance_srgb",
    "srgb_channel_to_linear",
    "u_mouse",
    "u_resolution",
    "u_time",
];

/// Compiles a complex [`MathExpressionInputBar`] into `(const_param_decls, glsl_vec2_expr)`.
#[cfg(any(feature = "pure_math", feature = "physics"))]
pub(crate) fn compile_complex_bar_glsl(
    bar: &MathExpressionInputBar,
    axis_vars: &[&str],
    extra_reserved: &[&str],
    fallback_err: &str,
) -> Result<(String, String), String> {
    let invalid_err = || {
        bar.error_message()
            .unwrap_or_else(|| fallback_err.to_string())
    };
    let expr = bar.expr().ok_or_else(invalid_err)?;
    let compiled = bar.compiled().ok_or_else(invalid_err)?;
    let param_names = compiled.param_names();
    let param_vals = bar.param_slice();

    let mut allowed_vars = Vec::with_capacity(axis_vars.len() + param_names.len());
    allowed_vars.extend_from_slice(axis_vars);
    let mut param_decls = String::new();
    for (idx, name) in param_names.iter().enumerate() {
        let key = name.as_str();
        if axis_vars.contains(&key)
            || COMMON_COMPLEX_SHADER_RESERVED.contains(&key)
            || extra_reserved.contains(&key)
        {
            return Err(format!(
                "Parameter '{name}' collides with a reserved GLSL shader symbol"
            ));
        }
        let val = param_vals.get(idx).copied().unwrap_or(1.0);
        let lit = format_glsl_float(val).map_err(|e| e.to_string())?;
        writeln!(param_decls, "    const vec2 {name} = vec2({lit}, 0.0);").unwrap();
        allowed_vars.push(key);
    }
    let expr_glsl = expr
        .to_glsl_complex_with_vars(&allowed_vars)
        .map_err(|e| e.to_string())?;
    Ok((param_decls, expr_glsl))
}

impl ExportFormat {
    const fn clipboard_item_noun(self) -> &'static str {
        match self {
            Self::Wgsl
            | Self::WgslCompute
            | Self::Glsl
            | Self::GlslWebGl2
            | Self::GlslShadertoy => "shader",
            Self::Tex | Self::Rust | Self::Python => "model",
            _ => "dataset",
        }
    }
}

const COMPUTE_SHADER_EXPORT_ACTIONS: [(&str, &str, ExportFormat, ExportTarget); 2] = [
    (
        "Export Compute WGSL",
        "Export standalone WebGPU @compute WGSL kernel (.wgsl)",
        ExportFormat::WgslCompute,
        ExportTarget::File,
    ),
    (
        "Copy Compute WGSL",
        "Copy standalone WebGPU @compute WGSL kernel to clipboard",
        ExportFormat::WgslCompute,
        ExportTarget::Clipboard,
    ),
];

const SHADER_EXPORT_ACTIONS: [(&str, &str, ExportFormat, ExportTarget); 8] = [
    (
        "Export WGSL",
        "Export standalone WebGPU WGSL fragment shader (.wgsl)",
        ExportFormat::Wgsl,
        ExportTarget::File,
    ),
    (
        "Copy WGSL",
        "Copy standalone WGSL fragment shader to clipboard",
        ExportFormat::Wgsl,
        ExportTarget::Clipboard,
    ),
    (
        "Export GLSL",
        "Export standalone GLSL ES 3.00 and Shadertoy fragment shader (.glsl)",
        ExportFormat::Glsl,
        ExportTarget::File,
    ),
    (
        "Copy GLSL",
        "Copy standalone GLSL fragment shader to clipboard",
        ExportFormat::Glsl,
        ExportTarget::Clipboard,
    ),
    (
        "Export WebGL2 (.frag)",
        "Download standalone WebGL2 (#version 300 es) fragment shader (.frag)",
        ExportFormat::GlslWebGl2,
        ExportTarget::File,
    ),
    (
        "Copy WebGL2",
        "Copy standalone WebGL2 (#version 300 es) fragment shader to clipboard",
        ExportFormat::GlslWebGl2,
        ExportTarget::Clipboard,
    ),
    (
        "Export Shadertoy (.frag)",
        "Download standalone Shadertoy (mainImage) fragment shader (.frag)",
        ExportFormat::GlslShadertoy,
        ExportTarget::File,
    ),
    (
        "Copy Shadertoy",
        "Copy standalone Shadertoy (mainImage) fragment shader to clipboard",
        ExportFormat::GlslShadertoy,
        ExportTarget::Clipboard,
    ),
];

/// Formats a clipboard failure error with guidance toward disk export.
fn format_clipboard_error(err: &str) -> String {
    if err.contains("Export CSV") {
        format!("Clipboard unavailable: {err}")
    } else {
        format!("Clipboard unavailable ({err}). Please use Export CSV to save to disk.")
    }
}

impl SimulationFramework {
    /// Queues a direct fragment shader clipboard copy for deferred end-of-frame dispatch.
    pub(crate) fn queue_shader_clipboard_export(&mut self, format: ExportFormat) {
        self.export_queue
            .push_target(format, ExportTarget::Clipboard);
    }

    /// Opens the high-resolution figure export modal from a global command action.
    pub(crate) fn trigger_palette_figure_export(&mut self) {
        self.open_export_modal_for_active_tool();
    }

    /// Exports the active tool's parameter preset JSON from a global command action.
    pub(crate) fn trigger_palette_preset_export(&mut self) {
        if let Some(tool) = &self.active_tool {
            let slug = tool.name().to_lowercase().replace(' ', "_");
            self.preset_dialog
                .export_preset_result(tool.export_preset_json(), &slug);
        }
    }

    /// Toggles the Theory Context Portal on this framework instance and syncs egui temp state.
    pub(crate) fn toggle_theory_portal_with_ctx(&mut self, ctx: &egui::Context) {
        self.show_theory_portal = !self.show_theory_portal;
        let next = self.show_theory_portal;
        let inst_portal = egui::Id::new((
            "SHOW_THEORY_PORTAL_INST",
            self.domain.as_str(),
            self.instance_id,
        ));
        let dom_portal = egui::Id::new("SHOW_THEORY_PORTAL").with(self.domain.as_str());
        let owner_id = egui::Id::new("FRAMEWORK_OVERLAY_OWNER");
        ctx.data_mut(|d| {
            d.insert_temp(inst_portal, next);
            let is_owner_or_unset = d
                .get_temp::<(String, u64)>(owner_id)
                .is_none_or(|(src, id)| src == self.domain && id == self.instance_id);
            if is_owner_or_unset {
                d.insert_temp(dom_portal, next);
                d.insert_temp(egui::Id::new("SHOW_THEORY_PORTAL"), next);
            }
        });
        ctx.request_repaint();
    }

    /// Renders WGSL, GLSL, WebGL2 (`.frag`), Shadertoy (`.frag`), and WebGPU `@compute` WGSL actions
    /// when the active tool advertises `caps.shader` or `caps.compute_shader`.
    pub(super) fn render_shader_export_items(
        &mut self,
        ui: &mut egui::Ui,
        caps: ExportCapabilities,
        close_on_click: bool,
    ) {
        if caps.shader {
            for (label, tip, format, target) in SHADER_EXPORT_ACTIONS {
                if export_action_button(ui, true, label, tip, close_on_click) {
                    self.enqueue_shader_action(format, target);
                }
            }
        }
        if caps.compute_shader {
            for (label, tip, format, target) in COMPUTE_SHADER_EXPORT_ACTIONS {
                if export_action_button(ui, true, label, tip, close_on_click) {
                    self.enqueue_shader_action(format, target);
                }
            }
        }
    }

    fn enqueue_shader_action(&mut self, format: ExportFormat, target: ExportTarget) {
        match target {
            ExportTarget::File => self.queue_export(format),
            ExportTarget::Clipboard => self.queue_shader_clipboard_export(format),
        }
    }

    /// Dispatches a queued WGSL, Compute WGSL, GLSL, WebGL2, or Shadertoy shader export request.
    pub(super) fn dispatch_shader_export(
        &mut self,
        format: ExportFormat,
        target: ExportTarget,
        ctx: Option<&egui::Context>,
    ) {
        let Some(tool) = &self.active_tool else {
            return;
        };
        let caps = tool.export_capabilities();
        if format == ExportFormat::WgslCompute {
            if !caps.compute_shader {
                self.set_export_status(
                    ExportStatusSeverity::Warning,
                    caps.compute_shader_disabled_reason,
                );
                return;
            }
        } else if !caps.shader {
            self.set_export_status(ExportStatusSeverity::Warning, caps.shader_disabled_reason);
            return;
        }
        let tool_name = tool.name().to_string();
        let shader_res = match format {
            ExportFormat::Wgsl => tool.export_shader_source(ShaderExportFormat::Wgsl),
            ExportFormat::WgslCompute => tool.export_compute_shader_wgsl(),
            ExportFormat::Glsl => tool.export_shader_source(ShaderExportFormat::Glsl),
            ExportFormat::GlslWebGl2 => tool.export_glsl_shader(ShaderDialect::WebGl2Es300),
            ExportFormat::GlslShadertoy => tool.export_glsl_shader(ShaderDialect::Shadertoy),
            _ => return,
        };
        let shader_src = match shader_res {
            Ok(src) if !src.trim().is_empty() => src,
            Ok(_) => {
                self.set_export_status(
                    ExportStatusSeverity::Error,
                    format!("No shader source available to export from {tool_name}."),
                );
                return;
            }
            Err(err) => {
                self.set_export_status(
                    ExportStatusSeverity::Error,
                    format!("Shader export failed: {err}"),
                );
                return;
            }
        };

        match target {
            ExportTarget::File => {
                let filename = Self::build_export_filename(&tool_name, format);
                let bytes = shader_src.as_bytes().to_vec();
                self.complete_file_export(
                    format,
                    &filename,
                    &bytes,
                    Some(shader_src),
                    format.filter_name(),
                    "Shader export failed",
                );
            }
            ExportTarget::Clipboard => {
                self.dispatch_clipboard_text_request(format, shader_src, ctx);
            }
        }
    }

    pub(super) fn dispatch_clipboard_text_request(
        &mut self,
        format: ExportFormat,
        content: String,
        ctx: Option<&egui::Context>,
    ) {
        let label = format.label();
        let noun = format.clipboard_item_noun();
        let res = if let Some(ref writer) = self.export_queue.custom_clipboard_writer {
            writer(&content)
        } else {
            self.write_system_text_clipboard(label, noun, &content, ctx)
        };
        match res {
            Ok(()) => {
                self.export_queue.last_exported_content = Some(content.clone());
                self.export_queue.last_clipboard_content = Some(content);
                let msg = if cfg!(target_arch = "wasm32")
                    && self.export_queue.custom_clipboard_writer.is_none()
                {
                    format!("Copying {label} {noun} to clipboard...")
                } else {
                    format!("Copied {label} {noun} to clipboard!")
                };
                self.set_export_status(ExportStatusSeverity::Success, msg);
            }
            Err(err) => {
                self.set_export_status(ExportStatusSeverity::Error, format_clipboard_error(&err));
            }
        }
    }

    pub(super) fn write_system_text_clipboard(
        &self,
        label: &'static str,
        noun: &'static str,
        content: &str,
        ctx: Option<&egui::Context>,
    ) -> Result<(), String> {
        #[cfg(test)]
        {
            let _ = (label, noun, content, ctx);
            Ok(())
        }
        #[cfg(not(test))]
        {
            if let Some(egui_ctx) = ctx.cloned() {
                let status_id =
                    egui::Id::new(("framework_action_bar_clipboard_status", self.instance_id));
                plot_workbench::export::copy_text_to_clipboard_with_callback(content, move |cb| {
                    egui_ctx.data_mut(|d| {
                        let status = match cb {
                            Ok(()) => ActionBarExportStatus {
                                message: if noun.is_empty() {
                                    format!("Copied {label} to clipboard!")
                                } else {
                                    format!("Copied {label} {noun} to clipboard!")
                                },
                                is_error: false,
                                expires_at_time: None,
                            },
                            Err(err) => ActionBarExportStatus {
                                message: format_clipboard_error(&err),
                                is_error: true,
                                expires_at_time: None,
                            },
                        };
                        d.insert_temp(status_id, status);
                    });
                    egui_ctx.request_repaint();
                })
            } else {
                plot_workbench::export::copy_text_to_clipboard(content)
            }
        }
    }
}
