//! Deferred WGSL/GLSL/WebGL2/Shadertoy fragment shader export dispatch, clipboard text helpers, and action-bar UI controls.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::export_ui::export_action_button;
use super::*;
#[cfg(any(feature = "pure_math", feature = "physics"))]
use crate::math_commons::ast::format_glsl_float;
use eframe::egui;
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
pub fn compile_complex_bar_glsl(
    bar: &MathExpressionInputBar,
    axis_vars: &[&str],
    extra_reserved: &[&str],
    fallback_err: &str,
) -> Result<(String, String), crate::GuiError> {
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
            return Err(crate::GuiError::from(format!(
                "Parameter '{name}' collides with a reserved GLSL shader symbol"
            )));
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

/// Queues a direct fragment shader clipboard copy for deferred end-of-frame dispatch.
pub(in crate::framework) fn queue_shader_clipboard_export(
    fw: &mut SimulationFramework,
    format: ExportFormat,
) {
    fw.export.queue.push_target(format, ExportTarget::Clipboard);
}

/// Opens the high-resolution figure export modal from a global command action.
pub(in crate::framework) fn trigger_palette_figure_export(fw: &mut SimulationFramework) {
    crate::framework::export_modal_host::open_export_modal_for_active_tool(fw);
}

/// Exports the active tool's parameter preset JSON from a global command action.
pub(in crate::framework) fn trigger_palette_preset_export(fw: &mut SimulationFramework) {
    if let Some(tool) = &fw.active_tool {
        let slug = tool.name().to_lowercase().replace(' ', "_");
        fw.persistence
            .preset_dialog
            .export_preset_result(tool.export_preset_json(), &slug);
    }
}

/// Toggles the Theory Context Portal on this framework instance and syncs egui temp state.
pub(in crate::framework) fn toggle_theory_portal_with_ctx(
    fw: &mut SimulationFramework,
    ctx: &egui::Context,
) {
    fw.show_theory_portal = !fw.show_theory_portal;
    let next = fw.show_theory_portal;
    let inst_portal = egui::Id::new((
        "SHOW_THEORY_PORTAL_INST",
        fw.domain.as_str(),
        fw.session.instance_id,
    ));
    let dom_portal = egui::Id::new("SHOW_THEORY_PORTAL").with(fw.domain.as_str());
    let owner_id = egui::Id::new("FRAMEWORK_OVERLAY_OWNER");
    ctx.data_mut(|d| {
        d.insert_temp(inst_portal, next);
        let is_owner_or_unset = d
            .get_temp::<(String, u64)>(owner_id)
            .is_none_or(|(src, id)| src == fw.domain && id == fw.session.instance_id);
        if is_owner_or_unset {
            d.insert_temp(dom_portal, next);
            d.insert_temp(egui::Id::new("SHOW_THEORY_PORTAL"), next);
        }
    });
    ctx.request_repaint();
}

/// Renders WGSL, GLSL, WebGL2 (`.frag`), Shadertoy (`.frag`), and WebGPU `@compute` WGSL actions
/// when the active tool advertises `caps.shader` or `caps.compute_shader`.
pub(in crate::framework) fn render_shader_export_items(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
    caps: ExportCapabilities,
    close_on_click: bool,
) {
    if caps.shader {
        for (label, tip, format, target) in SHADER_EXPORT_ACTIONS {
            if export_action_button(ui, true, label, tip, close_on_click) {
                enqueue_shader_action(fw, format, target);
            }
        }
    }
    if caps.compute_shader {
        for (label, tip, format, target) in COMPUTE_SHADER_EXPORT_ACTIONS {
            if export_action_button(ui, true, label, tip, close_on_click) {
                enqueue_shader_action(fw, format, target);
            }
        }
    }
}

pub(in crate::framework) fn enqueue_shader_action(
    fw: &mut SimulationFramework,
    format: ExportFormat,
    target: ExportTarget,
) {
    match target {
        ExportTarget::File => fw.queue_export(format),
        ExportTarget::Clipboard => queue_shader_clipboard_export(fw, format),
    }
}

fn resolve_shader_source(
    tool: &dyn InteractiveTool,
    format: ExportFormat,
) -> Option<Result<String, crate::GuiError>> {
    Some(match format {
        ExportFormat::Wgsl => tool.export_shader_source(ShaderExportFormat::Wgsl),
        ExportFormat::WgslCompute => tool.export_compute_shader_wgsl(),
        ExportFormat::Glsl => tool.export_shader_source(ShaderExportFormat::Glsl),
        ExportFormat::GlslWebGl2 => tool.export_glsl_shader(ShaderDialect::WebGl2Es300),
        ExportFormat::GlslShadertoy => tool.export_glsl_shader(ShaderDialect::Shadertoy),
        _ => return None,
    })
}

/// Dispatches a queued WGSL, Compute WGSL, GLSL, WebGL2, or Shadertoy shader export request.
pub(in crate::framework) fn dispatch_shader_export(
    fw: &mut SimulationFramework,
    format: ExportFormat,
    target: ExportTarget,
    ctx: Option<&egui::Context>,
) {
    let Some(tool) = &fw.active_tool else {
        return;
    };
    let caps = tool.export_capabilities();
    let disabled_reason = if format == ExportFormat::WgslCompute && !caps.compute_shader {
        Some(caps.compute_shader_disabled_reason)
    } else if format != ExportFormat::WgslCompute && !caps.shader {
        Some(caps.shader_disabled_reason)
    } else {
        None
    };
    if let Some(reason) = disabled_reason {
        fw.set_export_status(ExportStatusSeverity::Warning, reason);
        return;
    }
    let tool_name = tool.name().to_string();
    let Some(shader_res) = resolve_shader_source(tool.as_ref(), format) else {
        return;
    };
    let shader_src = match shader_res {
        Ok(src) if !src.trim().is_empty() => src,
        Ok(_) => {
            fw.set_export_status(
                ExportStatusSeverity::Error,
                format!("No shader source available to export from {tool_name}."),
            );
            return;
        }
        Err(err) => {
            fw.set_export_status(
                ExportStatusSeverity::Error,
                format!("Shader export failed: {err}"),
            );
            return;
        }
    };

    match target {
        ExportTarget::File => {
            let filename =
                crate::framework::export_persistence::build_export_filename(&tool_name, format);
            let bytes = shader_src.as_bytes().to_vec();
            crate::framework::export_persistence::complete_file_export(
                fw,
                format,
                &filename,
                &bytes,
                Some(shader_src),
                format.filter_name(),
                "Shader export failed",
            );
        }
        ExportTarget::Clipboard => {
            dispatch_clipboard_text_request(fw, format, shader_src, ctx);
        }
    }
}

pub(in crate::framework) fn dispatch_clipboard_text_request(
    fw: &mut SimulationFramework,
    format: ExportFormat,
    content: String,
    ctx: Option<&egui::Context>,
) {
    let label = format.label();
    let noun = format.clipboard_item_noun();
    let res = if let Some(ref writer) = fw.export.queue.custom_clipboard_writer {
        writer(&content)
    } else {
        write_system_text_clipboard(fw, label, noun, &content, ctx)
    };
    match res {
        Ok(()) => {
            fw.export.queue.last_exported_content = Some(content.clone());
            fw.export.queue.last_clipboard_content = Some(content);
            let msg = if cfg!(target_arch = "wasm32")
                && fw.export.queue.custom_clipboard_writer.is_none()
            {
                format!("Copying {label} {noun} to clipboard...")
            } else {
                format!("Copied {label} {noun} to clipboard!")
            };
            fw.set_export_status(ExportStatusSeverity::Success, msg);
        }
        Err(err) => {
            fw.set_export_status(
                ExportStatusSeverity::Error,
                format_clipboard_error(err.as_str()),
            );
        }
    }
}

pub(in crate::framework) fn write_system_text_clipboard(
    fw: &SimulationFramework,
    label: &'static str,
    noun: &'static str,
    content: &str,
    ctx: Option<&egui::Context>,
) -> Result<(), crate::GuiError> {
    #[cfg(any(test, feature = "test-support"))]
    {
        let _ = (fw, label, noun, content, ctx);
        Ok(())
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        if let Some(egui_ctx) = ctx.cloned() {
            let status_id = egui::Id::new((
                "framework_action_bar_clipboard_status",
                fw.session.instance_id,
            ));
            (egui_plot::export::copy_text_to_clipboard_with_callback(content, move |cb| {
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
            }))
            .map_err(crate::GuiError::from)
        } else {
            (egui_plot::export::copy_text_to_clipboard(content)).map_err(crate::GuiError::from)
        }
    }
}
