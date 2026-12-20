//! Standalone WebGPU/Bevy `.wgsl` and GLSL ES 3.00 / Shadertoy `.glsl` shader assembly and live preview UI.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::math_commons::ast::{Expr, ShaderTarget};
use eframe::egui;

use super::ShaderExportFormat;

pub use crate::math_commons::ast::shader_foundry::ShaderUniformDefaults;

/// Cached live shader code preview state shared by shader-capable tools.
#[derive(Clone, Debug)]
pub struct ShaderPreviewState {
    /// Currently selected shader preview target (`WGSL` or `GLSL`).
    pub format: ShaderExportFormat,
    cached_key: Option<(ShaderExportFormat, u64)>,
    cached_source: Result<String, String>,
}

impl Default for ShaderPreviewState {
    fn default() -> Self {
        Self {
            format: ShaderExportFormat::Wgsl,
            cached_key: None,
            cached_source: Ok(String::new()),
        }
    }
}

impl ShaderPreviewState {
    /// Invalidates the cached shader preview so the next open preview frame regenerates it.
    pub fn invalidate(&mut self) {
        self.cached_key = None;
    }

    /// Returns the cached shader source for `revision`, recomputing via `build` only on cache miss.
    pub fn get_or_build<F>(&mut self, revision: u64, build: F) -> &Result<String, String>
    where
        F: FnOnce(ShaderExportFormat) -> Result<String, String>,
    {
        let key = (self.format, revision);
        if self.cached_key != Some(key) {
            self.cached_source = build(self.format);
            self.cached_key = Some(key);
        }
        &self.cached_source
    }
}

#[path = "shader_foundry_compute.rs"]
mod compute;

pub use super::shader_params::{bind_complex_shader_params, validate_complex_shader_vars};
pub use compute::{
    emit_monte_carlo_compute_wgsl, emit_ode_rollout_compute_wgsl, emit_pde_stencil_compute_wgsl,
    emit_quantum_wave_compute_wgsl, MonteCarloComputeSpec, MonteCarloPayoffKind,
    OdeRolloutComputeSpec, PdeComputeKinetics, PdeStencilComputeSpec, QuantumWaveComputeSpec,
};

const fn to_ast_target(format: ShaderExportFormat) -> ShaderTarget {
    match format {
        ShaderExportFormat::Wgsl => ShaderTarget::Wgsl,
        ShaderExportFormat::Glsl => ShaderTarget::Glsl,
    }
}

/// Assembles a standalone WebGPU/Bevy `.wgsl` or GLSL ES 3.00 / Shadertoy `.glsl` fractal fragment shader.
pub fn emit_fractal_shader(
    format: ShaderExportFormat,
    step_expr: &Expr,
    use_julia_seed: bool,
    defaults: &ShaderUniformDefaults,
) -> Result<String, crate::GuiError> {
    crate::math_commons::ast::shader_foundry::emit_fractal_shader(
        to_ast_target(format),
        step_expr,
        use_julia_seed,
        defaults,
    )
    .map_err(crate::GuiError::from)
}

/// Assembles a standalone `.wgsl` or `.glsl` complex domain-coloring fragment shader.
pub fn emit_domain_coloring_shader(
    format: ShaderExportFormat,
    map_expr: &Expr,
    defaults: &ShaderUniformDefaults,
) -> Result<String, crate::GuiError> {
    crate::math_commons::ast::shader_foundry::emit_domain_coloring_shader(
        to_ast_target(format),
        map_expr,
        defaults,
    )
    .map_err(crate::GuiError::from)
}

/// Renders a collapsible live WGSL / GLSL shader preview panel inside a tool's side panel.
pub fn render_shader_preview_section<F>(
    ui: &mut egui::Ui,
    id_salt: &str,
    preview: &mut ShaderPreviewState,
    revision: u64,
    build: F,
) where
    F: FnOnce(ShaderExportFormat) -> Result<String, String>,
{
    ui.separator();
    egui::CollapsingHeader::new("GPU Shader Preview")
        .id_salt(id_salt)
        .default_open(false)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Target:");
                ui.radio_value(&mut preview.format, ShaderExportFormat::Wgsl, "WGSL");
                ui.radio_value(
                    &mut preview.format,
                    ShaderExportFormat::Glsl,
                    "GLSL ES 3.00",
                );
            });
            match preview.get_or_build(revision, build) {
                Ok(code) => {
                    egui::ScrollArea::vertical()
                        .id_salt((id_salt, "scroll"))
                        .max_height(160.0)
                        .show(ui, |ui| {
                            let mut snippet = code.as_str();
                            ui.add(
                                egui::TextEdit::multiline(&mut snippet)
                                    .font(egui::TextStyle::Monospace)
                                    .desired_rows(6)
                                    .desired_width(f32::INFINITY),
                            );
                        });
                }
                Err(err) => {
                    let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
                    ui.colored_label(palette.error, format!("⚠️ {err}"));
                }
            }
        });
}
