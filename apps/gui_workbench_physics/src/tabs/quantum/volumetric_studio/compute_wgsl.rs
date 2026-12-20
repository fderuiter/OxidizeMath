#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
//! Standalone WebGPU `@compute @workgroup_size(4, 4, 4)` and `@fragment` WGSL code generation
//! (delegated to `oxidizemath::physics::volumetric`) plus collapsible `GPU Shader Preview` drawer
//! for [`super::VolumetricFieldStudioTool`].

use super::ast_field::default_custom_ast_param_value;
use super::implicit::default_implicit_param_value;
use super::state::{
    FieldSourceMode, ImplicitClosureMode, QuantumObservableChoice, VolumetricStudioConfig,
    STUDIO_VIEWPORT_EXTENT,
};
use crate::accessibility::AccessibleHoverText;
use crate::app::SemanticPalette;
use crate::math_commons::ast::{parse as parse_expr, parse_equation, CompiledExpr};
use eframe::egui;
use oxidizemath::physics::volumetric::{
    build_volumetric_compute_wgsl as core_build_compute_wgsl,
    build_volumetric_fragment_wgsl as core_build_fragment_wgsl, CustomAst3DComputeSpec,
    ImplicitCadComputeSpec, Quantum3DComputeSpec, Turing3DComputeSpec, VolumetricClosureMode,
    VolumetricComputeSpec, VolumetricFragmentSpec,
};
use std::collections::BTreeMap;

/// Active WGSL stage displayed in the sidebar `GPU Shader Preview` drawer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShaderPreviewKind {
    /// `@compute @workgroup_size(4, 4, 4)` 3D voxel evaluation/PDE kernel.
    #[default]
    ComputeWgsl,
    /// `@fragment` raymarch / volumetric slice shader preview.
    FragmentWgsl,
}

fn collect_params(
    expr_str: &str,
    map: &BTreeMap<String, f64>,
    default_fn: fn(&str) -> f64,
) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    let parsed = parse_equation(expr_str.trim())
        .map(|(_, ast)| ast)
        .or_else(|_| {
            let lhs = expr_str
                .trim()
                .split_once('=')
                .map_or(expr_str.trim(), |(l, _)| l.trim());
            parse_expr(lhs)
        });
    if let Ok(ast) = parsed {
        if let Ok(compiled) = CompiledExpr::compile_with_vars(&ast, &["x", "y", "z", "t"]) {
            for name in compiled.param_names() {
                let val = map.get(name).copied().unwrap_or_else(|| default_fn(name));
                out.push((name.clone(), val));
            }
        }
    }
    out
}

/// Emits a standalone WebGPU `@compute @workgroup_size(4, 4, 4)` WGSL kernel calibrated to `cfg`.
pub fn build_volumetric_compute_wgsl(
    cfg: &VolumetricStudioConfig,
) -> Result<String, crate::GuiError> {
    let spec = match cfg.source {
        FieldSourceMode::TuringMorphogenesis => {
            VolumetricComputeSpec::Turing3D(Turing3DComputeSpec {
                grid_resolution: cfg.grid_resolution,
                dt: cfg.turing_dt,
                du: cfg.turing_du,
                dv: cfg.turing_dv,
                rate_a: cfg.turing_a,
                rate_b: cfg.turing_b,
            })
        }
        FieldSourceMode::QuantumSuperposition => {
            VolumetricComputeSpec::Quantum3D(Quantum3DComputeSpec {
                grid_resolution: cfg.grid_resolution,
                extent: cfg.physical_quantum_extent(),
                probability_density: cfg.observable == QuantumObservableChoice::ProbabilityDensity,
                state_1: [cfg.n1 as i32, cfg.l1 as i32, cfg.m1],
                state_2: [cfg.n2 as i32, cfg.l2 as i32, cfg.m2],
            })
        }
        FieldSourceMode::CustomImplicit => {
            let closure = match cfg.implicit_closure {
                ImplicitClosureMode::HalfSpaceSolid => VolumetricClosureMode::HalfSpaceSolid,
                ImplicitClosureMode::ThickenedWall => VolumetricClosureMode::ThickenedWall,
            };
            VolumetricComputeSpec::ImplicitCad(ImplicitCadComputeSpec {
                expr: &cfg.implicit_expr,
                level: cfg.implicit_level,
                closure,
                wall_thickness: cfg.wall_thickness,
                grid_resolution: cfg.grid_resolution,
                x_bounds: cfg.x_bounds,
                y_bounds: cfg.y_bounds,
                z_bounds: cfg.z_bounds,
                params: collect_params(
                    &cfg.implicit_expr,
                    &cfg.implicit_params,
                    default_implicit_param_value,
                ),
            })
        }
        FieldSourceMode::CustomImplicitAst => {
            VolumetricComputeSpec::CustomAst3D(CustomAst3DComputeSpec {
                expr: &cfg.custom_expr,
                grid_resolution: cfg.grid_resolution,
                viewport_extent: STUDIO_VIEWPORT_EXTENT,
                params: collect_params(
                    &cfg.custom_expr,
                    &cfg.custom_params,
                    default_custom_ast_param_value,
                ),
            })
        }
    };
    core_build_compute_wgsl(&spec).map_err(|e| crate::GuiError::from(e.to_string()))
}

/// Emits a standalone WebGPU `@fragment` volumetric preview WGSL shader calibrated to `cfg`.
pub fn build_volumetric_fragment_wgsl(
    cfg: &VolumetricStudioConfig,
) -> Result<String, crate::GuiError> {
    Ok(core_build_fragment_wgsl(&VolumetricFragmentSpec {
        grid_resolution: cfg.grid_resolution,
        iso_threshold: cfg.iso_threshold,
        viewport_extent: STUDIO_VIEWPORT_EXTENT,
        source_label: cfg.source.label(),
    }))
}

/// Renders the collapsible `GPU Shader Preview` drawer (`Compute WGSL` / `Fragment WGSL` + 6-row snippet).
pub fn draw_gpu_shader_preview_section(
    ui: &mut egui::Ui,
    cfg: &VolumetricStudioConfig,
    preview_kind: &mut ShaderPreviewKind,
) {
    let palette = SemanticPalette::from_visuals(ui.visuals());
    egui::CollapsingHeader::new("GPU Shader Preview")
        .default_open(true)
        .show(ui, |ui| {
            let wgsl_res = match *preview_kind {
                ShaderPreviewKind::ComputeWgsl => build_volumetric_compute_wgsl(cfg),
                ShaderPreviewKind::FragmentWgsl => build_volumetric_fragment_wgsl(cfg),
            };
            ui.horizontal_wrapped(|ui| {
                ui.radio_value(preview_kind, ShaderPreviewKind::ComputeWgsl, "Compute WGSL");
                ui.radio_value(
                    preview_kind,
                    ShaderPreviewKind::FragmentWgsl,
                    "Fragment WGSL",
                );
                if let Ok(ref full_wgsl) = wgsl_res {
                    if ui
                        .add(egui::Button::new("Copy WGSL").min_size(egui::vec2(24.0, 24.0)))
                        .accessible_hover_text("Copy active WGSL shader source to clipboard")
                        .clicked()
                    {
                        ui.ctx().copy_text(full_wgsl.clone());
                    }
                }
            });
            let frame = egui::Frame::new()
                .fill(ui.visuals().extreme_bg_color)
                .stroke(egui::Stroke::new(1.0_f32, palette.graph_edge))
                .corner_radius(egui::CornerRadius::same(4))
                .inner_margin(egui::Margin::symmetric(8, 6));
            frame.show(ui, |ui| match wgsl_res {
                Ok(src) => render_six_line_snippet(ui, &src, &palette),
                Err(err) => {
                    ui.colored_label(palette.warning, err.as_str());
                }
            });
        });
}

fn render_six_line_snippet(ui: &mut egui::Ui, wgsl: &str, palette: &SemanticPalette) {
    let entry_idx = wgsl
        .lines()
        .position(|l| l.starts_with("@compute") || l.starts_with("@fragment"))
        .unwrap_or(0);
    for line in wgsl.lines().skip(entry_idx).take(6) {
        let display_line = if line.chars().count() > 38 {
            let prefix: String = line.chars().take(37).collect();
            format!("{prefix}…")
        } else {
            line.to_string()
        };
        let color = if line.starts_with("@compute") || line.starts_with("@fragment") {
            palette.info
        } else if line.trim_start().starts_with("//") {
            palette.muted_text
        } else {
            ui.visuals().text_color()
        };
        ui.label(
            egui::RichText::new(display_line)
                .monospace()
                .size(10.5)
                .color(color),
        );
    }
}
