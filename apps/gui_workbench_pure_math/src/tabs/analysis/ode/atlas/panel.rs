#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Parameter teleportation and panel hosting for [`super::OdeRegimeCartographer`] on [`OdeSolverTool`].

use super::OdeRegimeCartographer;
use crate::async_sim::atlas::{AtlasTeleportEvent, ParameterAtlasController};
use crate::presets::OdePreset;
use crate::tabs::analysis::ode::OdeSolverTool;
use eframe::egui;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

pub(in crate::tabs::analysis::ode) fn atlas_param_value(tool: &OdeSolverTool, key: &str) -> f64 {
    match key {
        "k" => tool.params.param_k,
        "r" => tool.params.param_r,
        "cap_k" => tool.params.param_cap_k,
        "y0" => tool.params.ic_y0,
        "v0" => tool.params.ic_v0,
        "dt" => tool.params.dt,
        _ => {
            if tool.params.preset == OdePreset::PlanarCustom {
                let (dx, _, vals, len) = tool.custom.planar_bank.snapshot_compiled_and_params(
                    &tool.custom.planar_x_input,
                    &tool.custom.planar_y_input,
                    [
                        tool.params.param_k,
                        tool.params.param_r,
                        tool.params.param_cap_k,
                    ],
                    tool.params.synced_legacy_params,
                );
                if let Some(pos) = super::find_param_slot(dx.param_names(), len, key) {
                    return vals[pos];
                }
                return tool.custom.planar_bank.active_value(key).unwrap_or(1.0);
            }
            if tool.custom.custom_coupled {
                if let Some(pos) = tool
                    .custom
                    .coupled_bank
                    .param_names()
                    .iter()
                    .position(|n| n == key)
                {
                    return tool
                        .custom
                        .coupled_bank
                        .param_slice()
                        .get(pos)
                        .copied()
                        .unwrap_or(1.0);
                }
            }
            tool.custom
                .math_input
                .active_param_value(key)
                .unwrap_or(0.2)
        }
    }
}

fn apply_single_atlas_key(tool: &mut OdeSolverTool, key: &str, val: f64) {
    if tool.params.preset == OdePreset::PlanarCustom
        && !tool
            .custom
            .planar_bank
            .is_synced(&tool.custom.planar_x_input, &tool.custom.planar_y_input)
    {
        tool.custom
            .planar_bank
            .recompile(&tool.custom.planar_x_input, &tool.custom.planar_y_input);
    }
    match key {
        "k" => {
            tool.params.param_k = val;
            tool.custom.math_input.set_param("k", val);
            tool.custom.coupled_bank.set_param("k", val);
            tool.custom.planar_bank.set_param("k", val);
        }
        "c" => {
            if tool.params.preset == OdePreset::HarmonicOscillator && val.abs() > 1e-6 {
                tool.params.preset = OdePreset::Custom;
                tool.custom.custom_coupled = true;
                tool.custom
                    .coupled_bank
                    .set_expressions(&["v".to_string(), "-k * y - c * v".to_string()]);
                tool.custom.coupled_bank.set_param("k", tool.params.param_k);
            }
            tool.custom.coupled_bank.set_param("c", val);
            tool.custom.planar_bank.set_param("c", val);
        }
        "r" => {
            tool.params.param_r = val;
            tool.custom.math_input.set_param("r", val);
            tool.custom.coupled_bank.set_param("r", val);
            tool.custom.planar_bank.set_param("r", val);
        }
        "cap_k" => {
            tool.params.param_cap_k = val;
            tool.custom.math_input.set_param("cap_k", val);
            tool.custom.math_input.set_param("K", val);
            tool.custom.planar_bank.set_param("cap_k", val);
            tool.custom.planar_bank.set_param("K", val);
        }
        "y0" => tool.params.ic_y0 = val,
        "v0" => tool.params.ic_v0 = val,
        "dt" => {
            let min_dt =
                (tool.params.total_time.max(0.1) / crate::presets::MAX_ODE_STEPS as f64).max(1e-4);
            tool.params.dt = val.clamp(min_dt, 1.0);
        }
        _ => {
            tool.custom.coupled_bank.set_param(key, val);
            tool.custom.math_input.set_param(key, val);
            tool.custom.planar_bank.set_param(key, val);
        }
    }
}

/// Teleports active ODE parameters to `ev`, pushing the prior run to `snapshot_manager`.
pub fn apply_atlas_teleport(tool: &mut OdeSolverTool, ev: AtlasTeleportEvent) {
    tool.analysis.pending_sweep_run = None;
    let prev_summary = tool.params.last_param_summary.clone();
    let prev_series = tool.build_current_trace_series();
    tool.snapshot_manager
        .push_history_run(prev_summary, prev_series);
    apply_single_atlas_key(tool, ev.x_key, ev.x_val);
    apply_single_atlas_key(tool, ev.y_key, ev.y_val);
    tool.params.synced_legacy_params = [
        tool.params.param_k,
        tool.params.param_r,
        tool.params.param_cap_k,
    ];
    tool.recalculate();
}

pub(in crate::tabs::analysis::ode) fn atlas_context_signature(
    tool: &OdeSolverTool,
    xk: &str,
    yk: &str,
) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (tool.params.preset as u8).hash(&mut h);
    (tool.params.method as u8).hash(&mut h);
    tool.custom.custom_coupled.hash(&mut h);
    for (k, v) in [
        ("dt", tool.params.dt),
        ("k", tool.params.param_k),
        ("r", tool.params.param_r),
        ("cap_k", tool.params.param_cap_k),
        ("y0", tool.params.ic_y0),
        ("v0", tool.params.ic_v0),
    ] {
        if k != xk && k != yk {
            v.to_bits().hash(&mut h);
        }
    }
    for v in tool.params.matrix_a.iter().flatten() {
        v.to_bits().hash(&mut h);
    }
    if tool.params.preset == OdePreset::PlanarCustom {
        tool.custom.planar_x_input.raw_text.hash(&mut h);
        tool.custom.planar_y_input.raw_text.hash(&mut h);
        for (name, &val) in tool
            .custom
            .planar_bank
            .param_names()
            .iter()
            .zip(tool.custom.planar_bank.param_slice())
        {
            if name != xk && name != yk {
                name.hash(&mut h);
                val.to_bits().hash(&mut h);
            }
        }
    }
    if tool.params.preset == OdePreset::Custom {
        tool.custom.math_input.raw_text.hash(&mut h);
        tool.custom.coupled_bank.raw_text(0).hash(&mut h);
        tool.custom.coupled_bank.raw_text(1).hash(&mut h);
    }
    h.finish()
}

pub(in crate::tabs::analysis::ode) fn render_ode_atlas_panel(
    tool: &mut OdeSolverTool,
    ui: &mut egui::Ui,
    changed: &mut bool,
) {
    if !tool.atlas.is_visible() {
        return;
    }
    ui.add_space(6.0);
    let (xk, yk) = tool.atlas.axis_keys();
    let active_x = atlas_param_value(tool, xk);
    let active_y = atlas_param_value(tool, yk);
    let sig = atlas_context_signature(tool, xk, yk);
    let cartographer_seed = OdeRegimeCartographer::from_tool(tool, (xk, yk));
    let mut atlas = std::mem::replace(&mut tool.atlas, ParameterAtlasController::new(Vec::new()));
    let teleport = atlas.show_panel(ui, "ode", active_x, active_y, sig, |_keys| {
        Arc::new(cartographer_seed)
    });
    tool.atlas = atlas;
    if let Some(ev) = teleport {
        apply_atlas_teleport(tool, ev);
        *changed = true;
    }
}
