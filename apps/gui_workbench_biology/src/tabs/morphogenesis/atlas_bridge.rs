//! Mode-aware atlas context, washout detection, auto-reseed, and teleportation bridge
//! for [`super::MorphogenesisTool`].

use super::atlas::{
    grid_u_variance, is_pattern_forming_regime, MorphogenesisCartographer, MORPHO_ATLAS_AXIS_PAIRS,
    WASHOUT_VARIANCE_THRESHOLD,
};
use super::gray_scott_atlas::{
    is_gray_scott_pattern_viable, is_gray_scott_v_washed_out, GrayScottCartographer,
    GRAY_SCOTT_ATLAS_AXIS_PAIRS,
};
use super::MorphogenesisTool;
use crate::async_sim::atlas::{AtlasTeleportEvent, RegimeCartographer};
use crate::async_sim::{SimCommand, SimWorkerState};
use crate::presets::MorphogenesisKineticsMode;
use oxidizemath::biology::morphogenesis::FusedEulerSolver;
use std::hash::{Hash, Hasher};
use std::sync::atomic::Ordering;
use std::sync::Arc;

#[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
fn effective_reseed_dt(tool: &MorphogenesisTool, d_u: f64, d_v: f64, dt: f64) -> f64 {
    let adv_on = tool
        .advection_state
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .enabled;
    if tool.auto_dt.load(Ordering::Relaxed) && !adv_on {
        FusedEulerSolver::cfl_substeps_2d(dt, 1.0, d_u, d_v, super::runner::MAX_CFL_SUBSTEPS).1
    } else {
        dt
    }
}

pub(super) fn sync_atlas_options_for_mode(
    tool: &mut MorphogenesisTool,
    mode: MorphogenesisKineticsMode,
) {
    let pairs = match mode {
        MorphogenesisKineticsMode::Schnakenberg => MORPHO_ATLAS_AXIS_PAIRS.to_vec(),
        MorphogenesisKineticsMode::GrayScott => GRAY_SCOTT_ATLAS_AXIS_PAIRS.to_vec(),
    };
    tool.atlas.replace_axis_pair_options(pairs);
}

pub(super) fn build_active_morpho_cartographer(
    tool: &MorphogenesisTool,
    keys: (&'static str, &'static str),
) -> Arc<dyn RegimeCartographer> {
    let mode = tool
        .kinetics_state
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .mode;
    let mut theory = tool.theory.clone();
    theory.mode = mode;
    let theory_params =
        oxidizemath::scientific_metadata::theory::TheoryDescribable::theory_parameters(&theory);
    let (a, b, d_u, d_v, dt) = {
        let p = tool.params.read().unwrap_or_else(|e| e.into_inner());
        (p.a, p.b, p.d_u, p.d_v, p.dt)
    };
    match mode {
        MorphogenesisKineticsMode::Schnakenberg => Arc::new(MorphogenesisCartographer::new(
            &theory_params,
            keys,
            a,
            b,
            d_u,
            d_v,
            dt,
        )),
        MorphogenesisKineticsMode::GrayScott => {
            let (f, k) = {
                let ks = tool
                    .kinetics_state
                    .read()
                    .unwrap_or_else(|e| e.into_inner());
                (ks.f, ks.k)
            };
            Arc::new(GrayScottCartographer::new(
                &theory_params,
                keys,
                f,
                k,
                d_u,
                d_v,
                dt,
            ))
        }
    }
}

pub(super) fn non_axis_context_sig(tool: &MorphogenesisTool) -> u64 {
    let (xk, yk) = tool.atlas.axis_keys();
    let p = tool.params.read().unwrap_or_else(|e| e.into_inner());
    let ks = tool
        .kinetics_state
        .read()
        .unwrap_or_else(|e| e.into_inner());
    let mut h = std::collections::hash_map::DefaultHasher::new();
    ks.mode.hash(&mut h);
    for (name, val) in [
        ("a", p.a),
        ("b", p.b),
        ("f", ks.f),
        ("k", ks.k),
        ("d_u", p.d_u),
        ("d_v", p.d_v),
        ("dt", p.dt),
    ] {
        if name != xk && name != yk {
            name.hash(&mut h);
            val.to_bits().hash(&mut h);
        }
    }
    h.finish()
}

pub(super) fn active_axis_values(tool: &MorphogenesisTool) -> (f64, f64) {
    let (xk, yk) = tool.atlas.axis_keys();
    let p = tool.params.read().unwrap_or_else(|e| e.into_inner());
    let ks = tool
        .kinetics_state
        .read()
        .unwrap_or_else(|e| e.into_inner());
    let get = |k: &str| match k {
        "a" => p.a,
        "b" => p.b,
        "f" => ks.f,
        "k" => ks.k,
        "d_u" => p.d_u,
        "d_v" => p.d_v,
        "dt" => p.dt,
        _ => 0.0,
    };
    (get(xk), get(yk))
}

pub(super) fn is_active_grid_washed_out(tool: &MorphogenesisTool) -> bool {
    let mode = tool
        .kinetics_state
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .mode;
    if let Some(sr) = &tool.step_runner {
        return match mode {
            MorphogenesisKineticsMode::Schnakenberg => {
                let v = grid_u_variance(sr.system.u());
                v.is_finite() && v < WASHOUT_VARIANCE_THRESHOLD
            }
            MorphogenesisKineticsMode::GrayScott => is_gray_scott_v_washed_out(sr.system.v()),
        };
    }
    if let Some(snap) = tool.worker.latest_snapshot() {
        let u_slice = snap.structured_data.as_ref().and_then(|d| {
            d.downcast_ref::<super::runner::MorphoSnapshotData>()
                .map(|m| m.u_data.as_slice())
                .or_else(|| d.downcast_ref::<Vec<f64>>().map(Vec::as_slice))
        });
        if let Some(u_data) = u_slice {
            return match mode {
                MorphogenesisKineticsMode::Schnakenberg => {
                    let v = grid_u_variance(u_data);
                    v.is_finite() && v < WASHOUT_VARIANCE_THRESHOLD
                }
                MorphogenesisKineticsMode::GrayScott => is_gray_scott_v_washed_out(u_data),
            };
        }
    }
    false
}

fn reseed_gray_scott_if_washed_out(tool: &mut MorphogenesisTool) -> bool {
    let (f, k) = {
        let ks = tool
            .kinetics_state
            .read()
            .unwrap_or_else(|e| e.into_inner());
        (ks.f, ks.k)
    };
    let (d_u, d_v, dt) = {
        let p = tool.params.read().unwrap_or_else(|e| e.into_inner());
        (p.d_u, p.d_v, p.dt)
    };
    let eff_dt = effective_reseed_dt(tool, d_u, d_v, dt);
    if !is_gray_scott_pattern_viable(f, k, d_u, d_v, eff_dt) || !is_active_grid_washed_out(tool) {
        return false;
    }
    if let Some(sr) = &mut tool.step_runner {
        sr.system.kinetics.mode = MorphogenesisKineticsMode::GrayScott;
        sr.system.kinetics.f = f;
        sr.system.kinetics.k = k;
        sr.system.diffusion_coeffs = [d_u, d_v];
        MorphogenesisTool::initialize_adapter_system(&mut sr.system, tool.width, tool.height);
        sr.enforce_mask_concentrations();
    }
    let _ = tool
        .worker
        .send_command(SimCommand::Custom("reinit".to_string()));
    tool.dirty = true;
    true
}

pub(super) fn reseed_if_washed_out_entering_pattern(tool: &mut MorphogenesisTool) -> bool {
    if tool.is_forked() {
        return false;
    }
    let mode = tool
        .kinetics_state
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .mode;
    if mode == MorphogenesisKineticsMode::GrayScott {
        return reseed_gray_scott_if_washed_out(tool);
    }
    let (a, b, d_u, d_v, dt) = {
        let p = tool.params.read().unwrap_or_else(|e| e.into_inner());
        (p.a, p.b, p.d_u, p.d_v, p.dt)
    };
    let eff_dt = effective_reseed_dt(tool, d_u, d_v, dt);
    if !is_pattern_forming_regime(a, b, d_u, d_v, eff_dt) || !is_active_grid_washed_out(tool) {
        return false;
    }
    if let Some(sr) = &mut tool.step_runner {
        sr.system.kinetics.mode = MorphogenesisKineticsMode::Schnakenberg;
        sr.system.kinetics.a = a;
        sr.system.kinetics.b = b;
        sr.system.kinetics.spatial.a = a;
        sr.system.kinetics.spatial.b = b;
        sr.system.diffusion_coeffs = [d_u, d_v];
        MorphogenesisTool::initialize_adapter_system(&mut sr.system, tool.width, tool.height);
        sr.enforce_mask_concentrations();
    }
    let _ = tool
        .worker
        .send_command(SimCommand::Custom("reinit".to_string()));
    tool.dirty = true;
    true
}

fn apply_gray_scott_teleport(
    tool: &mut MorphogenesisTool,
    ev: AtlasTeleportEvent,
    was_faulted: bool,
) {
    tool.theory.mode = MorphogenesisKineticsMode::GrayScott;
    {
        let mut ks = tool
            .kinetics_state
            .write()
            .unwrap_or_else(|e| e.into_inner());
        ks.mode = MorphogenesisKineticsMode::GrayScott;
        for (key, val) in [(ev.x_key, ev.x_val), (ev.y_key, ev.y_val)] {
            match key {
                "f" => ks.f = val.clamp(0.0, 0.12),
                "k" => ks.k = val.clamp(0.0, 0.12),
                _ => {}
            }
        }
    }
    {
        let mut p = tool.params.write().unwrap_or_else(|e| e.into_inner());
        for (key, val) in [(ev.x_key, ev.x_val), (ev.y_key, ev.y_val)] {
            match key {
                "d_u" => p.d_u = val.clamp(0.01, 1.0),
                "d_v" => p.d_v = val.clamp(0.005, 1.0),
                "dt" => p.dt = val.clamp(1e-4, 2.0),
                _ => {}
            }
        }
        if was_faulted
            && ev.x_key != "dt"
            && ev.y_key != "dt"
            && 8.0 * p.d_u.max(p.d_v) * p.dt >= 1.95
        {
            p.dt = (0.2 / p.d_u.max(p.d_v).max(1e-6)).clamp(1e-4, 1.5);
        }
    }
    if was_faulted {
        tool.reset_system();
        return;
    }
    let _ = reseed_if_washed_out_entering_pattern(tool);
    tool.dirty = true;
}

pub(super) fn apply_atlas_teleport(tool: &mut MorphogenesisTool, ev: AtlasTeleportEvent) {
    let was_faulted = tool.worker.state() == SimWorkerState::Faulted;
    let is_gray_scott = tool
        .kinetics_state
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .mode
        == MorphogenesisKineticsMode::GrayScott
        || matches!(ev.x_key, "f" | "k")
        || matches!(ev.y_key, "f" | "k");
    if is_gray_scott {
        apply_gray_scott_teleport(tool, ev, was_faulted);
        return;
    }
    tool.theory.mode = MorphogenesisKineticsMode::Schnakenberg;
    tool.kinetics_state
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .mode = MorphogenesisKineticsMode::Schnakenberg;
    {
        let mut p = tool.params.write().unwrap_or_else(|e| e.into_inner());
        for (key, val) in [(ev.x_key, ev.x_val), (ev.y_key, ev.y_val)] {
            match key {
                "a" => p.a = val,
                "b" => p.b = val,
                "d_u" => p.d_u = val,
                "d_v" => p.d_v = val,
                "dt" => p.dt = val,
                _ => {}
            }
        }
        if was_faulted
            && ev.x_key != "dt"
            && ev.y_key != "dt"
            && 4.0 * p.d_u.max(p.d_v) * p.dt >= 1.0
        {
            p.dt = (0.2 / p.d_u.max(p.d_v).max(1e-6)).clamp(1e-4, 0.1);
        }
    }
    if was_faulted {
        tool.reset_system();
        return;
    }
    let _ = reseed_if_washed_out_entering_pattern(tool);
    tool.dirty = true;
}
