//! Synchronous stepping and `WorkspaceBus` / `PanePipelineDag` 3D landmark publishing.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{
    AttractorMode, AttractorPlotter, AttractorRunner, CompiledFlowJob, SolverExecutionState,
    ATTRACTOR_RING_CAPACITY, MAX_SIMULATION_SPEED,
};
use crate::app::bus::{publish_pane_landmarks, SharedPointCloud3D, WorkspaceBus};
use crate::handoffs::MAX_CHAOS_LANDMARKS;
use eframe::egui;
use oxidizemath::pure_math::statistics::tda::{farthest_point_landmarks, Point3D};

/// Cached landmark frame for throttling farthest-point subsampling when publishing to `PanePipelineDag`.
#[derive(Default, Clone)]
pub(crate) struct AttractorBusCache {
    key: Option<(u64, usize)>,
    payload: Option<SharedPointCloud3D>,
}

fn check_in_thread_pre_tick(tool: &mut AttractorPlotter, cap: usize) -> bool {
    let current_vec = tool.system.state.vec;
    let shadow_ok =
        !tool.twin_cfg.enabled || super::twin::is_vec_finite(tool.twin_state.shadow_vec);
    if !super::twin::is_vec_finite(current_vec) || !shadow_ok {
        tool.execution_state = SolverExecutionState::Diverged {
            invalid_vec: if shadow_ok {
                current_vec
            } else {
                tool.twin_state.shadow_vec
            },
            diverged_at_step: tool.step_count,
        };
        return false;
    }
    if let Some(ref mut twin) = tool.twin {
        if !twin.step_branch_a(tool.dt, cap) {
            tool.execution_state = SolverExecutionState::Diverged {
                invalid_vec: twin.system_a.state.vec,
                diverged_at_step: tool.step_count,
            };
            return false;
        }
    }
    true
}

fn step_single_tick(
    tool: &mut AttractorPlotter,
    cap: usize,
    custom_job: Option<&CompiledFlowJob>,
) -> bool {
    if !check_in_thread_pre_tick(tool, cap) {
        return false;
    }
    let current_vec = tool.system.state.vec;
    let lorenz = [tool.system.sigma, tool.system.rho, tool.system.beta];
    let (vec, next_shadow) = if tool.twin_cfg.enabled {
        super::twin::step_twin_pair(
            tool.mode,
            lorenz,
            tool.dt,
            custom_job,
            current_vec,
            tool.twin_state.shadow_vec,
        )
    } else {
        let next_p = super::twin::step_flow_vec(
            tool.mode,
            lorenz[0],
            lorenz[1],
            lorenz[2],
            tool.dt,
            custom_job,
            current_vec,
        );
        (next_p, tool.twin_state.shadow_vec)
    };
    tool.system.state.vec = vec;
    tool.step_count += 1;

    let shadow_ok = !tool.twin_cfg.enabled || super::twin::is_vec_finite(next_shadow);
    if !(super::twin::is_vec_finite(vec) && shadow_ok) {
        tool.execution_state = SolverExecutionState::Diverged {
            invalid_vec: if shadow_ok { vec } else { next_shadow },
            diverged_at_step: tool.step_count,
        };
        return false;
    }
    if tool.history.len() >= cap {
        tool.history.pop_front();
    }
    tool.history.push_back(vec);
    tool.twin_state.enabled = tool.twin_cfg.enabled;
    tool.twin_state
        .record_step(tool.step_count, tool.dt, cap, vec, next_shadow);
    if let Some(ref mut twin) = tool.twin {
        twin.observe_lockstep(tool.step_count, tool.dt, vec);
    }
    true
}

pub(super) fn advance_step_simulation(tool: &mut AttractorPlotter) {
    if tool.diverged() {
        return;
    }
    if tool.execution_state == SolverExecutionState::Ready {
        tool.execution_state = SolverExecutionState::Running;
    }
    let cap = tool.max_points.clamp(1, ATTRACTOR_RING_CAPACITY);
    let custom_job =
        (tool.mode == AttractorMode::Custom).then(|| CompiledFlowJob::from_bank(&tool.flow_bank));
    for _ in 0..tool.simulation_speed.clamp(1, MAX_SIMULATION_SPEED) {
        if !step_single_tick(tool, cap, custom_job.as_ref()) {
            break;
        }
    }
    tool.sync_local_branch_engine();
}

pub(super) fn publish_bus_landmarks(tool: &mut AttractorPlotter, ctx: &egui::Context) {
    if tool.diverged() || !tool.is_finite_state() {
        return;
    }
    let cfg_hash = tool.flow_config_hash();
    let step_bucket = tool.step_count / 12;
    let key = (cfg_hash, step_bucket);
    if tool.bus_cache.key != Some(key) {
        let traj = tool.collect_or_seed_trajectory(900);
        let pts: Vec<Point3D> = traj
            .into_iter()
            .map(|v| Point3D::new(v.x, v.y, v.z))
            .collect();
        if let Ok(landmarks) = farthest_point_landmarks(&pts, MAX_CHAOS_LANDMARKS) {
            let handoff = crate::handoffs::ChaosLandmarkHandoff {
                points: landmarks,
                sigma: tool.system.sigma,
                rho: tool.system.rho,
                beta: tool.system.beta,
                dt: tool.dt,
            };
            let rev = cfg_hash.wrapping_add((step_bucket as u64).wrapping_mul(0x9E37_79B9));
            tool.bus_cache.payload = Some(handoff.to_bus_payload(rev.max(1)));
            tool.bus_cache.key = Some(key);
        }
    }
    if let Some(ref payload) = tool.bus_cache.payload {
        publish_pane_landmarks(ctx, payload.clone());
    }
}

pub(crate) fn bind_sim_bus(tool: &AttractorPlotter, ctx: &egui::Context) {
    let bus = WorkspaceBus::from_context_or_insert(ctx);
    let mut guard = tool.params.write().unwrap_or_else(|e| e.into_inner());
    let needs_update = match &guard.sim_bus {
        Some(existing) => !existing.ptr_eq(&bus),
        None => true,
    };
    if needs_update {
        guard.sim_bus = Some(bus);
    }
}

impl AttractorRunner {
    pub(super) fn publish_live_landmarks(&self, dt: f64) {
        let sim_bus = self
            .params
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .sim_bus
            .clone();
        let Some(bus) = sim_bus else {
            return;
        };
        let pts: Vec<Point3D> = self
            .history
            .iter()
            .map(|v| Point3D::new(v.x, v.y, v.z))
            .collect();
        if let Ok(landmarks) = farthest_point_landmarks(&pts, MAX_CHAOS_LANDMARKS) {
            let raw_pts = landmarks.into_iter().map(|p| [p.x, p.y, p.z]).collect();
            let _ = bus.publish_point_cloud_3d(
                raw_pts,
                self.system.sigma,
                self.system.rho,
                self.system.beta,
                dt,
            );
        }
    }
}
