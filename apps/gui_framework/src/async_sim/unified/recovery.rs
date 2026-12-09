#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use super::persistence::build_formula_bar;
use super::{UnifiedModel, UnifiedSimTool};
use crate::async_sim::SimCommand;
use eframe::egui;
use oxidizemath::scientific_metadata::theory::ParameterConstraint;
use std::collections::HashMap;

/// Stabilizes a `UnifiedModel` parameter map for `RecoveryAction::AutoScaleStepSize`.
///
/// Halves `"dt"` when present (floored at its constraint minimum or `1e-4`). When `"dt"` is
/// absent, raises `"viscosity"` within its `ParameterConstraint` range (moving BGK relaxation
/// time $\tau = 3\nu + 0.5$ away from the $\tau = 0.5$ singularity) or reduces `"inlet_velocity"`
/// within its `ParameterConstraint` range. Returns `true` only if a parameter was modified.
pub(super) fn stabilize_auto_scale_params(
    params: &mut HashMap<String, f64>,
    metadata: &[(String, ParameterConstraint)],
) -> bool {
    let constraint = |name: &str| metadata.iter().find(|(k, _)| k == name).map(|(_, c)| c);
    if let Some(dt) = params.get_mut("dt") {
        let floor = constraint("dt").map_or(1e-4, |c| c.min.max(1e-6));
        let next = if dt.is_finite() && *dt > floor {
            (*dt * 0.5).max(floor)
        } else if !dt.is_finite() || *dt <= 0.0 {
            floor
        } else {
            return false;
        };
        *dt = next;
        return true;
    }
    if let (Some(visc), Some(c)) = (params.get_mut("viscosity"), constraint("viscosity")) {
        let step = c.step.max(1e-6);
        let next = if !visc.is_finite() || *visc < c.min {
            (c.min * 2.0).max(c.min + step).clamp(c.min, c.max)
        } else {
            (*visc * 2.0).max(*visc + step).clamp(c.min, c.max)
        };
        if !visc.is_finite() || next > *visc + 1e-12 {
            *visc = next;
            return true;
        }
    }
    if let (Some(vel), Some(c)) = (
        params.get_mut("inlet_velocity"),
        constraint("inlet_velocity"),
    ) {
        let step = c.step.max(1e-6);
        let next = if !vel.is_finite() || *vel > c.max {
            (c.max * 0.5).clamp(c.min, c.max)
        } else {
            (*vel * 0.5).min(*vel - step).clamp(c.min, c.max)
        };
        if !vel.is_finite() || next < *vel - 1e-12 {
            *vel = next;
            return true;
        }
    }
    false
}

impl<M: UnifiedModel> UnifiedSimTool<M> {
    pub(super) fn handle_recovery_action(
        &mut self,
        action: crate::framework::recovery::RecoveryAction,
        ctx: Option<&egui::Context>,
    ) -> bool {
        use crate::framework::recovery::RecoveryAction;
        match action {
            RecoveryAction::AutoScaleStepSize => {
                let adjusted = {
                    let mut p = self.params.write().unwrap_or_else(|e| e.into_inner());
                    stabilize_auto_scale_params(&mut p, &self.param_metadata)
                };
                if adjusted {
                    self.reset_simulation(ctx);
                }
                adjusted
            }
            RecoveryAction::ClampParameters => {
                let mut p = self.params.write().unwrap_or_else(|e| e.into_inner());
                for (name, c) in &self.param_metadata {
                    if let Some(v) = p.get_mut(name) {
                        *v = if !v.is_finite() {
                            M::parameter_choices(name)
                                .first()
                                .map_or((c.min + c.max) / 2.0, |&(_, choice)| choice)
                        } else {
                            v.clamp(c.min, c.max)
                        };
                    }
                }
                drop(p);
                self.reset_simulation(ctx);
                true
            }
            RecoveryAction::ResetParameters => {
                let mut p = self.params.write().unwrap_or_else(|e| e.into_inner());
                for (name, c) in &self.param_metadata {
                    let d = match name.as_str() {
                        "viscosity" => 0.02,
                        "dt" => 0.05,
                        "potential_type" => 0.0,
                        _ => M::parameter_choices(name)
                            .first()
                            .map_or((c.min + c.max) / 2.0, |&(_, choice)| choice),
                    };
                    p.insert(name.clone(), d);
                }
                let reset_params = p.clone();
                drop(p);
                *self.obstacle_rle.write().unwrap_or_else(|e| e.into_inner()) = None;
                self.local_obstacles = M::default_obstacle_mask(&reset_params);
                if let Some(spec) = M::formula_spec() {
                    self.custom_formula_enabled = false;
                    self.formula_bar = Some(build_formula_bar(&spec));
                    self.publish_formula_update();
                }
                self.reset_simulation(ctx);
                let _ = self.controller.send_command(SimCommand::Start);
                true
            }
        }
    }
}
