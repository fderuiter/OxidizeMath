//! ODE model definitions and compiled planar/coupled evaluation helpers.

pub use super::custom_spec::{default_coupled_ode_bank, CustomOdeSpec};

use super::OdeSolverTool;
use crate::math_commons::ast::{CompiledExpr, Instruction};
use crate::presets::OdePreset;
use oxidizemath::pure_math::analysis::ode::{
    ArrayState, Euler, GaussLegendre4, Heun, ImplicitMidpoint, IntegrationMethod, OdeSystem,
    RungeKutta4, Solver,
};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

pub(super) struct CustomOdeContext<'a>(pub(super) Option<&'a CustomOdeSpec>);

impl Hash for CustomOdeContext<'_> {
    #[oxidizemath::verified_engine::verified]
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self.0 {
            None => 0_u8.hash(state),
            Some(CustomOdeSpec::Scalar { expr, .. }) => {
                1_u8.hash(state);
                hash_compiled_expr(expr, state);
            }
            Some(CustomOdeSpec::Coupled { dy, dv, .. }) => {
                2_u8.hash(state);
                hash_compiled_expr(dy, state);
                hash_compiled_expr(dv, state);
            }
        }
    }
}

fn hash_compiled_expr<H: Hasher>(compiled: &CompiledExpr, state: &mut H) {
    compiled.axis_count().hash(state);
    compiled.var_names().hash(state);
    compiled.instructions().len().hash(state);
    for &inst in compiled.instructions() {
        hash_instruction(inst, state);
    }
}

fn hash_instruction<H: Hasher>(inst: Instruction, state: &mut H) {
    match inst {
        Instruction::PushConst(n) => {
            1_u8.hash(state);
            crate::sensitivity::canonical_f64_bits(n).hash(state);
        }
        Instruction::PushImagUnit => 2_u8.hash(state),
        Instruction::LoadVar(slot) => (3_u8, slot).hash(state),
        Instruction::Unary(op) => (4_u8, op).hash(state),
        Instruction::Binary(op) => (5_u8, op).hash(state),
        Instruction::Call(func) => (6_u8, func).hash(state),
        Instruction::TeeLocal(slot) => (7_u8, slot).hash(state),
        Instruction::LoadLocal(slot) => (8_u8, slot).hash(state),
    }
}

impl OdeSolverTool {
    /// Evaluates the instantaneous 2D right-hand side `[dx/dt, dy/dt]` at `(t, x, y)`.
    #[must_use]
    pub fn eval_planar_rhs_at(
        &self,
        t: f64,
        x: f64,
        y: f64,
        custom_spec: Option<&CustomOdeSpec>,
    ) -> [f64; 2] {
        match self.params.preset {
            OdePreset::HarmonicOscillator => [y, -self.params.param_k * x],
            OdePreset::LinearSystem2D => [
                self.params.matrix_a[0][0] * x + self.params.matrix_a[0][1] * y,
                self.params.matrix_a[1][0] * x + self.params.matrix_a[1][1] * y,
            ],
            OdePreset::PlanarCustom => {
                if let Some(CustomOdeSpec::Coupled {
                    dy,
                    dv,
                    params,
                    param_len,
                }) = custom_spec
                {
                    let p = &params[..*param_len];
                    [dy.eval_3d(t, x, y, p), dv.eval_3d(t, x, y, p)]
                } else {
                    let spec = self.custom.planar_bank.to_coupled_spec(
                        &self.custom.planar_x_input,
                        &self.custom.planar_y_input,
                        [
                            self.params.param_k,
                            self.params.param_r,
                            self.params.param_cap_k,
                        ],
                        self.params.synced_legacy_params,
                    );
                    self.eval_planar_rhs_at(t, x, y, Some(&spec))
                }
            }
            OdePreset::Custom if self.custom.custom_coupled => {
                if let Some(CustomOdeSpec::Coupled {
                    dy,
                    dv,
                    params,
                    param_len,
                }) = custom_spec
                {
                    let p = &params[..*param_len];
                    [dy.eval_3d(t, x, y, p), dv.eval_3d(t, x, y, p)]
                } else {
                    let compiled = self.custom.coupled_bank.active_compiled();
                    let p = self.custom.coupled_bank.param_slice();
                    match (compiled.first(), compiled.get(1)) {
                        (Some(dy), Some(dv)) => [dy.eval_3d(t, x, y, p), dv.eval_3d(t, x, y, p)],
                        _ => [f64::NAN, f64::NAN],
                    }
                }
            }
            OdePreset::Exponential | OdePreset::LogisticGrowth | OdePreset::Custom => [0.0, 0.0],
        }
    }
}

#[derive(Clone, Copy, Debug)]
/// `ExponentialOde` (a struct).
pub struct ExponentialOde {
    /// `k` (a struct field).
    pub k: f64,
}

impl OdeSystem<ArrayState<1>> for ExponentialOde {
    fn derivative(&self, _t: f64, state: &ArrayState<1>) -> ArrayState<1> {
        ArrayState([self.k * state.0[0]])
    }
    fn derivative_in_place(&self, _t: f64, state: &ArrayState<1>, out: &mut ArrayState<1>) {
        out.0[0] = self.k * state.0[0];
    }
}

#[derive(Clone, Copy, Debug)]
/// `HarmonicOscillatorOde` (a struct).
pub struct HarmonicOscillatorOde {
    /// `k` (a struct field).
    pub k: f64,
}

impl OdeSystem<ArrayState<2>> for HarmonicOscillatorOde {
    fn derivative(&self, _t: f64, state: &ArrayState<2>) -> ArrayState<2> {
        ArrayState([state.0[1], -self.k * state.0[0]])
    }
    fn derivative_in_place(&self, _t: f64, state: &ArrayState<2>, out: &mut ArrayState<2>) {
        out.0[0] = state.0[1];
        out.0[1] = -self.k * state.0[0];
    }
}

#[derive(Clone, Copy, Debug)]
/// `LogisticGrowthOde` (a struct).
pub struct LogisticGrowthOde {
    /// `r` (a struct field).
    pub r: f64,
    /// `cap_k` (a struct field).
    pub cap_k: f64,
}

impl OdeSystem<ArrayState<1>> for LogisticGrowthOde {
    fn derivative(&self, _t: f64, state: &ArrayState<1>) -> ArrayState<1> {
        let y = state.0[0];
        ArrayState([self.r * y * (1.0 - y / self.cap_k)])
    }
    fn derivative_in_place(&self, _t: f64, state: &ArrayState<1>, out: &mut ArrayState<1>) {
        let y = state.0[0];
        out.0[0] = self.r * y * (1.0 - y / self.cap_k);
    }
}

#[derive(Clone, Copy, Debug)]
/// `Linear2DOde` (a struct).
pub struct Linear2DOde {
    /// `matrix_a` (a struct field).
    pub matrix_a: [[f64; 2]; 2],
}

impl OdeSystem<ArrayState<2>> for Linear2DOde {
    fn derivative(&self, _t: f64, state: &ArrayState<2>) -> ArrayState<2> {
        let [x, y] = state.0;
        ArrayState([
            self.matrix_a[0][0] * x + self.matrix_a[0][1] * y,
            self.matrix_a[1][0] * x + self.matrix_a[1][1] * y,
        ])
    }
    fn derivative_in_place(&self, _t: f64, state: &ArrayState<2>, out: &mut ArrayState<2>) {
        let [x, y] = state.0;
        out.0[0] = self.matrix_a[0][0] * x + self.matrix_a[0][1] * y;
        out.0[1] = self.matrix_a[1][0] * x + self.matrix_a[1][1] * y;
    }
}

#[cfg(test)]
pub(crate) fn eval_ode_final_state(
    preset: OdePreset,
    method: IntegrationMethod,
    dt: f64,
    total_time: f64,
    p_map: &HashMap<String, f64>,
    custom_spec: Option<&CustomOdeSpec>,
) -> f64 {
    let spec = super::comparison::OdeSimSpec {
        preset,
        method,
        dt,
        total_time,
        param_k: p_map.get("k").copied().unwrap_or(1.0),
        param_r: p_map.get("r").copied().unwrap_or(1.0),
        param_cap_k: p_map
            .get("cap_k")
            .or_else(|| p_map.get("K"))
            .copied()
            .unwrap_or(10.0),
        ic_y0: p_map.get("y0").copied().unwrap_or(1.0),
        ic_v0: p_map.get("v0").copied().unwrap_or(0.0),
        matrix_a: super::poincare_map::DEFAULT_MATRIX_A,
        custom_spec,
    };
    eval_ode_final_state_planar(&spec, p_map)
}

/// `eval_ode_final_state_planar` (a function).
pub fn eval_ode_final_state_planar(
    spec: &super::comparison::OdeSimSpec<'_>,
    p_map: &HashMap<String, f64>,
) -> f64 {
    let Some((steps, eff_dt)) =
        spec.budgeted_steps_and_dt(super::budget::MAX_ODE_SYNC_INSTRUCTIONS)
    else {
        return f64::NAN;
    };
    let y0 = p_map.get("y0").copied().unwrap_or(spec.ic_y0);
    let v0 = p_map.get("v0").copied().unwrap_or(spec.ic_v0);
    let k = p_map.get("k").copied().unwrap_or(spec.param_k);
    let r = p_map.get("r").copied().unwrap_or(spec.param_r);
    let cap_k = p_map
        .get("cap_k")
        .or_else(|| p_map.get("K"))
        .copied()
        .unwrap_or(spec.param_cap_k);

    match spec.preset {
        OdePreset::Exponential => step_final(
            ArrayState([y0]),
            &ExponentialOde { k },
            spec.method,
            eff_dt,
            steps,
        ),
        OdePreset::HarmonicOscillator => step_final(
            ArrayState([y0, v0]),
            &HarmonicOscillatorOde { k },
            spec.method,
            eff_dt,
            steps,
        ),
        OdePreset::LogisticGrowth => step_final(
            ArrayState([y0]),
            &LogisticGrowthOde { r, cap_k },
            spec.method,
            eff_dt,
            steps,
        ),
        OdePreset::LinearSystem2D => {
            let dyn_sys = Linear2DOde {
                matrix_a: [
                    [
                        p_map.get("a11").copied().unwrap_or(spec.matrix_a[0][0]),
                        p_map.get("a12").copied().unwrap_or(spec.matrix_a[0][1]),
                    ],
                    [
                        p_map.get("a21").copied().unwrap_or(spec.matrix_a[1][0]),
                        p_map.get("a22").copied().unwrap_or(spec.matrix_a[1][1]),
                    ],
                ],
            };
            step_final(ArrayState([y0, v0]), &dyn_sys, spec.method, eff_dt, steps)
        }
        OdePreset::PlanarCustom | OdePreset::Custom => {
            eval_custom_spec_final([y0, v0], spec, p_map, eff_dt, steps)
        }
    }
}

fn eval_custom_spec_final(
    ic: [f64; 2],
    spec: &super::comparison::OdeSimSpec<'_>,
    p_map: &HashMap<String, f64>,
    dt: f64,
    steps: usize,
) -> f64 {
    let Some(cspec) = spec.custom_spec else {
        return f64::NAN;
    };
    let dynamics = cspec.with_param_overrides(p_map);
    if dynamics.is_coupled() {
        step_final(ArrayState(ic), &dynamics, spec.method, dt, steps)
    } else {
        step_final(ArrayState([ic[0]]), &dynamics, spec.method, dt, steps)
    }
}

fn step_single_solver<const N: usize, D, S>(
    mut state: ArrayState<N>,
    dyn_sys: &D,
    mut solver: S,
    dt: f64,
    steps: usize,
) -> f64
where
    D: OdeSystem<ArrayState<N>>,
    S: Solver<ArrayState<N>>,
{
    for i in 0..steps {
        solver.step(dyn_sys, i as f64 * dt, &mut state, dt);
    }
    state.0[0]
}

fn step_final<const N: usize, D: OdeSystem<ArrayState<N>>>(
    state: ArrayState<N>,
    dyn_sys: &D,
    method: IntegrationMethod,
    dt: f64,
    steps: usize,
) -> f64 {
    match method {
        IntegrationMethod::RungeKutta4 => {
            step_single_solver(state, dyn_sys, RungeKutta4::new(&state), dt, steps)
        }
        IntegrationMethod::Euler => {
            step_single_solver(state, dyn_sys, Euler::new(&state), dt, steps)
        }
        IntegrationMethod::Heun => step_single_solver(state, dyn_sys, Heun::new(&state), dt, steps),
        IntegrationMethod::ImplicitMidpoint => {
            step_single_solver(state, dyn_sys, ImplicitMidpoint::new(&state), dt, steps)
        }
        IntegrationMethod::GaussLegendre4 => {
            step_single_solver(state, dyn_sys, GaussLegendre4::new(&state), dt, steps)
        }
    }
}

impl OdeSolverTool {
    pub(crate) fn compute_active_baseline_hash(&self, custom_spec: Option<&CustomOdeSpec>) -> u64 {
        use crate::sensitivity::canonical_f64_bits;

        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (self.params.preset as u8, self.params.method as u8).hash(&mut hasher);
        for val in [
            self.params.dt,
            self.params.total_time,
            self.params.param_k,
            self.params.param_r,
            self.params.param_cap_k,
            self.params.ic_y0,
            self.params.ic_v0,
        ] {
            canonical_f64_bits(val).hash(&mut hasher);
        }
        for val in self.params.matrix_a.iter().flatten() {
            canonical_f64_bits(*val).hash(&mut hasher);
        }
        if self.params.preset == OdePreset::PlanarCustom {
            self.custom.planar_x_input.raw_text.hash(&mut hasher);
            self.custom.planar_y_input.raw_text.hash(&mut hasher);
        }
        if let Some(spec) = custom_spec {
            1_u8.hash(&mut hasher);
            spec.hash_with_params(&mut hasher);
        } else {
            0_u8.hash(&mut hasher);
        }
        hasher.finish()
    }

    fn reusable_baseline_final_y(
        &self,
        primary_dt: f64,
        custom_spec: Option<&CustomOdeSpec>,
        param_refs: &[(&str, f64)],
    ) -> Option<f64> {
        if self.analysis.diverged || self.has_custom_input_error() {
            return None;
        }
        let steps = crate::presets::checked_ode_step_count(primary_dt, self.params.total_time)?;
        if self.y_series.len() != steps + 1
            || (self.has_second_state() && self.v_series.len() != steps + 1)
        {
            return None;
        }
        if self.display.active_baseline_hash != Some(self.compute_active_baseline_hash(custom_spec))
        {
            return None;
        }
        if matches!(
            self.params.preset,
            OdePreset::Custom | OdePreset::PlanarCustom
        ) && !custom_spec.is_some_and(|spec| spec.matches_baseline_params(param_refs))
        {
            return None;
        }
        self.y_series.last().copied().filter(|v| v.is_finite())
    }

    pub(super) fn run_sensitivity_analysis(&mut self, defer_gesture: bool) {
        if defer_gesture {
            self.analysis.sensitivity_engine.defer_for_gesture();
            return;
        }
        crate::tabs::analysis::ode::custom_spec::sync_custom_params(self);

        use crate::sensitivity::canonical_f64_bits;

        let dynamic_params = crate::tabs::analysis::ode::ui::collect_sensitivity_params(self);
        let param_refs: Vec<(&str, f64)> = dynamic_params
            .iter()
            .map(|(k, v)| (k.as_str(), *v))
            .collect();

        let primary_dt = self.analysis.budget_state.effective_dt.max(self.params.dt);
        let (sens_dt, inst_per_eval) =
            crate::tabs::analysis::ode::budget::prepare_sensitivity_budget(self, param_refs.len());

        let custom_spec = self.build_custom_ode_spec();
        let baseline_hint = ((sens_dt - primary_dt).abs() <= 1e-15)
            .then(|| self.reusable_baseline_final_y(primary_dt, custom_spec.as_ref(), &param_refs))
            .flatten();
        let base_spec = super::comparison::OdeSimSpec {
            preset: self.params.preset,
            method: self.params.method,
            dt: sens_dt,
            total_time: self.params.total_time,
            param_k: self.params.param_k,
            param_r: self.params.param_r,
            param_cap_k: self.params.param_cap_k,
            ic_y0: self.params.ic_y0,
            ic_v0: self.params.ic_v0,
            matrix_a: self.params.matrix_a,
            custom_spec: custom_spec.as_ref(),
        };
        let custom_ctx = matches!(
            self.params.preset,
            OdePreset::Custom | OdePreset::PlanarCustom
        )
        .then_some(CustomOdeContext(custom_spec.as_ref()));
        let context = (
            base_spec.preset as u8,
            base_spec.method as u8,
            canonical_f64_bits(base_spec.dt),
            canonical_f64_bits(base_spec.total_time),
            custom_ctx,
        );

        self.analysis
            .sensitivity_engine
            .compute_budgeted_with_baseline(
                &param_refs,
                &context,
                baseline_hint,
                inst_per_eval,
                |p_map| eval_ode_final_state_planar(&base_spec, p_map),
            );
    }
}
