#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Parameter sensitivity and perturbation analysis panel module.
//!
//! Provides central finite difference perturbation analysis (+/- 1% delta)
//! and normalized sensitivity elasticity metrics for active parameters.

use eframe::egui;
pub use oxidizemath::engine_opt::sensitivity::{
    canonical_f64_bits, MAX_SENSITIVITY_SYNC_INSTRUCTIONS, MIN_SENSITIVITY_STEPS,
};
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

fn hash_context<C: Hash>(context: &C) -> u64 {
    let mut hasher = DefaultHasher::new();
    context.hash(&mut hasher);
    hasher.finish()
}

fn set_map_value(map: &mut HashMap<String, f64>, key: &str, value: f64) {
    if let Some(slot) = map.get_mut(key) {
        *slot = value;
    } else {
        map.insert(key.to_string(), value);
    }
}

/// Quantitative sensitivity metrics for a single input parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct SensitivityMetric {
    /// Parameter identifier name.
    pub param_name: String,
    /// Baseline value of parameter.
    pub baseline_value: f64,
    /// Approximated partial derivative dY/dP using central finite differences.
    pub partial_derivative: f64,
    /// Normalized sensitivity index (elasticity = |(dY/dP) * (P / Y)|).
    pub elasticity: f64,
    /// Flag indicating if elasticity exceeds the high-sensitivity threshold (> 2.0).
    pub is_high_sensitivity: bool,
}

/// Returns `true` when parameters are mid-gesture (pointer held down or local `AnimatedSlider` sweep active),
/// matching continuous-edit coalescing in `WorkspaceSessionManager` while scoping sweeps to the current pass/pane.
#[must_use]
pub fn is_transient_parameter_gesture(ctx: &egui::Context, sweep_active: bool) -> bool {
    sweep_active || ctx.input(|i| i.pointer.any_down())
}

/// Sensitivity analysis engine for parameter perturbation calculations.
#[derive(Debug, Clone, Default)]
pub struct SensitivityEngine {
    /// Cached calculated sensitivity metrics.
    pub metrics: Vec<SensitivityMetric>,
    /// Last calculated baseline model output Y.
    pub baseline_output: f64,
    /// Current batch index for round-robin parameter evaluation bounding (max 5 sample runs).
    pub batch_offset: usize,
    cached_params: Vec<(String, u64)>,
    cached_context_hash: Option<u64>,
    evaluated_count: usize,
    baseline_map: HashMap<String, f64>,
    gesture_deferred: bool,
    budget_notice: Option<String>,
    last_announced_budget: std::cell::RefCell<Option<String>>,
}

impl SensitivityEngine {
    /// Creates a new SensitivityEngine instance.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when all active parameters have been evaluated for the current inputs.
    #[must_use]
    pub fn is_converged(&self) -> bool {
        self.evaluated_count >= self.cached_params.len()
    }

    /// Returns `true` when `params` and `context` match the memoized parameter and context state.
    #[must_use]
    pub fn matches_cache<K: AsRef<str>, C: Hash>(&self, params: &[(K, f64)], context: &C) -> bool {
        self.cached_context_hash == Some(hash_context(context))
            && self.schema_matches(params)
            && self.values_match(params)
    }

    fn schema_matches<K: AsRef<str>>(&self, params: &[(K, f64)]) -> bool {
        self.cached_params.len() == params.len()
            && self
                .cached_params
                .iter()
                .zip(params)
                .all(|((cached_key, _), (key, _))| cached_key == key.as_ref())
    }

    fn values_match<K: AsRef<str>>(&self, params: &[(K, f64)]) -> bool {
        self.cached_params
            .iter()
            .zip(params)
            .all(|((_, cached_bits), (_, val))| *cached_bits == canonical_f64_bits(*val))
    }

    /// Returns any active synchronous instruction-budget scaling notice.
    #[must_use]
    pub fn budget_notice(&self) -> Option<&str> {
        self.budget_notice.as_deref()
    }

    /// Updates the external step-scaling notice displayed in the sensitivity panel.
    pub fn set_budget_notice(&mut self, notice: Option<String>) {
        self.budget_notice = notice;
    }

    /// Scales `requested_steps` so a full sensitivity pass (`1 + 2 * min(param_count, 2)` runs)
    /// stays within [`MAX_SENSITIVITY_SYNC_INSTRUCTIONS`].
    #[must_use]
    pub fn scale_steps_for_budget(
        param_count: usize,
        requested_steps: usize,
        stages_per_step: usize,
        inst_per_rhs: usize,
    ) -> (usize, Option<String>) {
        let (capped, was_scaled) = oxidizemath::engine_opt::sensitivity::scale_steps_for_budget(
            param_count,
            requested_steps,
            stages_per_step,
            inst_per_rhs,
        );
        if was_scaled {
            let msg = format!(
                "Sensitivity budget applied: scaled perturbation steps from {requested_steps} to {capped} ({MAX_SENSITIVITY_SYNC_INSTRUCTIONS} instruction cap)."
            );
            (capped, Some(msg))
        } else {
            (capped, None)
        }
    }

    fn reset_empty(&mut self) {
        self.metrics.clear();
        self.cached_params.clear();
        self.baseline_map.clear();
        self.cached_context_hash = None;
        self.evaluated_count = 0;
        self.batch_offset = 0;
        self.gesture_deferred = false;
        self.budget_notice = None;
    }

    fn sync_cache_on_miss<K: AsRef<str>>(&mut self, params: &[(K, f64)], context_hash: u64) {
        if self.schema_matches(params) {
            for (idx, (key, val)) in params.iter().enumerate() {
                self.cached_params[idx].1 = canonical_f64_bits(*val);
                set_map_value(&mut self.baseline_map, key.as_ref(), *val);
                self.metrics[idx].baseline_value = *val;
            }
        } else {
            self.batch_offset = 0;
            self.cached_params.clear();
            self.baseline_map.clear();
            self.metrics.clear();
            self.cached_params.reserve(params.len());
            self.baseline_map.reserve(params.len());
            self.metrics.reserve(params.len());
            for (key, val) in params {
                let name = key.as_ref();
                self.cached_params
                    .push((name.to_string(), canonical_f64_bits(*val)));
                self.baseline_map.insert(name.to_string(), *val);
                self.metrics.push(SensitivityMetric {
                    param_name: name.to_string(),
                    baseline_value: *val,
                    partial_derivative: 0.0,
                    elasticity: 0.0,
                    is_high_sensitivity: false,
                });
            }
        }
        self.cached_context_hash = Some(context_hash);
        self.evaluated_count = 0;
    }

    /// Evaluates normalized sensitivity indices using central finite differences (+/- 1% delta).
    ///
    /// Respects the constraint bounding perturbation evaluations to at most 5 sample runs
    /// (1 baseline + max 2 parameters * 2 perturbations per step = 5 runs max) to prevent UI slowdown.
    pub fn compute<K, F>(&mut self, params: &[(K, f64)], eval_fn: F) -> &Vec<SensitivityMetric>
    where
        K: AsRef<str>,
        F: FnMut(&HashMap<String, f64>) -> f64,
    {
        self.compute_with_context(params, &(), eval_fn)
    }

    /// Defers finite-difference perturbations during an active drag or animated sweep gesture,
    /// retaining settled `metrics` and suppressing unconverged repaint requests until release.
    pub fn defer_for_gesture(&mut self) -> &Vec<SensitivityMetric> {
        self.gesture_deferred = true;
        &self.metrics
    }

    /// Evaluates normalized sensitivity indices memoized by canonical parameter bits and `context`.
    pub fn compute_with_context<K, C, F>(
        &mut self,
        params: &[(K, f64)],
        context: &C,
        eval_fn: F,
    ) -> &Vec<SensitivityMetric>
    where
        K: AsRef<str>,
        C: Hash,
        F: FnMut(&HashMap<String, f64>) -> f64,
    {
        self.compute_with_baseline(params, context, None, eval_fn)
    }

    /// Evaluates normalized sensitivity indices memoized by canonical parameter bits and `context`,
    /// reusing `baseline_output_hint` on cache misses when finite instead of invoking `eval_fn` for the baseline.
    pub fn compute_with_baseline<K, C, F>(
        &mut self,
        params: &[(K, f64)],
        context: &C,
        baseline_output_hint: Option<f64>,
        eval_fn: F,
    ) -> &Vec<SensitivityMetric>
    where
        K: AsRef<str>,
        C: Hash,
        F: FnMut(&HashMap<String, f64>) -> f64,
    {
        self.compute_budgeted_with_baseline(params, context, baseline_output_hint, 1, eval_fn)
    }

    /// Evaluates normalized sensitivity indices while bounding per-pass synchronous instruction work
    /// (`inst_per_eval * evaluations <= MAX_SENSITIVITY_SYNC_INSTRUCTIONS`).
    pub fn compute_budgeted_with_baseline<K, C, F>(
        &mut self,
        params: &[(K, f64)],
        context: &C,
        baseline_output_hint: Option<f64>,
        inst_per_eval: usize,
        mut eval_fn: F,
    ) -> &Vec<SensitivityMetric>
    where
        K: AsRef<str>,
        C: Hash,
        F: FnMut(&HashMap<String, f64>) -> f64,
    {
        self.gesture_deferred = false;
        if params.is_empty() {
            self.reset_empty();
            return &self.metrics;
        }
        let max_batch = max_params_for_eval_cost(inst_per_eval.max(1));
        let context_hash = hash_context(context);
        let is_hit = self.cached_context_hash == Some(context_hash)
            && self.schema_matches(params)
            && self.values_match(params);
        if is_hit && self.evaluated_count >= params.len() {
            return &self.metrics;
        }
        if !is_hit {
            self.sync_cache_on_miss(params, context_hash);
            if max_batch == 0 {
                self.baseline_output = baseline_output_hint.unwrap_or(f64::NAN);
                self.evaluated_count = params.len();
                self.budget_notice = Some(format!(
                    "Sensitivity budget exceeded ({inst_per_eval} instructions/run > {} cap); simplify formula or increase dt.",
                    MAX_SENSITIVITY_SYNC_INSTRUCTIONS / 3
                ));
                return &self.metrics;
            }
            self.baseline_output = baseline_output_hint
                .filter(|v| v.is_finite())
                .unwrap_or_else(|| eval_fn(&self.baseline_map));
        }
        if max_batch == 1 && params.len() > 1 && self.budget_notice.is_none() {
            self.budget_notice = Some(format!(
                "Sensitivity budget applied: throttling perturbations to 1 parameter per pass ({MAX_SENSITIVITY_SYNC_INSTRUCTIONS} instruction cap)."
            ));
        }
        self.eval_perturbation_batch(params, max_batch, &mut eval_fn);
        &self.metrics
    }

    fn eval_perturbation_batch<K, F>(
        &mut self,
        params: &[(K, f64)],
        max_batch: usize,
        eval_fn: &mut F,
    ) where
        K: AsRef<str>,
        F: FnMut(&HashMap<String, f64>) -> f64,
    {
        let num_params = params.len();
        let batch_count = (num_params - self.evaluated_count).min(max_batch);
        let y0 = self.baseline_output;
        for step in 0..batch_count {
            let idx = (self.batch_offset + step) % num_params;
            let (ref name, p_val) = params[idx];
            self.metrics[idx] =
                eval_single_param(name.as_ref(), p_val, &mut self.baseline_map, y0, eval_fn);
        }
        self.batch_offset = (self.batch_offset + batch_count) % num_params;
        self.evaluated_count += batch_count;
    }
}

fn max_params_for_eval_cost(inst_per_eval: usize) -> usize {
    oxidizemath::engine_opt::sensitivity::max_params_for_eval_cost(inst_per_eval)
}

/// Simplifies an [`crate::math_commons::ast::Expr`] through [`oxidizemath::engine_symbolic::ArenaDag`] and lowers compact
/// stack bytecode so [`SensitivityEngine::compute_budgeted_with_baseline`] evaluates accurate instruction budgets.
pub fn compile_simplified_for_sensitivity(
    expr: &crate::math_commons::ast::Expr,
    axes: &[&str],
) -> Result<crate::math_commons::ast::CompiledExpr, oxidizemath::engine_symbolic::SymbolicError> {
    oxidizemath::engine_symbolic::compile_simplified_with_vars(expr, axes)
}

fn eval_single_param<F>(
    name: &str,
    p_val: f64,
    baseline_map: &mut HashMap<String, f64>,
    y0: f64,
    eval_fn: &mut F,
) -> SensitivityMetric
where
    F: FnMut(&HashMap<String, f64>) -> f64,
{
    let delta = oxidizemath::engine_opt::sensitivity::perturbation_delta(p_val);
    set_map_value(baseline_map, name, p_val + delta);
    let y_plus = eval_fn(baseline_map);
    set_map_value(baseline_map, name, p_val - delta);
    let y_minus = eval_fn(baseline_map);
    set_map_value(baseline_map, name, p_val);

    let est = oxidizemath::engine_opt::sensitivity::central_difference_estimate(
        p_val, y0, y_plus, y_minus, delta,
    );
    SensitivityMetric {
        param_name: name.to_string(),
        baseline_value: p_val,
        partial_derivative: est.partial_derivative,
        elasticity: est.elasticity,
        is_high_sensitivity: est.is_high_sensitivity,
    }
}

#[path = "sensitivity_ui.rs"]
mod sensitivity_ui;
pub use sensitivity_ui::{render_labeled_sensitivity_panel_ui, render_sensitivity_panel_ui};

#[cfg(test)]
#[path = "sensitivity_tests.rs"]
pub(crate) mod tests;
