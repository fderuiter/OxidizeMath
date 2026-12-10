#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::async_sim::atlas::ParameterAtlasController;
use crate::async_sim::BackgroundWorker;
use crate::framework::InteractiveToolExt;
use crate::framework::{InteractiveTool, MathExpressionInputBar};
use eframe::egui;
use egui_plot::PlotPoint;
use oxidizemath::scientific_metadata::theory::{ParameterConstraint, TheoryDescribable};
use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, RwLock};

#[path = "bifurcation/runner.rs"]
pub mod runner;
#[cfg(test)]
use runner::burned_logistic_lyapunov;
#[cfg(test)]
pub use runner::BifurcationSweepSnapshot;
pub use runner::{BifurcationRunner, BifurcationSweepRequest, CompiledMap1DJob};

#[path = "bifurcation/atlas.rs"]
pub mod atlas;
#[cfg(test)]
pub use atlas::BifurcationCartographer;
use atlas::{BifurcationState, BIFURCATION_ATLAS_AXIS_PAIRS};

#[path = "bifurcation/compute.rs"]
mod compute;
#[cfg(test)]
use compute::clamp_lyapunov_value;

#[path = "bifurcation/plots.rs"]
mod plots;

#[path = "bifurcation/ui.rs"]
mod ui;

#[path = "bifurcation/presets.rs"]
mod presets;
use presets::default_bifurcation_input_bar;
#[cfg(test)]
use presets::{STARTER_PERIOD3_WINDOW_JSON, STARTER_PRESET_JSON};

/// Default initial condition `x_0` avoiding the `x = 0.5` logistic derivative singularity.
pub const DEFAULT_X0: f64 = 0.1;
/// Iteration horizon passed to `logistic_lyapunov` so `r = 3.83, x_0 = 0.1` evaluates to `-0.345`.
pub const LYAPUNOV_ITERATIONS: usize = 2000;
/// Default custom 1D recurrence seeded in `MathExpressionInputBar`.
pub const DEFAULT_CUSTOM_EXPR: &str = "r * sin(pi * x)";

pub(crate) const CUSTOM_BURN_IN: usize = 200;
pub(crate) const CUSTOM_ORBIT_SAMPLES: usize = 100;
pub(crate) const CUSTOM_ESCAPE_GUARD: f64 = 1e6;
pub(crate) const CUSTOM_R_BOUND: f64 = 20.0;
pub(crate) const MAX_SWEEP_PREVIEW_POINTS: usize = 4_096;

/// Map family evaluated by [`BifurcationDiagram`].
#[derive(PartialEq, Eq, Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum BifurcationMapMode {
    /// Canonical logistic map $x_{n+1} = r x_n (1 - x_n)$ on $r \in [0, 4]$.
    #[default]
    Logistic,
    /// User-defined 1D iteration map $x_{n+1} = f(r, x)$ evaluated via `CompiledExpr::eval_2d`.
    Custom,
}

impl BifurcationMapMode {
    /// Returns `true` when evaluating the canonical logistic map.
    #[must_use]
    pub const fn is_logistic(&self) -> bool {
        matches!(self, Self::Logistic)
    }

    /// Returns `true` when evaluating a user-authored `CompiledExpr` 1D map.
    #[must_use]
    pub const fn is_custom(&self) -> bool {
        matches!(self, Self::Custom)
    }
}

/// Interactive 1D bifurcation explorer with coupled Lyapunov, cobweb, orbit, and 2D atlas views.
pub struct BifurcationDiagram {
    /// Active 1D map family (`Logistic` or `Custom` bytecode expression).
    pub map_mode: BifurcationMapMode,
    pub(crate) r_min: f64,
    pub(crate) r_max: f64,
    pub(crate) steps: usize,
    /// Active growth rate `r` tracked by pointer hover, click pin, keyboard stepping, or audio sweep.
    pub selected_r: f64,
    pub(crate) probe_r: f64,
    /// Initial state `x_0` used for orbit, cobweb, and Lyapunov evaluation.
    pub x0: f64,
    /// Whether `selected_r` is pinned against pointer hover updates.
    pub r_pinned: bool,
    pub(crate) r_from_hover: bool,
    pub(crate) orbit_x: f64,
    pub(crate) orbit_step_count: usize,
    /// Reusable `CompiledExpr` formula bar for custom `x_{n+1} = f(r, x)` maps.
    pub math_input: MathExpressionInputBar,
    /// Inline evaluation or divergence error surfaced for custom AST maps.
    pub custom_eval_error: Option<String>,
    pub(crate) custom_diverged: bool,
    pub(crate) points: Vec<PlotPoint>,
    pub(crate) sweep_preview_points: Vec<PlotPoint>,
    pub(crate) lyapunov_points: Vec<PlotPoint>,
    /// Lyapunov exponent `λ` evaluated at `(selected_r, x0)`.
    pub selected_lyapunov: f64,
    pub(crate) cobweb_points: Vec<PlotPoint>,
    pub(crate) cobweb_curve: Vec<PlotPoint>,
    pub(crate) cobweb_diagonal: Vec<PlotPoint>,
    pub(crate) cobweb_transient: Vec<PlotPoint>,
    pub(crate) cobweb_cycle: Vec<PlotPoint>,
    pub(crate) orbit_points: Vec<PlotPoint>,
    pub(crate) focused_canvas: Option<egui::Id>,
    pub(crate) atlas: ParameterAtlasController,
    pub(crate) request_generation: u64,
    pub(crate) completed_generation: u64,
    pub(crate) shared_request: Arc<RwLock<BifurcationSweepRequest>>,
    pub(crate) shared_formula: Arc<RwLock<Option<Arc<CompiledMap1DJob>>>>,
    pub(crate) latest_generation: Arc<AtomicU64>,
    pub(crate) worker: BackgroundWorker<BifurcationRunner>,
}

impl Default for BifurcationDiagram {
    fn default() -> Self {
        let r_min = 2.5;
        let r_max = 4.0;
        let selected_r = (r_min + r_max) * 0.5;
        let math_input = default_bifurcation_input_bar();
        let initial_req = BifurcationSweepRequest {
            generation: 0,
            map_mode: BifurcationMapMode::Logistic,
            r_min,
            r_max,
            steps: 500,
            x0: DEFAULT_X0,
        };
        let shared_request = Arc::new(RwLock::new(initial_req));
        let shared_formula = Arc::new(RwLock::new(Some(Arc::new(CompiledMap1DJob::from_bar(
            &math_input,
        )))));
        let latest_generation = Arc::new(AtomicU64::new(0));
        let worker = BackgroundWorker::new(BifurcationRunner::new(
            Arc::clone(&shared_request),
            Arc::clone(&latest_generation),
            Arc::clone(&shared_formula),
        ));

        let mut tool = Self {
            map_mode: BifurcationMapMode::Logistic,
            r_min,
            r_max,
            steps: 500,
            selected_r,
            probe_r: selected_r,
            x0: DEFAULT_X0,
            r_pinned: false,
            r_from_hover: false,
            orbit_x: DEFAULT_X0,
            orbit_step_count: 0,
            math_input,
            custom_eval_error: None,
            custom_diverged: false,
            points: Vec::new(),
            sweep_preview_points: Vec::with_capacity(MAX_SWEEP_PREVIEW_POINTS),
            lyapunov_points: Vec::new(),
            selected_lyapunov: 0.0,
            cobweb_points: Vec::new(),
            cobweb_curve: Vec::new(),
            cobweb_diagonal: Vec::new(),
            cobweb_transient: Vec::new(),
            cobweb_cycle: Vec::new(),
            orbit_points: Vec::new(),
            focused_canvas: None,
            atlas: ParameterAtlasController::new(BIFURCATION_ATLAS_AXIS_PAIRS.to_vec()),
            request_generation: 0,
            completed_generation: 0,
            shared_request,
            shared_formula,
            latest_generation,
            worker,
        };
        tool.recompute();
        tool
    }
}

impl BifurcationDiagram {
    #[inline]
    pub(crate) fn eval_active_map(&self, r: f64, x: f64) -> f64 {
        match self.map_mode {
            BifurcationMapMode::Logistic => r * x * (1.0 - x),
            BifurcationMapMode::Custom => {
                if let Some(compiled) = self.math_input.active_compiled() {
                    compiled.eval_2d(r, x, self.math_input.param_slice())
                } else {
                    x
                }
            }
        }
    }

    /// Selects a probe control parameter `r` clamped to `[r_min, r_max]` and refreshes live orbits.
    #[cfg(test)]
    pub fn select_probe_r(&mut self, r: f64) {
        if r.is_finite() {
            let (lo, hi) = match self.map_mode {
                BifurcationMapMode::Logistic => (0.0, 4.0),
                BifurcationMapMode::Custom => (-CUSTOM_R_BOUND, CUSTOM_R_BOUND),
            };
            let clamped = r.clamp(self.r_min, self.r_max).clamp(lo, hi);
            self.selected_r = clamped;
            self.probe_r = clamped;
            self.r_from_hover = false;
            self.recompute_coupled_views();
        }
    }

    /// Evaluates the burned-in Lyapunov exponent $\lambda(r)$ at `probe_r`.
    #[cfg(test)]
    #[must_use]
    pub fn probe_lyapunov(&self) -> Option<f64> {
        let active_r = if (self.probe_r - self.selected_r).abs() > 1e-12 {
            self.probe_r
        } else {
            self.selected_r
        };
        match self.map_mode {
            BifurcationMapMode::Logistic => {
                let seed = if (self.x0 - 0.5).abs() < 1e-9 {
                    0.314_159
                } else {
                    self.x0
                };
                burned_logistic_lyapunov(active_r, seed, 96)
            }
            BifurcationMapMode::Custom => {
                let job = CompiledMap1DJob::from_bar(&self.math_input);
                job.lyapunov(active_r, self.x0, None, 80, 96)
            }
        }
    }

    pub(crate) fn reset_live_orbit(&mut self) {
        self.selected_r = self.probe_r;
        self.recompute_coupled_views();
    }

    #[cfg(test)]
    pub(crate) fn focused_canvas_id(&self) -> Option<egui::Id> {
        self.focused_canvas
    }
}

impl TheoryDescribable for BifurcationDiagram {
    fn theory_description(&self) -> String {
        match self.map_mode {
            BifurcationMapMode::Logistic => format!(
                "Logistic map bifurcation diagram, r range: {:.2} to {:.2}, selected r: {:.3}",
                self.r_min, self.r_max, self.selected_r
            ),
            BifurcationMapMode::Custom => format!(
                "Custom 1D map bifurcation x_{{n+1}} = {}, r range: {:.2} to {:.2}, selected r: {:.3}",
                self.math_input.raw_text, self.r_min, self.r_max, self.selected_r
            ),
        }
    }

    fn phonetic_description(&self) -> String {
        self.theory_description()
    }

    fn theory_citation(&self) -> String {
        "May, R. M. (1976). Simple mathematical models with very complicated dynamics. Nature, 261(5560), 459-467; Feigenbaum, M. J. (1978). Quantitative universality for a class of nonlinear transformations. Journal of Statistical Physics, 19(1), 25-52.".to_string()
    }

    fn available_descriptions(&self) -> HashMap<String, String> {
        HashMap::from([(
            "default".to_string(),
            "Logistic map bifurcation diagram".to_string(),
        )])
    }

    fn theory_parameters(&self) -> HashMap<String, ParameterConstraint> {
        self.build_theory_parameters()
    }
}

impl InteractiveTool for BifurcationDiagram {
    fn theory(&self) -> &dyn TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "Bifurcation Diagram"
    }

    fn domain(&self) -> &'static str {
        "chaos"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.sync_from_worker(&ctx);
        self.draw_side_panel(ui);
        self.draw_central_panel(ui);
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            exporter: Some(self),
            stepping: Some(self),
            any: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for BifurcationDiagram {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
    fn stepping_mut(&mut self) -> Option<&mut dyn crate::framework::ToolStepping> {
        Some(self)
    }
    fn any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for BifurcationDiagram {
    fn has_finite_parameters(&self) -> bool {
        let (r_bounds, x0_bounds) = match self.map_mode {
            BifurcationMapMode::Logistic => (0.0..=4.0, -0.25..=1.25),
            BifurcationMapMode::Custom => (-CUSTOM_R_BOUND..=CUSTOM_R_BOUND, -10.0..=10.0),
        };
        self.r_min.is_finite()
            && self.r_max.is_finite()
            && r_bounds.contains(&self.r_min)
            && r_bounds.contains(&self.r_max)
            && self.r_min < self.r_max
            && (100..=2000).contains(&self.steps)
            && self.selected_r.is_finite()
            && r_bounds.contains(&self.selected_r)
            && self.x0.is_finite()
            && x0_bounds.contains(&self.x0)
    }

    fn runtime_divergence_status(&self) -> Option<crate::framework::DiagnosticReport> {
        self.custom_diverged.then(|| {
            crate::framework::DiagnosticReport::new(
                0.0,
                self.steps,
                "custom_map",
                self.custom_eval_error
                    .clone()
                    .unwrap_or_else(|| "Custom map diverged outside finite bounds.".to_string()),
            )
        })
    }

    fn clamp_parameters(&mut self) -> bool {
        if self.custom_diverged {
            self.map_mode = BifurcationMapMode::Logistic;
            self.custom_diverged = false;
            self.custom_eval_error = None;
        }
        let (r_lo, r_hi, x_lo, x_hi) = match self.map_mode {
            BifurcationMapMode::Logistic => (0.0, 4.0, 0.001, 0.999),
            BifurcationMapMode::Custom => (-CUSTOM_R_BOUND, CUSTOM_R_BOUND, -10.0, 10.0),
        };
        self.r_min = if self.r_min.is_finite() {
            self.r_min.clamp(r_lo, r_hi - 0.1)
        } else {
            2.5
        };
        self.r_max = if self.r_max.is_finite() {
            self.r_max.clamp(self.r_min + 0.1, r_hi)
        } else {
            4.0
        };
        self.steps = self.steps.clamp(100, 2000);
        self.selected_r = if self.selected_r.is_finite() {
            self.selected_r.clamp(self.r_min, self.r_max)
        } else {
            (self.r_min + self.r_max) * 0.5
        };
        self.probe_r = self.selected_r;
        self.x0 = if self.x0.is_finite() {
            self.x0.clamp(x_lo, x_hi)
        } else {
            DEFAULT_X0
        };
        self.recompute();
        true
    }

    fn state_revision(&self) -> u64 {
        self.state_revision_hash()
    }

    fn save_state(&self) -> Option<String> {
        self.build_state_json(true)
    }

    fn save_url_state(&self) -> Option<String> {
        self.build_state_json(false)
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), String> {
        let s: BifurcationState =
            serde_json::from_str(state).map_err(|e| format!("Invalid bifurcation state: {e}"))?;
        let (mode, sel_r, x0, expr_str) = s.validate()?;
        let was_suspended = self.worker.is_suspended();
        let mut candidate = Self {
            map_mode: mode,
            r_min: s.r_min,
            r_max: s.r_max,
            steps: s.steps,
            selected_r: sel_r,
            probe_r: sel_r,
            x0,
            r_pinned: s.r_pinned,
            ..Self::default()
        };
        candidate.set_suspended(was_suspended);
        candidate.math_input.set_expression(&expr_str);
        candidate.math_input.set_params_map(&s.custom_params);
        candidate.atlas.set_visible(s.atlas_visible);
        let _ = candidate
            .atlas
            .set_axis_keys(&s.atlas_axes[0], &s.atlas_axes[1]);
        candidate.recompute();
        candidate.completed_generation = candidate.request_generation;
        if candidate.custom_diverged || (mode.is_custom() && !candidate.math_input.is_valid()) {
            return Err("Custom bifurcation expression failed finite validation".into());
        }
        *self = candidate;
        Ok(())
    }
}

impl crate::framework::ToolExporter for BifurcationDiagram {
    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        let to_vec = |pts: &[PlotPoint]| pts.iter().map(|p| [p.x, p.y]).collect();
        vec![
            ("Attractor".to_string(), to_vec(&self.points)),
            (
                "Lyapunov Exponent".to_string(),
                to_vec(&self.lyapunov_points),
            ),
            ("Cobweb Cycle".to_string(), to_vec(&self.cobweb_cycle)),
            ("Orbit x_n".to_string(), to_vec(&self.orbit_points)),
        ]
    }
}

impl crate::framework::ToolStepping for BifurcationDiagram {
    fn step_simulation(&mut self) {
        let active_r = if (self.probe_r - self.selected_r).abs() > 1e-12 {
            self.probe_r
        } else {
            self.selected_r
        };
        let next = self.eval_active_map(active_r, self.orbit_x);
        if next.is_finite() && next.abs() <= CUSTOM_ESCAPE_GUARD {
            self.orbit_x = next;
            self.orbit_step_count = self.orbit_step_count.saturating_add(1);
        }
    }

    fn set_suspended(&mut self, suspended: bool) {
        self.worker.set_suspended(suspended);
        self.atlas.set_suspended(suspended);
    }
}

// [cite:algorithmic_information_rust]
// [cite:chaos_theory]

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "BifurcationDiagram",
        display_name: "Bifurcation Diagram",
        domain: "chaos",
        tags: &[
            "logistic map",
            "period doubling",
            "feigenbaum",
            "orbit diagram",
            "lyapunov",
            "cobweb",
            "bifurcation",
            "chaos",
        ],
        legacy_aliases: &[],
        module_tokens: &[],
        paper_tokens: &[],
        default_priority: 1,
        build: || Box::new(BifurcationDiagram::default()),
    }
}

#[cfg(test)]
#[path = "bifurcation/tests.rs"]
mod tests;
