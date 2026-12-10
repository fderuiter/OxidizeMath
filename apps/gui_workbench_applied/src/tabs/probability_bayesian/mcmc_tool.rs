//! Interactive MCMC (MH, HMC, NUTS) & Mean-Field ADVI Diagnostics tool backed by `oxidizemath::engine_prob::mcmc`.
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:engine_prob]

use super::dist_tool::{build_density_histogram, sample_moments};
use crate::framework::{CalloutManager, CalloutSpec, ExportCapabilities, InteractiveTool};
use eframe::egui;
use oxidizemath::engine_prob::{
    hmc_sample_into, mean_field_advi_into, nuts_sample_into, summarize_chains, AdviConfig,
    ContinuousDistribution, HmcConfig, LogDensityGrad, MhConfig, Normal, NutsConfig, ProbError,
    RandomWalkMh,
};
use serde::{Deserialize, Serialize};

/// Serializable state for [`McmcDiagnosticsTool`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct McmcDiagnosticsState {
    /// Sampler: 0=Random-Walk MH, 1=HMC, 2=NUTS, 3=Mean-Field ADVI.
    pub sampler: u8,
    /// Target Gaussian posterior mean $\mu$.
    pub target_mean: f64,
    /// Target Gaussian posterior standard deviation $\sigma > 0$.
    pub target_std: f64,
    /// Step size (MH proposal std / HMC & NUTS leapfrog $\epsilon$ / ADVI learning rate).
    pub step_size: f64,
    /// Draws per chain (2 chains run for split-$\hat{R}$).
    pub n_draws: usize,
    /// Deterministic `OxidizeRng` seed.
    pub seed: u64,
}

impl Default for McmcDiagnosticsState {
    fn default() -> Self {
        Self {
            sampler: 2,
            target_mean: 1.5,
            target_std: 0.8,
            step_size: 0.25,
            n_draws: 160,
            seed: 42,
        }
    }
}

impl McmcDiagnosticsState {
    pub(super) fn validate(&self) -> Result<(), String> {
        if !self.target_mean.is_finite()
            || !self.target_std.is_finite()
            || !self.step_size.is_finite()
        {
            return Err("MCMC parameters must be finite.".into());
        }
        if self.sampler > 3 {
            return Err("Unknown sampler index.".into());
        }
        if self.target_std <= 0.05 {
            return Err("Target std must exceed 0.05.".into());
        }
        Ok(())
    }
}

/// Precomputed trace, posterior density comparison, and convergence diagnostics.
#[derive(Debug, Clone, Default)]
pub struct McmcDiagnosticsMetrics {
    /// `chain1_trace` (a struct field).
    pub chain1_trace: Vec<[f64; 2]>,
    /// `chain2_trace` (a struct field).
    pub chain2_trace: Vec<[f64; 2]>,
    /// `exact_pdf` (a struct field).
    pub exact_pdf: Vec<[f64; 2]>,
    /// `approx_curve` (a struct field).
    pub approx_curve: Vec<[f64; 2]>,
    /// `est_mean` (a struct field).
    pub est_mean: f64,
    /// `est_std` (a struct field).
    pub est_std: f64,
    /// `split_r_hat` (a struct field).
    pub split_r_hat: f64,
    /// `ess` (a struct field).
    pub ess: f64,
    /// `str` (a struct field).
    pub metric_label: &'static str,
    /// `metric_value` (a struct field).
    pub metric_value: f64,
}

struct Gaussian1DTarget {
    mean: f64,
    inv_var: f64,
}

impl LogDensityGrad for Gaussian1DTarget {
    fn log_density_and_grad(&self, q: &[f64], grad_out: &mut [f64]) -> Result<f64, ProbError> {
        let diff = q[0] - self.mean;
        grad_out[0] = -diff * self.inv_var;
        Ok(-0.5 * diff * diff * self.inv_var)
    }
}

/// Interactive MCMC & Variational Inference convergence diagnostics workbench.
pub struct McmcDiagnosticsTool {
    pub(super) state: McmcDiagnosticsState,
    pub(super) metrics: McmcDiagnosticsMetrics,
    pub(super) revision: u64,
    pub(super) callouts: CalloutManager,
}

impl Default for McmcDiagnosticsTool {
    fn default() -> Self {
        let mut tool = Self {
            state: McmcDiagnosticsState::default(),
            metrics: McmcDiagnosticsMetrics::default(),
            revision: 1,
            callouts: CalloutManager::new(),
        };
        tool.recompute();
        tool
    }
}

impl McmcDiagnosticsTool {
    #[cfg(test)]
    #[must_use]
    /// Returns the latest MCMC diagnostics summary metrics.
    pub fn metrics(&self) -> &McmcDiagnosticsMetrics {
        &self.metrics
    }

    pub(super) fn recompute(&mut self) {
        let s = &self.state;
        let mu = s.target_mean.clamp(-10.0, 10.0);
        let sigma = s.target_std.clamp(0.1, 5.0);
        let target = Gaussian1DTarget {
            mean: mu,
            inv_var: 1.0 / (sigma * sigma),
        };
        let exact = Normal::new(mu, sigma).unwrap();
        let x_min = mu - 4.0 * sigma;
        let x_max = mu + 4.0 * sigma;
        let exact_pdf: Vec<[f64; 2]> = (0..120)
            .map(|i| {
                let x = x_min + (i as f64 / 119.0) * (x_max - x_min);
                [x, exact.pdf(x)]
            })
            .collect();
        self.metrics = if s.sampler == 3 {
            run_advi_metrics(&target, s, exact_pdf, x_min, x_max)
        } else {
            run_mcmc_metrics(&target, s, exact_pdf, x_min, x_max)
        };
        self.revision = self.revision.wrapping_add(1);
    }
}

fn run_mcmc_metrics(
    target: &Gaussian1DTarget,
    s: &McmcDiagnosticsState,
    exact_pdf: Vec<[f64; 2]>,
    x_min: f64,
    x_max: f64,
) -> McmcDiagnosticsMetrics {
    let n = s.n_draws.clamp(40, 600);
    let step = s.step_size.clamp(0.02, 2.0);
    let (c1, acc1) = run_single_chain(target, s.sampler, step, n, s.seed, target.mean - 1.5);
    let (c2, acc2) = run_single_chain(target, s.sampler, step, n, s.seed + 17, target.mean + 1.5);
    let diag = summarize_chains(&[&c1, &c2]).ok();
    let mut pooled = Vec::with_capacity(c1.len() + c2.len());
    pooled.extend_from_slice(&c1);
    pooled.extend_from_slice(&c2);
    let (est_mean, est_std) = sample_moments(&pooled);
    let approx_curve = build_density_histogram(&pooled, x_min, x_max, 22);
    McmcDiagnosticsMetrics {
        chain1_trace: c1.iter().enumerate().map(|(i, &v)| [i as f64, v]).collect(),
        chain2_trace: c2.iter().enumerate().map(|(i, &v)| [i as f64, v]).collect(),
        exact_pdf,
        approx_curve,
        est_mean,
        est_std,
        split_r_hat: diag.map_or(f64::NAN, |d| d.split_r_hat),
        ess: diag.map_or(0.0, |d| d.ess),
        metric_label: if s.sampler == 2 {
            "Mean Tree Depth"
        } else {
            "Acceptance Rate"
        },
        metric_value: 0.5 * (acc1 + acc2),
    }
}

fn run_single_chain(
    target: &Gaussian1DTarget,
    sampler: u8,
    step: f64,
    n: usize,
    seed: u64,
    init_q: f64,
) -> (Vec<f64>, f64) {
    let mut out = vec![0.0_f64; n];
    match sampler {
        0 => {
            let mut scratch = [0.0_f64; 4];
            let mh = RandomWalkMh::new(MhConfig {
                step_size: step,
                burn_in: 40,
                thin: 1,
                seed,
            })
            .unwrap();
            let rep = mh
                .sample_into(
                    |q| -0.5 * (q[0] - target.mean).powi(2) * target.inv_var,
                    &[init_q],
                    n,
                    &mut out,
                    &mut scratch,
                )
                .unwrap();
            (out, rep.acceptance_rate)
        }
        1 => {
            let mut scratch = [0.0_f64; 8];
            let cfg = HmcConfig {
                step_size: step,
                leapfrog_steps: 6,
                burn_in: 30,
                seed,
            };
            let rep = hmc_sample_into(target, cfg, &[init_q], n, &mut out, &mut scratch).unwrap();
            (out, rep.acceptance_rate)
        }
        _ => {
            let mut scratch = [0.0_f64; 16];
            let cfg = NutsConfig {
                step_size: step,
                max_tree_depth: 4,
                max_delta_energy: 1000.0,
                burn_in: 25,
                seed,
            };
            let rep = nuts_sample_into(target, cfg, &[init_q], n, &mut out, &mut scratch).unwrap();
            (out, rep.mean_tree_depth)
        }
    }
}

fn run_advi_metrics(
    target: &Gaussian1DTarget,
    s: &McmcDiagnosticsState,
    exact_pdf: Vec<[f64; 2]>,
    x_min: f64,
    x_max: f64,
) -> McmcDiagnosticsMetrics {
    let mut mu = [0.0_f64; 1];
    let mut log_std = [0.0_f64; 1];
    let mut scratch = [0.0_f64; 8];
    let cfg = AdviConfig {
        learning_rate: s.step_size.clamp(0.01, 0.25),
        iterations: s.n_draws.clamp(60, 500),
        mc_samples: 4,
        seed: s.seed,
    };
    let rep = mean_field_advi_into(target, cfg, &mut mu, &mut log_std, &mut scratch).unwrap();
    let q_std = log_std[0].exp().max(1e-3);
    let q_dist = Normal::new(mu[0], q_std).unwrap();
    let approx_curve: Vec<[f64; 2]> = (0..120)
        .map(|i| {
            let x = x_min + (i as f64 / 119.0) * (x_max - x_min);
            [x, q_dist.pdf(x)]
        })
        .collect();
    McmcDiagnosticsMetrics {
        chain1_trace: vec![[0.0, mu[0]], [cfg.iterations as f64, mu[0]]],
        chain2_trace: Vec::new(),
        exact_pdf,
        approx_curve,
        est_mean: mu[0],
        est_std: q_std,
        split_r_hat: 1.0,
        ess: cfg.iterations as f64,
        metric_label: "Final ELBO",
        metric_value: rep.final_elbo,
    }
}

impl InteractiveTool for McmcDiagnosticsTool {
    fn name(&self) -> &'static str {
        "MCMC & ADVI Diagnostics"
    }
    fn domain(&self) -> &'static str {
        "probability_bayesian"
    }
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        self.render_mcmc_inside(parent_ui);
    }
    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            challenge: Some(self),
            exporter: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for McmcDiagnosticsTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn challenge_mut(&mut self) -> Option<&mut dyn crate::framework::ToolChallengeHost> {
        Some(self)
    }
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for McmcDiagnosticsTool {
    fn state_revision(&self) -> u64 {
        self.revision
    }
    fn has_finite_parameters(&self) -> bool {
        self.state.validate().is_ok()
    }
    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&self.state).ok()
    }
    fn try_load_state(&mut self, json: &str) -> Result<(), crate::GuiError> {
        self.state_bounds().validate_json(json)?;
        let parsed: McmcDiagnosticsState =
            serde_json::from_str(json).map_err(|e| format!("Invalid MCMC state: {e}"))?;
        parsed.validate()?;
        self.state = parsed;
        self.recompute();
        Ok(())
    }
    fn clamp_parameters(&mut self) -> bool {
        self.state.sampler = self.state.sampler.min(3);
        self.state.target_mean = self.state.target_mean.clamp(-10.0, 10.0);
        self.state.target_std = self.state.target_std.clamp(0.1, 5.0);
        self.state.step_size = self.state.step_size.clamp(0.02, 2.0);
        self.state.n_draws = self.state.n_draws.clamp(40, 600);
        self.recompute();
        true
    }
}

impl crate::framework::ToolExporter for McmcDiagnosticsTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot()
    }
    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        vec![
            ("Exact Target PDF".into(), self.metrics.exact_pdf.clone()),
            (
                "Estimated Posterior".into(),
                self.metrics.approx_curve.clone(),
            ),
            ("Chain 1 Trace".into(), self.metrics.chain1_trace.clone()),
        ]
    }
}

impl crate::framework::ToolChallengeHost for McmcDiagnosticsTool {
    fn observables(&self) -> Vec<(&'static str, f64)> {
        vec![
            ("est_mean", self.metrics.est_mean),
            ("est_std", self.metrics.est_std),
            ("split_r_hat", self.metrics.split_r_hat),
            ("ess", self.metrics.ess),
        ]
    }
    fn sync_callouts(&mut self, specs: &[CalloutSpec]) {
        self.callouts.sync_specs(specs);
    }
}
