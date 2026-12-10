//! Interactive Conjugate Bayesian Updater tool backed by Tier 2 `oxidizemath::engine_prob::conjugate`.
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:engine_prob]

use crate::framework::{CalloutManager, CalloutSpec, ExportCapabilities, InteractiveTool};
use eframe::egui;
use oxidizemath::engine_prob::{BetaBinomial, ContinuousDistribution, GammaPoisson, NormalNormal};
use serde::{Deserialize, Serialize};

/// Serializable state for [`ConjugateUpdaterTool`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConjugateUpdaterState {
    /// Model family: 0=Beta-Binomial, 1=Gamma-Poisson, 2=Normal-Normal.
    pub model: u8,
    /// First prior hyperparameter ($\alpha_0$ or $\mu_0$).
    pub prior_a: f64,
    /// Second prior hyperparameter ($\beta_0$ or $\sigma_0$).
    pub prior_b: f64,
    /// Observed count / successes / sample mean.
    pub obs_stat: f64,
    /// Sample size / trials / exposure.
    pub obs_n: f64,
    /// Known observation standard deviation (Normal-Normal only).
    pub obs_sigma: f64,
}

impl Default for ConjugateUpdaterState {
    fn default() -> Self {
        Self {
            model: 0,
            prior_a: 2.0,
            prior_b: 5.0,
            obs_stat: 14.0,
            obs_n: 30.0,
            obs_sigma: 1.5,
        }
    }
}

impl ConjugateUpdaterState {
    pub(super) fn validate(&self) -> Result<(), String> {
        if !self.prior_a.is_finite()
            || !self.prior_b.is_finite()
            || !self.obs_stat.is_finite()
            || !self.obs_n.is_finite()
            || !self.obs_sigma.is_finite()
        {
            return Err("Conjugate model parameters must be finite.".into());
        }
        if self.model > 2 {
            return Err("Unknown conjugate family index.".into());
        }
        Ok(())
    }
}

/// Precomputed prior/posterior densities and Bayesian summaries.
#[derive(Debug, Clone, Default)]
pub struct ConjugateMetrics {
    /// `prior_curve` (a struct field).
    pub prior_curve: Vec<[f64; 2]>,
    /// `posterior_curve` (a struct field).
    pub posterior_curve: Vec<[f64; 2]>,
    /// `prior_mean` (a struct field).
    pub prior_mean: f64,
    /// `posterior_mean` (a struct field).
    pub posterior_mean: f64,
    /// `posterior_std` (a struct field).
    pub posterior_std: f64,
    /// `ci95` (a struct field).
    pub ci95: [f64; 2],
    /// `log_evidence` (a struct field).
    pub log_evidence: f64,
    /// `predictive_mean` (a struct field).
    pub predictive_mean: f64,
}

/// Interactive closed-form conjugate Bayesian inference workbench.
pub struct ConjugateUpdaterTool {
    pub(super) state: ConjugateUpdaterState,
    pub(super) metrics: ConjugateMetrics,
    pub(super) revision: u64,
    pub(super) callouts: CalloutManager,
}

impl Default for ConjugateUpdaterTool {
    fn default() -> Self {
        let mut tool = Self {
            state: ConjugateUpdaterState::default(),
            metrics: ConjugateMetrics::default(),
            revision: 1,
            callouts: CalloutManager::new(),
        };
        tool.recompute();
        tool
    }
}

impl ConjugateUpdaterTool {
    #[cfg(test)]
    #[must_use]
    /// Returns the latest conjugate-prior inference metrics.
    pub fn metrics(&self) -> &ConjugateMetrics {
        &self.metrics
    }

    pub(super) fn recompute(&mut self) {
        let s = &self.state;
        self.metrics = match s.model {
            0 => eval_beta_binomial(s),
            1 => eval_gamma_poisson(s),
            _ => eval_normal_normal(s),
        };
        self.revision = self.revision.wrapping_add(1);
    }
}

fn eval_beta_binomial(s: &ConjugateUpdaterState) -> ConjugateMetrics {
    let a = s.prior_a.max(0.2);
    let b = s.prior_b.max(0.2);
    let n = (s.obs_n.round() as u64).clamp(1, 500);
    let k = (s.obs_stat.round() as u64).min(n);
    let model = BetaBinomial::new(a, b).unwrap();
    let prior = model.posterior().unwrap();
    let updated = model.update(k, n).unwrap();
    let post = updated.posterior().unwrap();
    let prior_curve = sample_curve(&prior, 0.002, 0.998);
    let posterior_curve = sample_curve(&post, 0.002, 0.998);
    let ci = updated.credible_interval(0.95).unwrap();
    ConjugateMetrics {
        prior_curve,
        posterior_curve,
        prior_mean: prior.mean().unwrap_or(0.5),
        posterior_mean: updated.posterior_mean(),
        posterior_std: post.std_dev().unwrap_or(0.0),
        ci95: [ci.lower, ci.upper],
        log_evidence: model.log_marginal_likelihood(k, n).unwrap_or(0.0),
        predictive_mean: updated.posterior_predictive(1).mean,
    }
}

fn eval_gamma_poisson(s: &ConjugateUpdaterState) -> ConjugateMetrics {
    let a = s.prior_a.max(0.2);
    let b = s.prior_b.max(0.1);
    let events = (s.obs_stat.round() as u64).clamp(0, 500);
    let exposure = s.obs_n.clamp(1.0, 200.0);
    let model = GammaPoisson::new(a, b).unwrap();
    let prior = model.posterior().unwrap();
    let updated = model.update(events, exposure).unwrap();
    let post = updated.posterior().unwrap();
    let max_x = (prior.mean().unwrap_or(1.0) + 4.0 * prior.std_dev().unwrap_or(1.0))
        .max(post.mean().unwrap_or(1.0) + 4.0 * post.std_dev().unwrap_or(1.0))
        .max(2.0);
    let prior_curve = sample_curve(&prior, 0.01, max_x);
    let posterior_curve = sample_curve(&post, 0.01, max_x);
    let ci = updated.credible_interval(0.95).unwrap();
    ConjugateMetrics {
        prior_curve,
        posterior_curve,
        prior_mean: prior.mean().unwrap_or(1.0),
        posterior_mean: updated.posterior_mean(),
        posterior_std: post.std_dev().unwrap_or(0.0),
        ci95: [ci.lower, ci.upper],
        log_evidence: model
            .log_marginal_likelihood(events, exposure)
            .unwrap_or(0.0),
        predictive_mean: updated.posterior_predictive().mean,
    }
}

fn eval_normal_normal(s: &ConjugateUpdaterState) -> ConjugateMetrics {
    let mu0 = s.prior_a.clamp(-15.0, 15.0);
    let sig0 = s.prior_b.clamp(0.2, 10.0);
    let sig_obs = s.obs_sigma.clamp(0.2, 10.0);
    let n = (s.obs_n.round() as usize).clamp(1, 200);
    let xbar = s.obs_stat.clamp(-15.0, 15.0);
    let data = vec![xbar; n];
    let model = NormalNormal::new(mu0, sig0 * sig0, sig_obs * sig_obs).unwrap();
    let prior = model.posterior().unwrap();
    let updated = model.update(&data).unwrap();
    let post = updated.posterior().unwrap();
    let lo =
        (mu0 - 3.5 * sig0).min(post.mean().unwrap_or(0.0) - 4.0 * post.std_dev().unwrap_or(1.0));
    let hi =
        (mu0 + 3.5 * sig0).max(post.mean().unwrap_or(0.0) + 4.0 * post.std_dev().unwrap_or(1.0));
    let prior_curve = sample_curve(&prior, lo, hi);
    let posterior_curve = sample_curve(&post, lo, hi);
    let ci = updated.credible_interval(0.95).unwrap();
    ConjugateMetrics {
        prior_curve,
        posterior_curve,
        prior_mean: prior.mean().unwrap_or(mu0),
        posterior_mean: updated.posterior_mean(),
        posterior_std: post.std_dev().unwrap_or(sig0),
        ci95: [ci.lower, ci.upper],
        log_evidence: model.log_marginal_likelihood(&data).unwrap_or(0.0),
        predictive_mean: updated.posterior_predictive().mean,
    }
}

fn sample_curve<D: ContinuousDistribution>(dist: &D, x_min: f64, x_max: f64) -> Vec<[f64; 2]> {
    let steps = 160usize;
    let mut out = Vec::with_capacity(steps);
    for i in 0..steps {
        let t = i as f64 / (steps - 1) as f64;
        let x = x_min + t * (x_max - x_min);
        let y = dist.pdf(x);
        if y.is_finite() {
            out.push([x, y.min(12.0)]);
        }
    }
    out
}

impl InteractiveTool for ConjugateUpdaterTool {
    fn name(&self) -> &'static str {
        "Conjugate Bayesian Updater"
    }
    fn domain(&self) -> &'static str {
        "probability_bayesian"
    }
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        self.render_conjugate_inside(parent_ui);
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

impl crate::framework::ToolCapabilitiesMut for ConjugateUpdaterTool {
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

impl crate::framework::ToolPersistence for ConjugateUpdaterTool {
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
        let parsed: ConjugateUpdaterState =
            serde_json::from_str(json).map_err(|e| format!("Invalid conjugate state: {e}"))?;
        parsed.validate()?;
        self.state = parsed;
        self.recompute();
        Ok(())
    }
    fn clamp_parameters(&mut self) -> bool {
        self.state.model = self.state.model.min(2);
        self.state.prior_a = self.state.prior_a.clamp(-15.0, 40.0);
        self.state.prior_b = self.state.prior_b.clamp(0.1, 40.0);
        self.state.obs_stat = self.state.obs_stat.clamp(-15.0, 500.0);
        self.state.obs_n = self.state.obs_n.clamp(1.0, 500.0);
        self.state.obs_sigma = self.state.obs_sigma.clamp(0.2, 10.0);
        self.recompute();
        true
    }
}

impl crate::framework::ToolExporter for ConjugateUpdaterTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot()
    }
    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        vec![
            ("Prior Density".into(), self.metrics.prior_curve.clone()),
            (
                "Posterior Density".into(),
                self.metrics.posterior_curve.clone(),
            ),
        ]
    }
}

impl crate::framework::ToolChallengeHost for ConjugateUpdaterTool {
    fn observables(&self) -> Vec<(&'static str, f64)> {
        vec![
            ("prior_mean", self.metrics.prior_mean),
            ("posterior_mean", self.metrics.posterior_mean),
            ("posterior_std", self.metrics.posterior_std),
            ("log_evidence", self.metrics.log_evidence),
        ]
    }
    fn sync_callouts(&mut self, specs: &[CalloutSpec]) {
        self.callouts.sync_specs(specs);
    }
}
