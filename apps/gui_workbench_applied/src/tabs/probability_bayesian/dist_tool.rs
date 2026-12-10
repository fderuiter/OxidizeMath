//! Interactive Distribution Explorer tool backed by Tier 2 `engine_prob`.
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:engine_prob]

use crate::framework::{CalloutManager, CalloutSpec, ExportCapabilities, InteractiveTool};
use eframe::egui;
use oxidizemath::engine_prob::{
    Beta, Binomial, ContinuousDistribution, DiscreteDistribution, Gamma, Gpd, Normal, Poisson,
    StudentT, Weibull,
};
use oxidizemath::math_rng::OxidizeRng;
use serde::{Deserialize, Serialize};

/// Serializable state for [`DistributionExplorerTool`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DistExplorerState {
    /// Distribution family: 0=Normal, 1=Beta, 2=Gamma, 3=StudentT, 4=Weibull, 5=GPD, 6=Poisson, 7=Binomial.
    pub family: u8,
    /// Primary parameter (mean / alpha / df / shape / sigma / lambda / n).
    pub param1: f64,
    /// Secondary parameter (std_dev / beta / rate / scale / xi / p).
    pub param2: f64,
    /// Highlighted quantile probability $p \in (0.01, 0.99)$.
    pub quantile_p: f64,
    /// Deterministic `OxidizeRng` seed.
    pub seed: u64,
    /// Number of seeded Monte Carlo draws for empirical histogram overlay.
    pub n_samples: usize,
    /// Whether to plot CDF alongside PDF/PMF.
    pub show_cdf: bool,
}

impl Default for DistExplorerState {
    fn default() -> Self {
        Self {
            family: 0,
            param1: 0.0,
            param2: 1.2,
            quantile_p: 0.95,
            seed: 42,
            n_samples: 600,
            show_cdf: true,
        }
    }
}

impl DistExplorerState {
    pub(super) fn validate(&self) -> Result<(), String> {
        if !self.param1.is_finite() || !self.param2.is_finite() || !self.quantile_p.is_finite() {
            return Err("Distribution parameters must be finite.".into());
        }
        if self.family > 7 {
            return Err("Unknown distribution family index.".into());
        }
        if !(0.001..=0.999).contains(&self.quantile_p) {
            return Err("Quantile probability must lie in [0.001, 0.999].".into());
        }
        Ok(())
    }
}

/// Precomputed curves, histogram, and moments for [`DistributionExplorerTool`].
#[derive(Debug, Clone, Default)]
pub struct DistExplorerMetrics {
    /// Undocumented a struct field.
    pub pdf_curve: Vec<[f64; 2]>,
    /// Undocumented a struct field.
    pub cdf_curve: Vec<[f64; 2]>,
    /// Undocumented a struct field.
    pub hist_curve: Vec<[f64; 2]>,
    /// Undocumented a struct field.
    pub quantile_x: f64,
    /// Undocumented a struct field.
    pub analytical_mean: Option<f64>,
    /// Undocumented a struct field.
    pub analytical_std: Option<f64>,
    /// Undocumented a struct field.
    pub sample_mean: f64,
    /// Undocumented a struct field.
    pub sample_std: f64,
    /// Undocumented a struct field.
    pub is_discrete: bool,
}

/// Interactive probability distribution explorer workbench.
pub struct DistributionExplorerTool {
    pub(super) state: DistExplorerState,
    pub(super) metrics: DistExplorerMetrics,
    pub(super) revision: u64,
    pub(super) callouts: CalloutManager,
}

impl Default for DistributionExplorerTool {
    fn default() -> Self {
        let mut tool = Self {
            state: DistExplorerState::default(),
            metrics: DistExplorerMetrics::default(),
            revision: 1,
            callouts: CalloutManager::new(),
        };
        tool.recompute();
        tool
    }
}

impl DistributionExplorerTool {
    /// Returns the latest distribution explorer summary metrics.
    #[cfg(test)]
    #[must_use]
    pub fn metrics(&self) -> &DistExplorerMetrics {
        &self.metrics
    }

    pub(super) fn recompute(&mut self) {
        let s = &self.state;
        let n_draw = s.n_samples.clamp(50, 4000);
        let mut rng = OxidizeRng::new(s.seed);
        self.metrics = match s.family {
            0..=3 => eval_primary_continuous(s, n_draw, &mut rng),
            _ => eval_secondary_family(s, n_draw, &mut rng),
        };
        self.revision = self.revision.wrapping_add(1);
    }
}

fn eval_primary_continuous(
    s: &DistExplorerState,
    n_draw: usize,
    rng: &mut OxidizeRng,
) -> DistExplorerMetrics {
    match s.family {
        0 => eval_continuous(
            &Normal::new(s.param1, s.param2.max(0.05)).unwrap(),
            s.param1 - 4.0 * s.param2.max(0.05),
            s.param1 + 4.0 * s.param2.max(0.05),
            s.quantile_p,
            n_draw,
            rng,
        ),
        1 => eval_continuous(
            &Beta::new(s.param1.max(0.1), s.param2.max(0.1)).unwrap(),
            0.002,
            0.998,
            s.quantile_p,
            n_draw,
            rng,
        ),
        2 => {
            let a = s.param1.max(0.2);
            let b = s.param2.max(0.1);
            let upper = (a / b + 4.5 * a.sqrt() / b).max(2.0);
            eval_continuous(
                &Gamma::new(a, b).unwrap(),
                0.01,
                upper,
                s.quantile_p,
                n_draw,
                rng,
            )
        }
        _ => eval_continuous(
            &StudentT::new(s.param1.max(1.2)).unwrap(),
            -6.0,
            6.0,
            s.quantile_p,
            n_draw,
            rng,
        ),
    }
}

fn eval_secondary_family(
    s: &DistExplorerState,
    n_draw: usize,
    rng: &mut OxidizeRng,
) -> DistExplorerMetrics {
    match s.family {
        4 => {
            let k = s.param1.max(0.3);
            let lam = s.param2.max(0.1);
            eval_continuous(
                &Weibull::new(k, lam).unwrap(),
                0.01,
                (lam * 4.0).max(2.0),
                s.quantile_p,
                n_draw,
                rng,
            )
        }
        5 => {
            let sig = s.param1.max(0.1);
            let xi = s.param2.clamp(-0.3, 0.45);
            eval_continuous(
                &Gpd::new(sig, xi).unwrap(),
                0.0,
                (sig * 6.0).max(2.0),
                s.quantile_p,
                n_draw,
                rng,
            )
        }
        6 => eval_discrete(
            &Poisson::new(s.param1.clamp(0.2, 30.0)).unwrap(),
            ((s.param1.clamp(0.2, 30.0) + 4.0 * s.param1.max(1.0).sqrt()) as u64).clamp(8, 60),
            s.quantile_p,
            n_draw,
            rng,
        ),
        _ => {
            let n_trials = (s.param1.round() as u64).clamp(1, 50);
            let prob = s.param2.clamp(0.01, 0.99);
            eval_discrete(
                &Binomial::new(n_trials, prob).unwrap(),
                n_trials,
                s.quantile_p,
                n_draw,
                rng,
            )
        }
    }
}

fn eval_continuous<D: ContinuousDistribution>(
    dist: &D,
    x_min: f64,
    x_max: f64,
    q_p: f64,
    n_draw: usize,
    rng: &mut OxidizeRng,
) -> DistExplorerMetrics {
    let steps = 160usize;
    let mut pdf_curve = Vec::with_capacity(steps);
    let mut cdf_curve = Vec::with_capacity(steps);
    for i in 0..steps {
        let t = i as f64 / (steps - 1) as f64;
        let x = x_min + t * (x_max - x_min);
        let y = dist.pdf(x);
        if y.is_finite() {
            pdf_curve.push([x, y.min(10.0)]);
        }
        cdf_curve.push([x, dist.cdf(x)]);
    }
    let mut samples = vec![0.0; n_draw];
    dist.sample_slice_into(&mut samples, rng);
    let (sample_mean, sample_std) = sample_moments(&samples);
    let hist_curve = build_density_histogram(&samples, x_min, x_max, 24);
    DistExplorerMetrics {
        pdf_curve,
        cdf_curve,
        hist_curve,
        quantile_x: dist.quantile(q_p).unwrap_or(x_min),
        analytical_mean: dist.mean(),
        analytical_std: dist.std_dev(),
        sample_mean,
        sample_std,
        is_discrete: false,
    }
}

fn eval_discrete<D: DiscreteDistribution>(
    dist: &D,
    k_max: u64,
    q_p: f64,
    n_draw: usize,
    rng: &mut OxidizeRng,
) -> DistExplorerMetrics {
    let mut pdf_curve = Vec::with_capacity((k_max + 1) as usize);
    let mut cdf_curve = Vec::with_capacity((k_max + 1) as usize);
    for k in 0..=k_max {
        pdf_curve.push([k as f64, dist.pmf(k)]);
        cdf_curve.push([k as f64, dist.cdf(k)]);
    }
    let mut draws = vec![0_u64; n_draw];
    dist.sample_slice_into(&mut draws, rng);
    let samples: Vec<f64> = draws.iter().map(|&k| k as f64).collect();
    let (sample_mean, sample_std) = sample_moments(&samples);
    let mut counts = vec![0usize; (k_max + 1) as usize];
    for &k in &draws {
        if k <= k_max {
            counts[k as usize] += 1;
        }
    }
    let hist_curve = counts
        .iter()
        .enumerate()
        .map(|(k, &c)| [k as f64, c as f64 / n_draw as f64])
        .collect();
    DistExplorerMetrics {
        pdf_curve,
        cdf_curve,
        hist_curve,
        quantile_x: dist.quantile(q_p).unwrap_or(0) as f64,
        analytical_mean: dist.mean(),
        analytical_std: dist.std_dev(),
        sample_mean,
        sample_std,
        is_discrete: true,
    }
}

pub(super) fn sample_moments(samples: &[f64]) -> (f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let var = samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n.max(1.0);
    (mean, var.sqrt())
}

pub(super) fn build_density_histogram(
    samples: &[f64],
    x_min: f64,
    x_max: f64,
    bins: usize,
) -> Vec<[f64; 2]> {
    let span = (x_max - x_min).max(1e-6);
    let width = span / bins as f64;
    let mut counts = vec![0usize; bins];
    for &x in samples {
        if x >= x_min && x <= x_max {
            let idx = (((x - x_min) / width) as usize).min(bins - 1);
            counts[idx] += 1;
        }
    }
    let scale = 1.0 / (samples.len().max(1) as f64 * width);
    let mut pts = Vec::with_capacity(bins * 2);
    for (i, &c) in counts.iter().enumerate() {
        let x0 = x_min + i as f64 * width;
        let y = c as f64 * scale;
        pts.push([x0, y]);
        pts.push([x0 + width, y]);
    }
    pts
}

impl InteractiveTool for DistributionExplorerTool {
    fn name(&self) -> &'static str {
        "Distribution Explorer"
    }
    fn domain(&self) -> &'static str {
        "probability_bayesian"
    }
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        self.render_dist_inside(parent_ui);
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

impl crate::framework::ToolCapabilitiesMut for DistributionExplorerTool {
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

impl crate::framework::ToolPersistence for DistributionExplorerTool {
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
        let parsed: DistExplorerState =
            serde_json::from_str(json).map_err(|e| format!("Invalid distribution state: {e}"))?;
        parsed.validate()?;
        self.state = parsed;
        self.recompute();
        Ok(())
    }
    fn clamp_parameters(&mut self) -> bool {
        self.state.family = self.state.family.min(7);
        self.state.param1 = self.state.param1.clamp(-20.0, 50.0);
        self.state.param2 = self.state.param2.clamp(-0.3, 20.0);
        self.state.quantile_p = self.state.quantile_p.clamp(0.01, 0.99);
        self.state.n_samples = self.state.n_samples.clamp(50, 4000);
        self.recompute();
        true
    }
}

impl crate::framework::ToolExporter for DistributionExplorerTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot()
    }
    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        vec![
            ("PDF / PMF".into(), self.metrics.pdf_curve.clone()),
            ("CDF".into(), self.metrics.cdf_curve.clone()),
            (
                "Empirical Histogram".into(),
                self.metrics.hist_curve.clone(),
            ),
        ]
    }
}

impl crate::framework::ToolChallengeHost for DistributionExplorerTool {
    fn observables(&self) -> Vec<(&'static str, f64)> {
        vec![
            ("quantile_x", self.metrics.quantile_x),
            ("sample_mean", self.metrics.sample_mean),
            ("sample_std", self.metrics.sample_std),
        ]
    }
    fn sync_callouts(&mut self, specs: &[CalloutSpec]) {
        self.callouts.sync_specs(specs);
    }
}
