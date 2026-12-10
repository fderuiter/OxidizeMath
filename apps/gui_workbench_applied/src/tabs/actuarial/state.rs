#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use serde::{Deserialize, Serialize};

/// Maximum permitted CSV/JSON import payload size (2 MiB).
pub const MAX_IMPORT_BYTES: usize = 2 * 1024 * 1024;

/// Active actuarial analysis lens inside the Actuarial Workbench.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ActuarialView {
    #[default]
    /// `LifeAndThiele` (a variant).
    LifeAndThiele,
    /// `PanjerAndRuin` (a variant).
    PanjerAndRuin,
    /// `ChainLadderCredibility` (a variant).
    ChainLadderCredibility,
    /// `GpdAndTailCopulas` (a variant).
    GpdAndTailCopulas,
}

impl ActuarialView {
    /// `ALL` (an associated constant).
    pub const ALL: [Self; 4] = [
        Self::LifeAndThiele,
        Self::PanjerAndRuin,
        Self::ChainLadderCredibility,
        Self::GpdAndTailCopulas,
    ];

    /// `label` (a method).
    pub fn label(self) -> &'static str {
        match self {
            Self::LifeAndThiele => "Life & Thiele",
            Self::PanjerAndRuin => "Panjer & Ruin",
            Self::ChainLadderCredibility => "Chain-Ladder & Credibility",
            Self::GpdAndTailCopulas => "GPD & Tail Copulas",
        }
    }
}

/// Serializable state for the Actuarial Science Workbench (`#tab=actuarial`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActuarialState {
    /// `view` (a struct field).
    pub view: ActuarialView,
    // Life & Thiele (SOA SULT defaults)
    /// `issue_age` (a struct field).
    pub issue_age: usize,
    /// `duration` (a struct field).
    pub duration: usize,
    /// `face_benefit` (a struct field).
    pub face_benefit: f64,
    /// `interest_rate` (a struct field).
    pub interest_rate: f64,
    /// `gm_a` (a struct field).
    pub gm_a: f64,
    /// `gm_b` (a struct field).
    pub gm_b: f64,
    /// `gm_c` (a struct field).
    pub gm_c: f64,
    // Panjer & Ruin
    /// `poisson_lambda` (a struct field).
    pub poisson_lambda: f64,
    /// `pareto_alpha` (a struct field).
    pub pareto_alpha: f64,
    /// `pareto_scale` (a struct field).
    pub pareto_scale: f64,
    /// `safety_loading` (a struct field).
    pub safety_loading: f64,
    /// `initial_surplus` (a struct field).
    pub initial_surplus: f64,
    /// `xl_deductible` (a struct field).
    pub xl_deductible: f64,
    /// `xl_limit` (a struct field).
    pub xl_limit: f64,
    // Chain-Ladder & Credibility
    /// `triangle_scale` (a struct field).
    pub triangle_scale: f64,
    /// `cred_exposure` (a struct field).
    pub cred_exposure: f64,
    /// `cred_class_mean` (a struct field).
    pub cred_class_mean: f64,
    /// `cred_collective_mean` (a struct field).
    pub cred_collective_mean: f64,
    /// `cred_k` (a struct field).
    pub cred_k: f64,
    // GPD & Tail Copulas
    /// `gpd_threshold` (a struct field).
    pub gpd_threshold: f64,
    /// `gpd_xi` (a struct field).
    pub gpd_xi: f64,
    /// `gpd_beta` (a struct field).
    pub gpd_beta: f64,
    /// `gpd_exceedance_rate` (a struct field).
    pub gpd_exceedance_rate: f64,
    /// `copula_rho` (a struct field).
    pub copula_rho: f64,
    /// `copula_dim` (a struct field).
    pub copula_dim: usize,
    /// `copula_q` (a struct field).
    pub copula_q: f64,
    /// `copula_t_nu` (a struct field).
    pub copula_t_nu: f64,
}

impl Default for ActuarialState {
    fn default() -> Self {
        Self {
            view: ActuarialView::LifeAndThiele,
            issue_age: 35,
            duration: 20,
            face_benefit: 1_000_000.0,
            interest_rate: 0.05,
            gm_a: 0.00022,
            gm_b: 2.7e-6,
            gm_c: 1.124,
            poisson_lambda: 2.0,
            pareto_alpha: 3.0,
            pareto_scale: 2.0,
            safety_loading: 0.25,
            initial_surplus: 76.0,
            xl_deductible: 2.0,
            xl_limit: 4.0,
            triangle_scale: 1.0,
            cred_exposure: 20.0,
            cred_class_mean: 2_500.0,
            cred_collective_mean: 500.0,
            cred_k: 100.0,
            gpd_threshold: 10.0,
            gpd_xi: 0.40,
            gpd_beta: 8.0,
            gpd_exceedance_rate: 0.20,
            copula_rho: 0.45,
            copula_dim: 4,
            copula_q: 0.005,
            copula_t_nu: 4.0,
        }
    }
}

impl ActuarialState {
    /// Checks that all floating-point parameters are finite (`FiniteStateGuard`).
    pub fn has_finite_parameters(&self) -> bool {
        [
            self.face_benefit,
            self.interest_rate,
            self.gm_a,
            self.gm_b,
            self.gm_c,
            self.poisson_lambda,
            self.pareto_alpha,
            self.pareto_scale,
            self.safety_loading,
            self.initial_surplus,
            self.xl_deductible,
            self.xl_limit,
            self.triangle_scale,
            self.cred_exposure,
            self.cred_class_mean,
            self.cred_collective_mean,
            self.cred_k,
            self.gpd_threshold,
            self.gpd_xi,
            self.gpd_beta,
            self.gpd_exceedance_rate,
            self.copula_rho,
            self.copula_q,
            self.copula_t_nu,
        ]
        .iter()
        .all(|v| v.is_finite())
    }

    /// Validates parameter ranges before accepting deserialized or imported state.
    pub fn validate(&self) -> Result<(), crate::GuiError> {
        if !self.has_finite_parameters() {
            return Err("Actuarial parameters must all be finite".into());
        }
        if self.issue_age > 95 || self.duration == 0 || self.issue_age + self.duration > 110 {
            return Err("Issue age and duration must stay within [0, 110]".into());
        }
        if !(1_000.0..=100_000_000.0).contains(&self.face_benefit)
            || !(0.001..=0.25).contains(&self.interest_rate)
            || !(0.0..=0.05).contains(&self.gm_a)
            || !(1e-8..=0.01).contains(&self.gm_b)
            || !(1.01..=1.30).contains(&self.gm_c)
        {
            return Err("Life mortality or interest parameter out of bounds".into());
        }
        if !(0.1..=20.0).contains(&self.poisson_lambda)
            || !(1.1..=12.0).contains(&self.pareto_alpha)
            || !(0.1..=25.0).contains(&self.pareto_scale)
            || !(0.02..=2.0).contains(&self.safety_loading)
            || !(1.0..=200.0).contains(&self.initial_surplus)
        {
            return Err("Risk or ruin parameter out of bounds".into());
        }
        if !(0.01..=1000.0).contains(&self.triangle_scale)
            || !(0.1..=10_000.0).contains(&self.cred_exposure)
            || !(0.1..=10_000.0).contains(&self.cred_k)
            || !(-0.4..=0.85).contains(&self.gpd_xi)
            || !(0.1..=100.0).contains(&self.gpd_beta)
            || !(0.005..=1.0).contains(&self.gpd_exceedance_rate)
            || !(0.01..=0.95).contains(&self.copula_rho)
            || !(2..=12).contains(&self.copula_dim)
            || !(0.0005..=0.20).contains(&self.copula_q)
            || !(2.0..=30.0).contains(&self.copula_t_nu)
        {
            return Err("Reserving, GPD, or copula parameter out of bounds".into());
        }
        Ok(())
    }
}

// [cite:actuarial_mathematics]
