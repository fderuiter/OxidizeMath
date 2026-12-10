#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use serde::{Deserialize, Serialize};

/// Maximum player count supported by exact `shapley_values`.
pub const SHAPLEY_MAX_PLAYERS: usize = 20;

/// Active Economics workbench model view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum EconomicsView {
    #[default]
    Econometrics,
    Macroeconomics,
    SocialChoice,
    TimeSeries,
}

impl EconomicsView {
    pub const ALL: [Self; 4] = [
        Self::Econometrics,
        Self::Macroeconomics,
        Self::SocialChoice,
        Self::TimeSeries,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Econometrics => "Econometrics",
            Self::Macroeconomics => "Macroeconomics",
            Self::SocialChoice => "Social Choice",
            Self::TimeSeries => "Time Series",
        }
    }
}

/// Covariance estimator choice for Econometrics regressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CovEstimatorChoice {
    Classical,
    Hc0,
    Hc1,
    Hc2,
    #[default]
    Hc3,
    NeweyWest,
}

impl CovEstimatorChoice {
    pub const ALL: [Self; 6] = [
        Self::Classical,
        Self::Hc0,
        Self::Hc1,
        Self::Hc2,
        Self::Hc3,
        Self::NeweyWest,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Classical => "Classical OLS",
            Self::Hc0 => "White HC0",
            Self::Hc1 => "White HC1",
            Self::Hc2 => "Leverage HC2",
            Self::Hc3 => "Jackknife HC3",
            Self::NeweyWest => "Newey-West HAC",
        }
    }
}

/// Serializable state for the Economics Workbench (`#tab=economics`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EconomicsState {
    pub view: EconomicsView,
    // Econometrics
    pub sample_size: usize,
    pub true_slope: f64,
    pub noise_std: f64,
    pub endogeneity: f64,
    pub did_effect: f64,
    pub cov_choice: CovEstimatorChoice,
    // Macroeconomics
    pub dsge_taylor_phi: f64,
    pub dsge_persistence: f64,
    pub aiyagari_beta: f64,
    pub aiyagari_sigma: f64,
    pub aiyagari_alpha: f64,
    pub aiyagari_delta: f64,
    // Social Choice
    pub voter_count: usize,
    pub polarization: f64,
    pub shapley_players: usize,
    pub matching_pairs: usize,
    // Time Series
    pub ts_length: usize,
    pub var_lag: usize,
    pub irf_horizon: usize,
    pub var_persistence: f64,
    pub garch_alpha: f64,
    pub garch_beta: f64,
}

impl Default for EconomicsState {
    fn default() -> Self {
        Self {
            view: EconomicsView::Econometrics,
            sample_size: 48,
            true_slope: 2.2,
            noise_std: 0.65,
            endogeneity: 0.35,
            did_effect: 1.8,
            cov_choice: CovEstimatorChoice::Hc3,
            dsge_taylor_phi: 1.5,
            dsge_persistence: 0.75,
            aiyagari_beta: 0.94,
            aiyagari_sigma: 2.0,
            aiyagari_alpha: 0.36,
            aiyagari_delta: 0.08,
            voter_count: 25,
            polarization: 0.35,
            shapley_players: 4,
            matching_pairs: 4,
            ts_length: 96,
            var_lag: 2,
            irf_horizon: 12,
            var_persistence: 0.65,
            garch_alpha: 0.12,
            garch_beta: 0.78,
        }
    }
}

impl EconomicsState {
    /// Checks that all floating-point parameters are finite.
    pub fn has_finite_parameters(&self) -> bool {
        [
            self.true_slope,
            self.noise_std,
            self.endogeneity,
            self.did_effect,
            self.dsge_taylor_phi,
            self.dsge_persistence,
            self.aiyagari_beta,
            self.aiyagari_sigma,
            self.aiyagari_alpha,
            self.aiyagari_delta,
            self.polarization,
            self.var_persistence,
            self.garch_alpha,
            self.garch_beta,
        ]
        .iter()
        .all(|v| v.is_finite())
    }

    /// Validates parameter ranges before accepting deserialized or imported state.
    pub fn validate(&self) -> Result<(), crate::GuiError> {
        if !self.has_finite_parameters() {
            return Err("Economics parameters must all be finite".into());
        }
        if !(20..=200).contains(&self.sample_size)
            || !(-10.0..=10.0).contains(&self.true_slope)
            || !(0.05..=5.0).contains(&self.noise_std)
            || !(-0.9..=0.9).contains(&self.endogeneity)
            || !(-10.0..=10.0).contains(&self.did_effect)
        {
            return Err("Econometrics parameter out of valid bounds".into());
        }
        if !(0.4..=3.5).contains(&self.dsge_taylor_phi)
            || !(0.05..=0.95).contains(&self.dsge_persistence)
            || !(0.85..=0.985).contains(&self.aiyagari_beta)
            || !(0.5..=5.0).contains(&self.aiyagari_sigma)
            || !(0.15..=0.60).contains(&self.aiyagari_alpha)
            || !(0.02..=0.25).contains(&self.aiyagari_delta)
        {
            return Err("Macroeconomics parameter out of valid bounds".into());
        }
        if !(2..=SHAPLEY_MAX_PLAYERS).contains(&self.shapley_players) {
            return Err(crate::GuiError::from(format!(
                "Shapley player count {} exceeds limit [2, {SHAPLEY_MAX_PLAYERS}]",
                self.shapley_players
            )));
        }
        if !(5..=100).contains(&self.voter_count)
            || !(0.0..=1.0).contains(&self.polarization)
            || !(2..=8).contains(&self.matching_pairs)
        {
            return Err("Social Choice parameter out of valid bounds".into());
        }
        if !(40..=240).contains(&self.ts_length)
            || !(1..=4).contains(&self.var_lag)
            || !(4..=24).contains(&self.irf_horizon)
            || !(0.1..=0.92).contains(&self.var_persistence)
            || !(0.01..=0.40).contains(&self.garch_alpha)
            || !(0.10..=0.92).contains(&self.garch_beta)
            || (self.garch_alpha + self.garch_beta >= 0.99)
        {
            return Err("Time Series parameter out of valid bounds".into());
        }
        Ok(())
    }
}

// [cite:economics]
