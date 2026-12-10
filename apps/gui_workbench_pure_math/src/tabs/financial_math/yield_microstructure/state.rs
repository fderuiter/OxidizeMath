//! Serialization, theory metadata, and starter preset for [`super::YieldMicrostructureTool`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::YieldMicrostructureTool;
use crate::framework::InteractiveToolExt;
use oxidizemath::scientific_metadata::theory::{ParameterConstraint, TheoryDescribable};
use std::collections::HashMap;

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct YieldMicroState {
    short_rate: f64,
    kappa: f64,
    theta: f64,
    rate_sigma: f64,
    hw_long_forward: f64,
    hawkes_mu: f64,
    hawkes_alpha: f64,
    hawkes_beta: f64,
    risk_aversion: f64,
    mid_vol: f64,
    arrival_kappa: f64,
    horizon: f64,
    initial_shares: f64,
    seed: u64,
}

impl YieldMicrostructureTool {
    pub(super) fn save_state_json(&self) -> Option<String> {
        let s = YieldMicroState {
            short_rate: self.short_rate,
            kappa: self.kappa,
            theta: self.theta,
            rate_sigma: self.rate_sigma,
            hw_long_forward: self.hw_long_forward,
            hawkes_mu: self.hawkes_mu,
            hawkes_alpha: self.hawkes_alpha,
            hawkes_beta: self.hawkes_beta,
            risk_aversion: self.risk_aversion,
            mid_vol: self.mid_vol,
            arrival_kappa: self.arrival_kappa,
            horizon: self.horizon,
            initial_shares: self.initial_shares,
            seed: self.seed,
        };
        serde_json::to_string(&s).ok()
    }

    pub(super) fn load_state_json(&mut self, state: &str) -> Result<(), String> {
        self.state_bounds().validate_json(state)?;
        let s: YieldMicroState = serde_json::from_str(state).map_err(|e| e.to_string())?;
        self.short_rate = s.short_rate.clamp(-0.02, 0.25);
        self.kappa = s.kappa.clamp(0.05, 5.0);
        self.theta = s.theta.clamp(0.001, 0.20);
        self.rate_sigma = s.rate_sigma.clamp(0.001, 0.50);
        self.hw_long_forward = s.hw_long_forward.clamp(0.0, 0.25);
        self.hawkes_mu = s.hawkes_mu.clamp(0.1, 10.0);
        self.hawkes_alpha = s.hawkes_alpha.clamp(0.0, 1.8);
        self.hawkes_beta = s.hawkes_beta.clamp(0.2, 10.0);
        self.risk_aversion = s.risk_aversion.clamp(0.01, 1.0);
        self.mid_vol = s.mid_vol.clamp(0.05, 3.0);
        self.arrival_kappa = s.arrival_kappa.clamp(0.1, 10.0);
        self.horizon = s.horizon.clamp(1.0, 60.0);
        self.initial_shares = s.initial_shares.clamp(100.0, 1_000_000.0);
        self.seed = s.seed;
        self.recompute();
        Ok(())
    }
}

impl TheoryDescribable for YieldMicrostructureTool {
    fn theory_description(&self) -> String {
        format!(
            "Affine Vasicek, positivity-preserving CIR (Feller $2\\kappa\\theta/\\sigma^2 = {:.2}$), and 1-factor Hull-White yield curves coupled with Ogata-thinned bivariate Hawkes order flow (branching $\\rho = {:.2}$), discrete L2 order book depth, Avellaneda-Stoikov market making, and Almgren-Chriss execution.",
            self.feller_ratio, self.hawkes_branching
        )
    }

    fn phonetic_description(&self) -> String {
        "Affine Vasicek, Cox Ingersoll Ross, and Hull White yield curves with Hawkes order book microstructure, Avellaneda Stoikov quoting, and Almgren Chriss execution".into()
    }

    fn theory_citation(&self) -> String {
        "Cox, Ingersoll & Ross (1985, https://doi.org/10.2307/1911242); Hull & White (1990); Ogata (1981); Avellaneda & Stoikov (2008); Almgren & Chriss (2001)".into()
    }

    fn theory_parameters(&self) -> HashMap<String, ParameterConstraint> {
        let mut map = HashMap::new();
        map.insert(
            "hawkes_alpha".into(),
            ParameterConstraint {
                min: 0.05,
                max: 1.40,
                step: 0.05,
            },
        );
        map.insert(
            "risk_aversion".into(),
            ParameterConstraint {
                min: 0.02,
                max: 0.60,
                step: 0.02,
            },
        );
        map
    }

    fn available_descriptions(&self) -> HashMap<String, String> {
        HashMap::new()
    }
}

const STARTER_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "CIR Yield Curve & Hawkes Order Flow",
    "domain": "financial_math",
    "timestamp": "2026-12-07T00:00:00Z"
  },
  "config": {
    "short_rate": 0.042,
    "kappa": 0.65,
    "theta": 0.048,
    "rate_sigma": 0.09,
    "hw_long_forward": 0.052,
    "hawkes_mu": 1.8,
    "hawkes_alpha": 0.55,
    "hawkes_beta": 2.2,
    "risk_aversion": 0.12,
    "mid_vol": 0.45,
    "arrival_kappa": 1.5,
    "horizon": 10.0,
    "initial_shares": 10000.0,
    "seed": 42
  }
}"#;

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "yield_microstructure_starter",
        title: "CIR Yield Curve & Hawkes Microstructure",
        description: "Compare Vasicek, CIR, and Hull-White term structures alongside a bivariate Hawkes L2 order book and Avellaneda-Stoikov market maker.",
        category: "Yield Curves & Microstructure",
        icon: "📊",
        domain: "financial_math",
        tool_name: Some("YieldMicrostructureTool"),
        preset_generator: || STARTER_PRESET_JSON,
    }
}

// [cite:quantitative_finance]
