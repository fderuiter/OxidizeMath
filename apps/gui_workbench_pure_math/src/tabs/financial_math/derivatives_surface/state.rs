//! State persistence, theory metadata, and starter preset for [`super::DerivativesRoughVolTool`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::DerivativesRoughVolTool;
use crate::framework::InteractiveToolExt;
use oxidizemath::scientific_metadata::theory::{ParameterConstraint, TheoryDescribable};
use std::collections::HashMap;

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct DerivativesStatePayload {
    spot: f64,
    strike: f64,
    expiry: f64,
    rate: f64,
    base_vol: f64,
    hurst: f64,
    vol_of_vol: f64,
    rho: f64,
    heston_kappa: f64,
    barrier_level: f64,
    sabr_beta: f64,
    seed: u64,
}

impl DerivativesRoughVolTool {
    pub(super) fn save_state_json(&self) -> Option<String> {
        let payload = DerivativesStatePayload {
            spot: self.spot,
            strike: self.strike,
            expiry: self.expiry,
            rate: self.rate,
            base_vol: self.base_vol,
            hurst: self.hurst,
            vol_of_vol: self.vol_of_vol,
            rho: self.rho,
            heston_kappa: self.heston_kappa,
            barrier_level: self.barrier_level,
            sabr_beta: self.sabr_beta,
            seed: self.seed,
        };
        serde_json::to_string(&payload).ok()
    }

    pub(super) fn load_state_json(&mut self, state: &str) -> Result<(), String> {
        self.state_bounds().validate_json(state)?;
        let parsed: DerivativesStatePayload =
            serde_json::from_str(state).map_err(|e| format!("Invalid derivatives state: {e}"))?;
        if !(10.0..=500.0).contains(&parsed.spot)
            || !(10.0..=500.0).contains(&parsed.strike)
            || !(0.02..=5.0).contains(&parsed.expiry)
            || !(0.02..=0.48).contains(&parsed.hurst)
            || !(0.05..=2.0).contains(&parsed.vol_of_vol)
            || !(-0.99..=0.99).contains(&parsed.rho)
        {
            return Err("Derivatives parameters outside valid bounds".into());
        }
        self.spot = parsed.spot;
        self.strike = parsed.strike;
        self.expiry = parsed.expiry;
        self.rate = parsed.rate.clamp(-0.05, 0.25);
        self.base_vol = parsed.base_vol.clamp(0.05, 1.5);
        self.hurst = parsed.hurst;
        self.vol_of_vol = parsed.vol_of_vol;
        self.rho = parsed.rho;
        self.heston_kappa = parsed.heston_kappa.clamp(0.1, 10.0);
        self.barrier_level = parsed.barrier_level.clamp(10.0, 500.0);
        self.sabr_beta = parsed.sabr_beta.clamp(0.0, 1.0);
        self.seed = parsed.seed;
        self.recompute();
        Ok(())
    }
}

impl TheoryDescribable for DerivativesRoughVolTool {
    fn theory_description(&self) -> String {
        format!(
            "Rough Bergomi ($H = {:.2}$, Volterra FFT), Carr-Madan Heston FFT ($\\nu = {:.2}, \\rho = {:.2}$, Feller $2\\kappa\\theta/\\nu^2 = {:.2}$), and Hagan SABR implied-volatility smiles with safeguarded Halley-Brent inversion.",
            self.hurst, self.vol_of_vol, self.rho, self.feller_ratio
        )
    }

    fn phonetic_description(&self) -> String {
        "Derivatives pricing, Carr Madan Heston Fourier transform, Hagan SABR, and Rough Bergomi Volterra implied volatility surface".into()
    }

    fn theory_citation(&self) -> String {
        "Volatility is Rough (Gatheral, Jaisson & Rosenbaum, 2018, arXiv:1410.3394); Option Valuation Using FFT (Carr & Madan, 1999); Managing Smile Risk (Hagan et al., 2002)".into()
    }

    fn theory_parameters(&self) -> HashMap<String, ParameterConstraint> {
        let mut map = HashMap::new();
        map.insert(
            "hurst".into(),
            ParameterConstraint {
                min: 0.04,
                max: 0.46,
                step: 0.02,
            },
        );
        map.insert(
            "vol_of_vol".into(),
            ParameterConstraint {
                min: 0.15,
                max: 1.25,
                step: 0.05,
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
    "title": "Rough Bergomi Equity Skew (H=0.10)",
    "domain": "financial_math",
    "timestamp": "2026-12-07T00:00:00Z"
  },
  "config": {
    "spot": 100.0,
    "strike": 100.0,
    "expiry": 0.25,
    "rate": 0.045,
    "base_vol": 0.20,
    "hurst": 0.10,
    "vol_of_vol": 0.65,
    "rho": -0.70,
    "heston_kappa": 1.75,
    "barrier_level": 85.0,
    "sabr_beta": 1.0,
    "seed": 42
  }
}"#;

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "derivatives_rough_vol_starter",
        title: "Rough Bergomi & Heston Volatility Smile",
        description: "Compare Rough Bergomi (H=0.10) power-law skew against Carr-Madan Heston FFT, Hagan SABR, and CRR American trees.",
        category: "Derivatives & Rough Volatility",
        icon: "📈",
        domain: "financial_math",
        tool_name: Some("DerivativesRoughVolTool"),
        preset_generator: || STARTER_PRESET_JSON,
    }
}

// [cite:quantitative_finance]
