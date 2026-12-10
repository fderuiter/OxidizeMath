//! Interactive Derivatives, Implied Volatility Surface & Rough Volatility Workbench.
//!
//! Compares Rough Bergomi ($H < 0.5$ hybrid Volterra FFT), Carr-Madan Heston FFT, Hagan SABR,
//! and Black-Scholes flat implied-volatility smiles alongside American CRR trees, analytical
//! barriers, geometric Asians, Halley-Brent IV inversion, and a 2D ATM-skew parameter atlas.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

pub mod atlas;
mod plots;
mod state;
#[cfg(test)]
mod tests;

pub use atlas::{RoughVolSkewCartographer, DERIVATIVES_ATLAS_AXIS_PAIRS};

use crate::async_sim::atlas::{AtlasTeleportEvent, RegimeCartographer};
use crate::framework::{CalloutManager, ExportCapabilities, InteractiveTool};
use crate::web_io::PlatformInstant;
use eframe::egui;
use egui_plot::PlotPoint;
use oxidizemath::finance::black_scholes::{black_scholes_merton, BlackScholesParams, OptionType};
use oxidizemath::finance::implied_vol::{
    implied_volatility_halley_brent, ImpliedVolConfig, OptionContract,
};
use oxidizemath::finance::options::{
    barrier_option_price, crr_binomial_price_into, geometric_asian_price, BarrierType,
    ExerciseStyle,
};
use oxidizemath::finance::rough_vol::{
    rough_bergomi_smile_into, volterra_fft_buf_len, RoughBergomiParams, RoughSmileConfig,
    RoughVolWorkspace,
};
use oxidizemath::finance::vol_surface::{
    heston_carr_madan_fft_into, heston_smile_iv_into, sabr_implied_volatility, CarrMadanConfig,
    HestonParams, MarketContext, SabrParams,
};

pub(super) const SMILE_GRID_LEN: usize = 21;
pub(super) const VOLTERRA_STEPS: usize = 32;
pub(super) const CARR_MADAN_FFT_N: usize = 512;

/// Interactive quantitative derivatives and rough volatility surface workbench.
pub struct DerivativesRoughVolTool {
    pub(super) spot: f64,
    pub(super) strike: f64,
    pub(super) expiry: f64,
    pub(super) rate: f64,
    pub(super) dividend_yield: f64,
    pub(super) base_vol: f64,
    pub(super) hurst: f64,
    pub(super) vol_of_vol: f64,
    pub(super) rho: f64,
    pub(super) heston_kappa: f64,
    pub(super) barrier_level: f64,
    pub(super) sabr_beta: f64,
    pub(super) mc_paths: usize,
    pub(super) seed: u64,

    pub(super) bsm_call: f64,
    pub(super) bsm_put: f64,
    pub(super) amer_put_crr: f64,
    pub(super) barrier_down_out_call: f64,
    pub(super) geo_asian_call: f64,
    pub(super) recovered_iv: f64,
    pub(super) feller_ratio: f64,
    pub(super) atm_skew: f64,
    pub(super) last_compute_ms: f64,
    pub(super) last_error: Option<String>,

    pub(super) rbergomi_pts: Vec<PlotPoint>,
    pub(super) heston_pts: Vec<PlotPoint>,
    pub(super) sabr_pts: Vec<PlotPoint>,
    pub(super) bs_flat_pts: Vec<PlotPoint>,
    pub(super) callout_manager: CalloutManager,

    dw_buf: [f64; VOLTERRA_STEPS],
    dw_sing_buf: [f64; VOLTERRA_STEPS],
    volterra_buf: [f64; VOLTERRA_STEPS],
    fft_a_buf: Vec<f64>,
    fft_b_buf: Vec<f64>,
    heston_fft_buf: Vec<f64>,
    crr_scratch: [f64; 129],
}

impl Default for DerivativesRoughVolTool {
    fn default() -> Self {
        let vbuf = volterra_fft_buf_len(VOLTERRA_STEPS);
        let mut tool = Self {
            spot: 100.0,
            strike: 100.0,
            expiry: 0.25,
            rate: 0.045,
            dividend_yield: 0.0,
            base_vol: 0.20,
            hurst: 0.10,
            vol_of_vol: 0.65,
            rho: -0.70,
            heston_kappa: 1.75,
            barrier_level: 85.0,
            sabr_beta: 1.0,
            mc_paths: 96,
            seed: 42,
            bsm_call: 0.0,
            bsm_put: 0.0,
            amer_put_crr: 0.0,
            barrier_down_out_call: 0.0,
            geo_asian_call: 0.0,
            recovered_iv: 0.20,
            feller_ratio: 0.33,
            atm_skew: 0.0,
            last_compute_ms: 0.0,
            last_error: None,
            rbergomi_pts: Vec::with_capacity(SMILE_GRID_LEN),
            heston_pts: Vec::with_capacity(SMILE_GRID_LEN),
            sabr_pts: Vec::with_capacity(SMILE_GRID_LEN),
            bs_flat_pts: Vec::with_capacity(SMILE_GRID_LEN),
            callout_manager: CalloutManager::new(),
            dw_buf: [0.0; VOLTERRA_STEPS],
            dw_sing_buf: [0.0; VOLTERRA_STEPS],
            volterra_buf: [0.0; VOLTERRA_STEPS],
            fft_a_buf: vec![0.0; vbuf],
            fft_b_buf: vec![0.0; vbuf],
            heston_fft_buf: vec![0.0; 2 * CARR_MADAN_FFT_N],
            crr_scratch: [0.0; 129],
        };
        tool.recompute();
        tool
    }
}

impl DerivativesRoughVolTool {
    /// Recomputes European/American/Barrier/Asian prices, Halley-Brent IV, and all volatility smiles.
    pub fn recompute(&mut self) {
        let start = PlatformInstant::now();
        self.last_error = None;
        self.recompute_contract_prices();
        self.recompute_smiles();
        self.last_compute_ms = start.elapsed().as_secs_f64() * 1000.0;
    }

    fn recompute_contract_prices(&mut self) {
        let Ok(bsm_p) = BlackScholesParams::with_dividend_yield(
            self.spot,
            self.strike,
            self.rate,
            self.dividend_yield,
            self.base_vol,
            self.expiry,
        ) else {
            self.last_error = Some("Invalid Black-Scholes contract parameters".into());
            return;
        };
        let pair = black_scholes_merton(&bsm_p);
        self.bsm_call = pair.call.price;
        self.bsm_put = pair.put.price;
        self.amer_put_crr = crr_binomial_price_into(
            &bsm_p,
            OptionType::Put,
            ExerciseStyle::American,
            128,
            &mut self.crr_scratch,
        )
        .unwrap_or(self.bsm_put);
        self.barrier_down_out_call = barrier_option_price(
            &bsm_p,
            OptionType::Call,
            self.barrier_level,
            BarrierType::DownAndOut,
        )
        .unwrap_or(0.0);
        self.geo_asian_call = geometric_asian_price(&bsm_p, OptionType::Call);
        let contract = OptionContract {
            spot: self.spot,
            strike: self.strike,
            rate: self.rate,
            dividend_yield: self.dividend_yield,
            time_to_expiry: self.expiry,
            option_type: OptionType::Call,
        };
        self.recovered_iv =
            implied_volatility_halley_brent(self.bsm_call, &contract, &ImpliedVolConfig::default())
                .map_or(self.base_vol, |r| r.volatility);
    }

    fn recompute_smiles(&mut self) {
        self.rbergomi_pts.clear();
        self.heston_pts.clear();
        self.sabr_pts.clear();
        self.bs_flat_pts.clear();

        let mut log_k = [0.0_f64; SMILE_GRID_LEN];
        let mut strikes = [0.0_f64; SMILE_GRID_LEN];
        for i in 0..SMILE_GRID_LEN {
            let k_log = -0.35 + 0.70 * (i as f64) / ((SMILE_GRID_LEN - 1) as f64);
            log_k[i] = k_log;
            strikes[i] = self.spot * k_log.exp();
            self.bs_flat_pts
                .push(PlotPoint::new(k_log, self.base_vol * 100.0));
        }

        let v0 = self.base_vol * self.base_vol;
        self.recompute_heston_smile(v0, &log_k, &strikes);
        self.recompute_sabr_smile(&log_k, &strikes);
        self.recompute_rbergomi_smile(v0, &log_k, &strikes);
    }

    fn recompute_heston_smile(
        &mut self,
        v0: f64,
        log_k: &[f64; SMILE_GRID_LEN],
        strikes: &[f64; SMILE_GRID_LEN],
    ) {
        let mkt = MarketContext {
            spot: self.spot,
            rate: self.rate,
            dividend_yield: self.dividend_yield,
            expiry: self.expiry,
        };
        if let Ok(hp) = HestonParams::try_new(v0, self.heston_kappa, v0, self.vol_of_vol, self.rho)
        {
            self.feller_ratio = hp.feller_ratio();
            let cm_cfg = CarrMadanConfig {
                fft_size: CARR_MADAN_FFT_N,
                eta: 0.25,
                alpha: 1.5,
            };
            let mut prices = [0.0_f64; SMILE_GRID_LEN];
            let mut ivs = [0.0_f64; SMILE_GRID_LEN];
            if heston_carr_madan_fft_into(
                &hp,
                &mkt,
                strikes,
                &cm_cfg,
                &mut self.heston_fft_buf,
                &mut prices,
            )
            .is_ok()
            {
                heston_smile_iv_into(&mkt, strikes, &prices, &mut ivs);
                for i in 0..SMILE_GRID_LEN {
                    if ivs[i].is_finite() {
                        self.heston_pts
                            .push(PlotPoint::new(log_k[i], ivs[i] * 100.0));
                    }
                }
            }
        }
    }

    fn recompute_sabr_smile(
        &mut self,
        log_k: &[f64; SMILE_GRID_LEN],
        strikes: &[f64; SMILE_GRID_LEN],
    ) {
        let fwd = self.spot * ((self.rate - self.dividend_yield) * self.expiry).exp();
        let sabr_alpha = self.base_vol * fwd.powf(1.0 - self.sabr_beta);
        if let Ok(sp) = SabrParams::try_new(
            sabr_alpha,
            self.sabr_beta,
            self.rho.clamp(-0.99, 0.99),
            self.vol_of_vol,
        ) {
            for i in 0..SMILE_GRID_LEN {
                if let Ok(iv) = sabr_implied_volatility(&sp, fwd, strikes[i], self.expiry) {
                    if iv.is_finite() {
                        self.sabr_pts.push(PlotPoint::new(log_k[i], iv * 100.0));
                    }
                }
            }
        }
    }

    fn recompute_rbergomi_smile(
        &mut self,
        v0: f64,
        log_k: &[f64; SMILE_GRID_LEN],
        strikes: &[f64; SMILE_GRID_LEN],
    ) {
        if let Ok(rb) = RoughBergomiParams::try_new(v0, self.vol_of_vol * 2.0, self.rho, self.hurst)
        {
            let rcfg = RoughSmileConfig {
                spot: self.spot,
                rate: self.rate,
                expiry: self.expiry,
                steps: VOLTERRA_STEPS,
                paths: self.mc_paths,
                seed: self.seed,
            };
            let mut accum = [0.0_f64; SMILE_GRID_LEN];
            let mut rb_ivs = [0.0_f64; SMILE_GRID_LEN];
            let mut ws = RoughVolWorkspace {
                dw: &mut self.dw_buf,
                dw_sing: &mut self.dw_sing_buf,
                volterra: &mut self.volterra_buf,
                fft_a: &mut self.fft_a_buf,
                fft_b: &mut self.fft_b_buf,
            };
            if rough_bergomi_smile_into(&rb, &rcfg, strikes, &mut ws, &mut accum, &mut rb_ivs)
                .is_ok()
            {
                for i in 0..SMILE_GRID_LEN {
                    if rb_ivs[i].is_finite() {
                        self.rbergomi_pts
                            .push(PlotPoint::new(log_k[i], rb_ivs[i] * 100.0));
                    }
                }
                let mid = SMILE_GRID_LEN / 2;
                let dk = log_k[mid + 1] - log_k[mid - 1];
                self.atm_skew = ((rb_ivs[mid + 1] - rb_ivs[mid - 1]) / dk).abs();
            }
        }
    }
}

impl InteractiveTool for DerivativesRoughVolTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn name(&self) -> &'static str {
        "Derivatives & Rough Volatility"
    }
    fn domain(&self) -> &'static str {
        "financial_math"
    }
    fn show_inside(&mut self, ui: &mut egui::Ui) {
        self.render_workspace(ui);
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            atlas: Some(self),
            challenge: Some(self),
            exporter: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for DerivativesRoughVolTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn atlas_mut(&mut self) -> Option<&mut dyn crate::framework::ToolAtlasProvider> {
        Some(self)
    }
    fn challenge_mut(&mut self) -> Option<&mut dyn crate::framework::ToolChallengeHost> {
        Some(self)
    }
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for DerivativesRoughVolTool {
    fn has_finite_parameters(&self) -> bool {
        self.spot.is_finite()
            && self.strike.is_finite()
            && self.expiry.is_finite()
            && self.hurst.is_finite()
            && self.vol_of_vol.is_finite()
    }
    fn state_revision(&self) -> u64 {
        crate::framework::hash_state_revision(&(
            self.spot,
            self.strike,
            self.expiry,
            self.rate,
            self.base_vol,
            self.hurst,
            self.vol_of_vol,
            self.rho,
            self.heston_kappa,
            self.barrier_level,
            self.sabr_beta,
            self.seed,
        ))
    }

    fn save_state(&self) -> Option<String> {
        self.save_state_json()
    }
    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        (self.load_state_json(state)).map_err(crate::GuiError::from)
    }
}

impl crate::framework::ToolAtlasProvider for DerivativesRoughVolTool {
    fn atlas_axis_pairs(&self) -> &'static [(&'static str, &'static str)] {
        DERIVATIVES_ATLAS_AXIS_PAIRS
    }
    fn active_atlas_coords(&self, _axis_keys: (&'static str, &'static str)) -> (f64, f64) {
        (self.hurst, self.vol_of_vol)
    }
    fn atlas_context_signature(&self, _axis_keys: (&'static str, &'static str)) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.spot.to_bits().hash(&mut h);
        self.rate.to_bits().hash(&mut h);
        self.expiry.to_bits().hash(&mut h);
        self.base_vol.to_bits().hash(&mut h);
        self.rho.to_bits().hash(&mut h);
        self.seed.hash(&mut h);
        h.finish()
    }
    fn build_atlas_cartographer(
        &self,
        axis_keys: (&'static str, &'static str),
    ) -> Option<std::sync::Arc<dyn RegimeCartographer>> {
        RoughVolSkewCartographer::new(self, axis_keys)
            .map(|c| std::sync::Arc::new(c) as std::sync::Arc<dyn RegimeCartographer>)
    }
    fn apply_atlas_teleport(&mut self, ev: AtlasTeleportEvent) {
        if ev.x_key == "hurst" {
            self.hurst = ev.x_val.clamp(0.02, 0.48);
        }
        if ev.y_key == "vol_of_vol" {
            self.vol_of_vol = ev.y_val.clamp(0.10, 1.50);
        }
        self.recompute();
    }
}

impl crate::framework::ToolChallengeHost for DerivativesRoughVolTool {
    fn observables(&self) -> Vec<(&'static str, f64)> {
        vec![
            ("bsm_call", self.bsm_call),
            ("amer_put_crr", self.amer_put_crr),
            ("feller_ratio", self.feller_ratio),
            ("atm_skew", self.atm_skew),
        ]
    }
}

impl crate::framework::ToolExporter for DerivativesRoughVolTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot()
    }
    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        self.build_export_datasets()
    }
    fn export_plot_primitives(&self) -> Vec<egui_plot::ExportPrimitive> {
        self.build_export_primitives()
    }
}

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "DerivativesRoughVolTool",
        display_name: "Derivatives & Rough Volatility",
        domain: "financial_math",
        tags: &["options", "heston", "sabr", "rough_bergomi", "implied_volatility", "fft"],
        legacy_aliases: &[],
        module_tokens: &["finance", "quantitative_finance"],
        paper_tokens: &[],
        default_priority: 0,
        build: || Box::new(DerivativesRoughVolTool::default()),
    }
}

// [cite:quantitative_finance]
