//! Interactive Yield Curves, Short-Rate Models & Hawkes Microstructure Workbench.
//!
//! Combines Vasicek, positivity-preserving Cox-Ingersoll-Ross (CIR), and 1-factor Hull-White
//! term structures with bivariate Hawkes order-flow arrivals, a discrete price-time L2 limit
//! order book, Avellaneda-Stoikov market-making quotes/PnL, Almgren-Chriss execution schedules,
//! and a 2D `(hawkes_alpha, risk_aversion)` parameter atlas.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

pub mod atlas;
mod plots;
mod state;
#[cfg(test)]
mod tests;

pub use atlas::{YieldMicrostructureCartographer, YIELD_MICRO_ATLAS_AXIS_PAIRS};

use crate::async_sim::atlas::{AtlasTeleportEvent, RegimeCartographer};
use crate::framework::{CalloutManager, ExportCapabilities, InteractiveTool};
use crate::web_io::PlatformInstant;
use eframe::egui;
use egui_plot::PlotPoint;
use oxidizemath::engine_diffeq::{HawkesEvent, HawkesParams};
use oxidizemath::engine_opt::almgren_chriss::AlmgrenChrissConfig;
use oxidizemath::finance::microstructure::{
    avellaneda_stoikov_quotes, simulate_hawkes_almgren_chriss_into,
    simulate_hawkes_market_making_into, AvellanedaStoikovParams, BookSide, LimitOrderBook,
    MarketMakingSimConfig, MarketMakingSummary,
};
use oxidizemath::finance::yield_curves::{CirModel, HullWhiteModel, VasicekModel};
use oxidizemath::math_rng::OxidizeRng;

pub(super) const CURVE_GRID_LEN: usize = 30;
pub(super) const SHORT_RATE_STEPS: usize = 64;
pub(super) const MAX_HAWKES_EVENTS: usize = 1024;
pub(super) const AC_PERIODS: usize = 24;

/// Interactive term-structure and Hawkes market-microstructure workbench.
pub struct YieldMicrostructureTool {
    pub(super) short_rate: f64,
    pub(super) kappa: f64,
    pub(super) theta: f64,
    pub(super) rate_sigma: f64,
    pub(super) hw_long_forward: f64,
    pub(super) hawkes_mu: f64,
    pub(super) hawkes_alpha: f64,
    pub(super) hawkes_beta: f64,
    pub(super) risk_aversion: f64,
    pub(super) mid_vol: f64,
    pub(super) arrival_kappa: f64,
    pub(super) horizon: f64,
    pub(super) initial_shares: f64,
    pub(super) seed: u64,

    pub(super) feller_ratio: f64,
    pub(super) hawkes_branching: f64,
    pub(super) optimal_spread_bps: f64,
    pub(super) book_spread: f64,
    pub(super) mm_summary: MarketMakingSummary,
    pub(super) last_compute_ms: f64,
    pub(super) last_error: Option<String>,

    pub(super) vasicek_yield_pts: Vec<PlotPoint>,
    pub(super) cir_yield_pts: Vec<PlotPoint>,
    pub(super) hw_yield_pts: Vec<PlotPoint>,
    pub(super) cir_forward_pts: Vec<PlotPoint>,
    pub(super) cir_path_pts: Vec<PlotPoint>,
    pub(super) bid_depth_pts: Vec<PlotPoint>,
    pub(super) ask_depth_pts: Vec<PlotPoint>,
    pub(super) mm_pnl_pts: Vec<PlotPoint>,
    pub(super) ac_schedule_pts: Vec<PlotPoint>,
    pub(super) callout_manager: CalloutManager,

    cir_path_buf: [f64; SHORT_RATE_STEPS],
    events_buf: Vec<HawkesEvent>,
    pnl_buf: Vec<f64>,
    inv_buf: Vec<f64>,
    ac_sched_buf: [f64; AC_PERIODS + 1],
}

impl Default for YieldMicrostructureTool {
    fn default() -> Self {
        let mut tool = Self {
            short_rate: 0.042,
            kappa: 0.65,
            theta: 0.048,
            rate_sigma: 0.09,
            hw_long_forward: 0.052,
            hawkes_mu: 1.8,
            hawkes_alpha: 0.55,
            hawkes_beta: 2.2,
            risk_aversion: 0.12,
            mid_vol: 0.45,
            arrival_kappa: 1.5,
            horizon: 10.0,
            initial_shares: 10_000.0,
            seed: 42,
            feller_ratio: 0.0,
            hawkes_branching: 0.25,
            optimal_spread_bps: 0.0,
            book_spread: 0.0,
            mm_summary: MarketMakingSummary::default(),
            last_compute_ms: 0.0,
            last_error: None,
            vasicek_yield_pts: Vec::with_capacity(CURVE_GRID_LEN),
            cir_yield_pts: Vec::with_capacity(CURVE_GRID_LEN),
            hw_yield_pts: Vec::with_capacity(CURVE_GRID_LEN),
            cir_forward_pts: Vec::with_capacity(CURVE_GRID_LEN),
            cir_path_pts: Vec::with_capacity(SHORT_RATE_STEPS),
            bid_depth_pts: Vec::with_capacity(12),
            ask_depth_pts: Vec::with_capacity(12),
            mm_pnl_pts: Vec::with_capacity(256),
            ac_schedule_pts: Vec::with_capacity(AC_PERIODS + 1),
            callout_manager: CalloutManager::new(),
            cir_path_buf: [0.0; SHORT_RATE_STEPS],
            events_buf: vec![
                HawkesEvent {
                    time: 0.0,
                    dimension: 0
                };
                MAX_HAWKES_EVENTS
            ],
            pnl_buf: vec![0.0; MAX_HAWKES_EVENTS],
            inv_buf: vec![0.0; MAX_HAWKES_EVENTS],
            ac_sched_buf: [0.0; AC_PERIODS + 1],
        };
        tool.recompute();
        tool
    }
}

impl YieldMicrostructureTool {
    /// Recomputes affine yield curves, exact CIR path, L2 book depth, market-making PnL, and AC schedule.
    pub fn recompute(&mut self) {
        let start = PlatformInstant::now();
        self.last_error = None;
        self.recompute_yield_curves();
        self.recompute_microstructure();
        self.last_compute_ms = start.elapsed().as_secs_f64() * 1000.0;
    }

    fn recompute_yield_curves(&mut self) {
        self.vasicek_yield_pts.clear();
        self.cir_yield_pts.clear();
        self.hw_yield_pts.clear();
        self.cir_forward_pts.clear();
        self.cir_path_pts.clear();

        let vasicek = VasicekModel::try_new(self.kappa, self.theta, self.rate_sigma);
        let cir = CirModel::try_new(self.kappa, self.theta, self.rate_sigma);
        let hw = HullWhiteModel::try_new(
            self.kappa,
            self.rate_sigma,
            self.short_rate,
            self.hw_long_forward,
            0.35,
        );

        if let Ok(c) = cir {
            self.feller_ratio = c.feller_ratio();
            let mut rng = OxidizeRng::new(self.seed);
            let dt = 5.0 / (SHORT_RATE_STEPS as f64);
            if c.simulate_path_into(
                self.short_rate.max(0.0),
                dt,
                &mut rng,
                &mut self.cir_path_buf,
            )
            .is_ok()
            {
                for (i, &r) in self.cir_path_buf.iter().enumerate() {
                    self.cir_path_pts
                        .push(PlotPoint::new(i as f64 * dt, r * 100.0));
                }
            }
        }

        for i in 0..CURVE_GRID_LEN {
            let tau = 0.25 + (29.75 * i as f64) / ((CURVE_GRID_LEN - 1) as f64);
            if let Ok(v) = vasicek {
                if let Ok(pt) = v.curve_point(self.short_rate, tau) {
                    self.vasicek_yield_pts
                        .push(PlotPoint::new(tau, pt.spot_yield * 100.0));
                }
            }
            if let Ok(c) = cir {
                if let Ok(pt) = c.curve_point(self.short_rate.max(0.0), tau) {
                    self.cir_yield_pts
                        .push(PlotPoint::new(tau, pt.spot_yield * 100.0));
                    self.cir_forward_pts
                        .push(PlotPoint::new(tau, pt.forward_rate * 100.0));
                }
            }
            if let Ok(h) = hw {
                if let Ok(pt) = h.curve_point(0.0, tau, self.short_rate) {
                    self.hw_yield_pts
                        .push(PlotPoint::new(tau, pt.spot_yield * 100.0));
                }
            }
        }
    }

    fn recompute_microstructure(&mut self) {
        self.bid_depth_pts.clear();
        self.ask_depth_pts.clear();
        self.mm_pnl_pts.clear();
        self.ac_schedule_pts.clear();

        let alpha_self = self.hawkes_alpha;
        let alpha_cross = 0.25 * self.hawkes_alpha;
        self.hawkes_branching = (alpha_self + alpha_cross) / self.hawkes_beta.max(1e-6);

        let mu = [self.hawkes_mu, self.hawkes_mu];
        let alpha = [alpha_self, alpha_cross, alpha_cross, alpha_self];
        let beta = [
            self.hawkes_beta,
            self.hawkes_beta,
            self.hawkes_beta,
            self.hawkes_beta,
        ];
        let Ok(hawkes) = HawkesParams::try_new(&mu, &alpha, &beta) else {
            self.last_error = Some("Invalid Hawkes parameters".into());
            return;
        };
        let as_params = AvellanedaStoikovParams {
            risk_aversion: self.risk_aversion,
            volatility: self.mid_vol,
            order_arrival_kappa: self.arrival_kappa,
            horizon: self.horizon,
        };
        let mid0 = 100.0;
        if let Ok(q) = avellaneda_stoikov_quotes(&as_params, mid0, 0.0, 0.0) {
            self.optimal_spread_bps = (q.total_spread / mid0) * 10_000.0;
        }
        let sim_cfg = MarketMakingSimConfig {
            initial_mid: mid0,
            price_impact: 0.02,
            seed: self.seed,
        };
        if let Ok(summary) = simulate_hawkes_market_making_into(
            &as_params,
            &hawkes,
            &sim_cfg,
            &mut self.events_buf,
            &mut self.pnl_buf,
            &mut self.inv_buf,
        ) {
            self.mm_summary = summary;
            let count = summary.total_arrivals.min(self.pnl_buf.len());
            for i in 0..count {
                self.mm_pnl_pts
                    .push(PlotPoint::new(self.events_buf[i].time, self.pnl_buf[i]));
            }
        }
        self.rebuild_order_book_snapshot(mid0);
        self.recompute_almgren_chriss(&hawkes);
    }

    fn rebuild_order_book_snapshot(&mut self, mid: f64) {
        let Ok(mut book) = LimitOrderBook::try_new(0.05) else {
            return;
        };
        for lvl in 1..=10 {
            let offset = 0.05 * f64::from(lvl);
            let qty =
                15.0 + 12.0 * (f64::from(lvl) * 0.45).exp() * (1.0 + 0.5 * self.hawkes_branching);
            let _ = book.insert_limit(BookSide::Bid, mid - offset, qty);
            let _ = book.insert_limit(BookSide::Ask, mid + offset, qty * 0.95);
        }
        let _ = book.execute_market(BookSide::Ask, 25.0);
        self.book_spread = book
            .best_ask()
            .zip(book.best_bid())
            .map_or(0.0, |(a, b)| a - b);
        let mut cum_bid = 0.0;
        for b in book.bids() {
            cum_bid += b.volume;
            self.bid_depth_pts.push(PlotPoint::new(b.price, cum_bid));
        }
        let mut cum_ask = 0.0;
        for a in book.asks() {
            cum_ask += a.volume;
            self.ask_depth_pts.push(PlotPoint::new(a.price, cum_ask));
        }
    }

    fn recompute_almgren_chriss(&mut self, hawkes: &HawkesParams<'_>) {
        let ac_cfg = AlmgrenChrissConfig {
            initial_inventory: self.initial_shares,
            horizon_time: self.horizon,
            volatility: self.mid_vol,
            risk_aversion: self.risk_aversion * 1e-5,
            temporary_impact: 2.5e-5,
            max_trade_per_period: f64::INFINITY,
        };
        let mut r_scratch = [0.0_f64; 4];
        if simulate_hawkes_almgren_chriss_into(
            &ac_cfg,
            hawkes,
            AC_PERIODS,
            self.seed.wrapping_add(1),
            &mut self.events_buf,
            &mut r_scratch,
            &mut self.ac_sched_buf,
        )
        .is_ok()
        {
            let dt = self.horizon / (AC_PERIODS as f64);
            for (k, &shares) in self.ac_sched_buf.iter().enumerate() {
                let pct = 100.0 * shares / self.initial_shares.max(1.0);
                self.ac_schedule_pts
                    .push(PlotPoint::new(k as f64 * dt, pct));
            }
        }
    }
}

impl InteractiveTool for YieldMicrostructureTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn name(&self) -> &'static str {
        "Yield Curves & Hawkes Microstructure"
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

impl crate::framework::ToolCapabilitiesMut for YieldMicrostructureTool {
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

impl crate::framework::ToolPersistence for YieldMicrostructureTool {
    fn has_finite_parameters(&self) -> bool {
        self.short_rate.is_finite()
            && self.kappa.is_finite()
            && self.theta.is_finite()
            && self.hawkes_alpha.is_finite()
            && self.risk_aversion.is_finite()
    }
    fn state_revision(&self) -> u64 {
        crate::framework::hash_state_revision(&(
            (
                self.short_rate,
                self.kappa,
                self.theta,
                self.rate_sigma,
                self.hw_long_forward,
                self.hawkes_mu,
                self.hawkes_alpha,
            ),
            (
                self.hawkes_beta,
                self.risk_aversion,
                self.mid_vol,
                self.arrival_kappa,
                self.horizon,
                self.initial_shares,
                self.seed,
            ),
        ))
    }

    fn save_state(&self) -> Option<String> {
        self.save_state_json()
    }
    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        (self.load_state_json(state)).map_err(crate::GuiError::from)
    }
}

impl crate::framework::ToolAtlasProvider for YieldMicrostructureTool {
    fn atlas_axis_pairs(&self) -> &'static [(&'static str, &'static str)] {
        YIELD_MICRO_ATLAS_AXIS_PAIRS
    }
    fn active_atlas_coords(&self, _axis_keys: (&'static str, &'static str)) -> (f64, f64) {
        (self.hawkes_alpha, self.risk_aversion)
    }
    fn atlas_context_signature(&self, _axis_keys: (&'static str, &'static str)) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.hawkes_mu.to_bits().hash(&mut h);
        self.hawkes_beta.to_bits().hash(&mut h);
        self.mid_vol.to_bits().hash(&mut h);
        self.arrival_kappa.to_bits().hash(&mut h);
        self.horizon.min(10.0).to_bits().hash(&mut h);
        self.seed.hash(&mut h);
        h.finish()
    }
    fn build_atlas_cartographer(
        &self,
        axis_keys: (&'static str, &'static str),
    ) -> Option<std::sync::Arc<dyn RegimeCartographer>> {
        YieldMicrostructureCartographer::new(self, axis_keys)
            .map(|c| std::sync::Arc::new(c) as std::sync::Arc<dyn RegimeCartographer>)
    }
    fn apply_atlas_teleport(&mut self, ev: AtlasTeleportEvent) {
        if ev.x_key == "hawkes_alpha" {
            self.hawkes_alpha = ev.x_val.clamp(0.05, 1.50);
        }
        if ev.y_key == "risk_aversion" {
            self.risk_aversion = ev.y_val.clamp(0.01, 0.80);
        }
        self.recompute();
    }
}

impl crate::framework::ToolChallengeHost for YieldMicrostructureTool {
    fn observables(&self) -> Vec<(&'static str, f64)> {
        vec![
            ("feller_ratio", self.feller_ratio),
            ("hawkes_branching", self.hawkes_branching),
            ("optimal_spread_bps", self.optimal_spread_bps),
            ("mm_final_pnl", self.mm_summary.final_pnl),
        ]
    }
}

impl crate::framework::ToolExporter for YieldMicrostructureTool {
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
        id: "YieldMicrostructureTool",
        display_name: "Yield Curves & Hawkes Microstructure",
        domain: "financial_math",
        tags: &["yield_curve", "vasicek", "cir", "hull_white", "hawkes", "order_book", "almgren_chriss"],
        legacy_aliases: &[],
        module_tokens: &["finance", "quantitative_finance", "engine_diffeq"],
        paper_tokens: &[],
        default_priority: 1,
        build: || Box::new(YieldMicrostructureTool::default()),
    }
}

// [cite:quantitative_finance]
