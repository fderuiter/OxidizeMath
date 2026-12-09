//! 2D [`RegimeCartographer`] for [`super::YieldMicrostructureTool`] mapping
//! `(hawkes_alpha, risk_aversion)` to Hawkes-driven market-making arrival intensity and PnL regime.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::YieldMicrostructureTool;
use crate::async_sim::atlas::{
    atlas_regime_color, AtlasAxisPair, AtlasAxisSpec, AtlasCell, RegimeCartographer,
};
use eframe::egui;
use oxidizemath::engine_diffeq::{HawkesEvent, HawkesParams};
use oxidizemath::finance::microstructure::{
    simulate_hawkes_market_making_into, AvellanedaStoikovParams, MarketMakingSimConfig,
};
use oxidizemath::scientific_metadata::theory::{ParameterConstraint, TheoryDescribable};

/// Supported 2D parameter atlas axis pairs for [`YieldMicrostructureTool`].
pub const YIELD_MICRO_ATLAS_AXIS_PAIRS: &[(&str, &str)] = &[("hawkes_alpha", "risk_aversion")];

/// 2D Hawkes Order-Flow & Avellaneda-Stoikov Regime Cartographer.
#[derive(Clone, Debug)]
pub struct YieldMicrostructureCartographer {
    axes: AtlasAxisPair,
    hawkes_mu: f64,
    hawkes_beta: f64,
    mid_vol: f64,
    arrival_kappa: f64,
    horizon: f64,
    seed: u64,
}

impl YieldMicrostructureCartographer {
    /// Constructs a [`YieldMicrostructureCartographer`] for supported axis pairs.
    #[must_use]
    pub fn new(
        tool: &YieldMicrostructureTool,
        axis_keys: (&'static str, &'static str),
    ) -> Option<Self> {
        if axis_keys != ("hawkes_alpha", "risk_aversion") {
            return None;
        }
        let theory = tool.theory_parameters();
        let axes = AtlasAxisPair {
            x: AtlasAxisSpec::from_theory(
                &theory,
                "hawkes_alpha",
                "Hawkes Excitation alpha",
                ParameterConstraint {
                    min: 0.05,
                    max: 1.40,
                    step: 0.05,
                },
            ),
            y: AtlasAxisSpec::from_theory(
                &theory,
                "risk_aversion",
                "Risk Aversion gamma",
                ParameterConstraint {
                    min: 0.02,
                    max: 0.60,
                    step: 0.02,
                },
            ),
        };
        Some(Self {
            axes,
            hawkes_mu: tool.hawkes_mu,
            hawkes_beta: tool.hawkes_beta,
            mid_vol: tool.mid_vol,
            arrival_kappa: tool.arrival_kappa,
            horizon: tool.horizon.min(10.0),
            seed: tool.seed,
        })
    }
}

impl RegimeCartographer for YieldMicrostructureCartographer {
    fn axes(&self) -> AtlasAxisPair {
        self.axes.clone()
    }

    fn evaluate_cell(&self, x: f64, y: f64) -> AtlasCell {
        let alpha_self = x.clamp(0.01, 1.8);
        let alpha_cross = 0.25 * alpha_self;
        let mu = [self.hawkes_mu, self.hawkes_mu];
        let alpha = [alpha_self, alpha_cross, alpha_cross, alpha_self];
        let beta = [
            self.hawkes_beta,
            self.hawkes_beta,
            self.hawkes_beta,
            self.hawkes_beta,
        ];
        let Ok(hawkes) = HawkesParams::try_new(&mu, &alpha, &beta) else {
            return AtlasCell::default();
        };
        let as_params = AvellanedaStoikovParams {
            risk_aversion: y.clamp(0.01, 1.0),
            volatility: self.mid_vol,
            order_arrival_kappa: self.arrival_kappa,
            horizon: self.horizon,
        };
        let sim_cfg = MarketMakingSimConfig {
            initial_mid: 100.0,
            price_impact: 0.02,
            seed: self.seed,
        };
        let mut events = [HawkesEvent {
            time: 0.0,
            dimension: 0,
        }; 256];
        let mut pnl = [0.0_f64; 16];
        let mut inv = [0.0_f64; 16];
        let Ok(summary) = simulate_hawkes_market_making_into(
            &as_params,
            &hawkes,
            &sim_cfg,
            &mut events,
            &mut pnl,
            &mut inv,
        ) else {
            return AtlasCell::default();
        };
        let branching = (alpha_self + alpha_cross) / self.hawkes_beta;
        let regime = if branching >= 0.95 {
            2
        } else if summary.final_pnl >= 0.0 {
            1
        } else {
            0
        };
        AtlasCell {
            regime,
            primary: summary.final_pnl,
            secondary: branching,
        }
    }

    fn color_for_cell(&self, cell: AtlasCell, high_contrast: bool) -> egui::Color32 {
        let t = ((cell.primary + 50.0) / 150.0).clamp(0.0, 1.0);
        atlas_regime_color(cell.regime, 3, t, high_contrast)
    }

    fn regime_label(&self, regime: u8) -> &'static str {
        match regime {
            0 => "Adverse Selection (PnL < 0)",
            1 => "Profitable Quoting (PnL >= 0)",
            2 => "Near-Critical Hawkes Clustering",
            _ => "Invalid",
        }
    }

    fn primary_metric_label(&self) -> &'static str {
        "Market-Making PnL ($)"
    }

    fn format_hover_tooltip(&self, p1: f64, p2: f64, cell: AtlasCell) -> String {
        format!(
            "alpha = {:.3}, gamma = {:.3}\nPnL: ${:.2} (rho = {:.2})\nRegime: {}",
            p1,
            p2,
            cell.primary,
            cell.secondary,
            self.regime_label(cell.regime)
        )
    }
}

// [cite:quantitative_finance]
