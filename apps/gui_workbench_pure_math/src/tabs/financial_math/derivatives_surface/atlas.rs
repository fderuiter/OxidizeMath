//! 2D [`RegimeCartographer`] for [`super::DerivativesRoughVolTool`] mapping `(hurst, vol_of_vol)`
//! to ATM implied-volatility skew $|\partial \sigma_{\text{IV}} / \partial k|_{k=0}$.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::DerivativesRoughVolTool;
use crate::async_sim::atlas::{
    atlas_regime_color, AtlasAxisPair, AtlasAxisSpec, AtlasCell, RegimeCartographer,
};
use eframe::egui;
use oxidizemath::finance::rough_vol::{
    rough_bergomi_atm_skew, volterra_fft_buf_len, RoughBergomiParams, RoughSmileConfig,
    RoughVolWorkspace,
};
use oxidizemath::scientific_metadata::theory::{ParameterConstraint, TheoryDescribable};

/// Supported 2D parameter atlas axis pairs for [`DerivativesRoughVolTool`].
pub const DERIVATIVES_ATLAS_AXIS_PAIRS: &[(&str, &str)] = &[("hurst", "vol_of_vol")];

/// 2D Rough-Volatility ATM Skew Cartographer.
#[derive(Clone, Debug)]
pub struct RoughVolSkewCartographer {
    axes: AtlasAxisPair,
    spot: f64,
    rate: f64,
    expiry: f64,
    xi0: f64,
    rho: f64,
    seed: u64,
}

impl RoughVolSkewCartographer {
    /// Constructs a [`RoughVolSkewCartographer`] for supported axis pairs.
    #[must_use]
    pub fn new(
        tool: &DerivativesRoughVolTool,
        axis_keys: (&'static str, &'static str),
    ) -> Option<Self> {
        if axis_keys != ("hurst", "vol_of_vol") {
            return None;
        }
        let theory = tool.theory_parameters();
        let axes = AtlasAxisPair {
            x: AtlasAxisSpec::from_theory(
                &theory,
                "hurst",
                "Hurst Exponent H",
                ParameterConstraint {
                    min: 0.04,
                    max: 0.46,
                    step: 0.02,
                },
            ),
            y: AtlasAxisSpec::from_theory(
                &theory,
                "vol_of_vol",
                "Vol-of-Vol nu",
                ParameterConstraint {
                    min: 0.15,
                    max: 1.25,
                    step: 0.05,
                },
            ),
        };
        Some(Self {
            axes,
            spot: tool.spot,
            rate: tool.rate,
            expiry: tool.expiry,
            xi0: tool.base_vol * tool.base_vol,
            rho: tool.rho,
            seed: tool.seed,
        })
    }
}

impl RegimeCartographer for RoughVolSkewCartographer {
    fn axes(&self) -> AtlasAxisPair {
        self.axes.clone()
    }

    fn evaluate_cell(&self, x: f64, y: f64) -> AtlasCell {
        let hurst = x.clamp(0.03, 0.47);
        let eta = (y * 2.0).clamp(0.1, 3.0);
        let Ok(params) = RoughBergomiParams::try_new(self.xi0, eta, self.rho, hurst) else {
            return AtlasCell::default();
        };
        const STEPS: usize = 16;
        let mut dw = [0.0_f64; STEPS];
        let mut dw_sing = [0.0_f64; STEPS];
        let mut volterra = [0.0_f64; STEPS];
        let mut fft_a = [0.0_f64; 2 * 32];
        let mut fft_b = [0.0_f64; 2 * 32];
        debug_assert!(fft_a.len() >= volterra_fft_buf_len(STEPS));
        let mut ws = RoughVolWorkspace {
            dw: &mut dw,
            dw_sing: &mut dw_sing,
            volterra: &mut volterra,
            fft_a: &mut fft_a,
            fft_b: &mut fft_b,
        };
        let cfg = RoughSmileConfig {
            spot: self.spot,
            rate: self.rate,
            expiry: self.expiry,
            steps: STEPS,
            paths: 24,
            seed: self.seed,
        };
        let skew = rough_bergomi_atm_skew(&params, &cfg, &mut ws).unwrap_or(0.0);
        let regime = if skew >= 1.2 {
            2
        } else if skew >= 0.4 {
            1
        } else {
            0
        };
        AtlasCell {
            regime,
            primary: skew,
            secondary: hurst,
        }
    }

    fn color_for_cell(&self, cell: AtlasCell, high_contrast: bool) -> egui::Color32 {
        let t = (cell.primary / 2.0).clamp(0.0, 1.0);
        atlas_regime_color(cell.regime, 3, t, high_contrast)
    }

    fn regime_label(&self, regime: u8) -> &'static str {
        match regime {
            0 => "Mild Skew (< 0.4)",
            1 => "Moderate Rough Skew (0.4..1.2)",
            2 => "Singular Steep Skew (>= 1.2)",
            _ => "Invalid",
        }
    }

    fn primary_metric_label(&self) -> &'static str {
        "ATM Skew |d sigma_IV / dk|"
    }

    fn format_hover_tooltip(&self, p1: f64, p2: f64, cell: AtlasCell) -> String {
        format!(
            "H = {:.3}, nu = {:.3}\nATM Skew: {:.3}\nRegime: {}",
            p1,
            p2,
            cell.primary,
            self.regime_label(cell.regime)
        )
    }
}

// [cite:quantitative_finance]
