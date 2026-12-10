#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use super::engine_econ_macro::{EconometricsCache, MacroeconomicsCache};
use super::engine_social_ts::{SocialChoiceCache, TimeSeriesCache};
use super::state::{EconomicsState, EconomicsView};
use crate::framework::StarterPresetMetadata;

/// `PRESET_ECON_ECONOMETRICS` (a constant).
pub const PRESET_ECON_ECONOMETRICS: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Economics - OLS, 2SLS/GMM, TWFE DiD & ZIP Count",
    "domain": "economics",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "view": "Econometrics",
    "sample_size": 64,
    "true_slope": 2.6,
    "noise_std": 0.55,
    "endogeneity": 0.45,
    "did_effect": 2.1,
    "cov_choice": "Hc3",
    "dsge_taylor_phi": 1.5,
    "dsge_persistence": 0.75,
    "aiyagari_beta": 0.94,
    "aiyagari_sigma": 2.0,
    "aiyagari_alpha": 0.36,
    "aiyagari_delta": 0.08,
    "voter_count": 25,
    "polarization": 0.35,
    "shapley_players": 4,
    "matching_pairs": 4,
    "ts_length": 96,
    "var_lag": 2,
    "irf_horizon": 12,
    "var_persistence": 0.65,
    "garch_alpha": 0.12,
    "garch_beta": 0.78
  }
}"#;

/// `PRESET_ECON_MACRO` (a constant).
pub const PRESET_ECON_MACRO: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Economics - Blanchard-Kahn DSGE, Aiyagari HANK & Kalman",
    "domain": "economics",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "view": "Macroeconomics",
    "sample_size": 48,
    "true_slope": 2.2,
    "noise_std": 0.65,
    "endogeneity": 0.35,
    "did_effect": 1.8,
    "cov_choice": "Hc3",
    "dsge_taylor_phi": 1.8,
    "dsge_persistence": 0.80,
    "aiyagari_beta": 0.95,
    "aiyagari_sigma": 2.2,
    "aiyagari_alpha": 0.36,
    "aiyagari_delta": 0.08,
    "voter_count": 25,
    "polarization": 0.35,
    "shapley_players": 4,
    "matching_pairs": 4,
    "ts_length": 96,
    "var_lag": 2,
    "irf_horizon": 12,
    "var_persistence": 0.65,
    "garch_alpha": 0.12,
    "garch_beta": 0.78
  }
}"#;

/// `PRESET_ECON_SOCIAL_CHOICE` (a constant).
pub const PRESET_ECON_SOCIAL_CHOICE: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Economics - Condorcet, Schulze, Gale-Shapley & Shapley",
    "domain": "economics",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "view": "SocialChoice",
    "sample_size": 48,
    "true_slope": 2.2,
    "noise_std": 0.65,
    "endogeneity": 0.35,
    "did_effect": 1.8,
    "cov_choice": "Hc3",
    "dsge_taylor_phi": 1.5,
    "dsge_persistence": 0.75,
    "aiyagari_beta": 0.94,
    "aiyagari_sigma": 2.0,
    "aiyagari_alpha": 0.36,
    "aiyagari_delta": 0.08,
    "voter_count": 35,
    "polarization": 0.60,
    "shapley_players": 5,
    "matching_pairs": 5,
    "ts_length": 96,
    "var_lag": 2,
    "irf_horizon": 12,
    "var_persistence": 0.65,
    "garch_alpha": 0.12,
    "garch_beta": 0.78
  }
}"#;

/// `PRESET_ECON_TIME_SERIES` (a constant).
pub const PRESET_ECON_TIME_SERIES: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Economics - SVAR Cholesky IRF, FEVD & GARCH(1,1)",
    "domain": "economics",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "view": "TimeSeries",
    "sample_size": 48,
    "true_slope": 2.2,
    "noise_std": 0.65,
    "endogeneity": 0.35,
    "did_effect": 1.8,
    "cov_choice": "Hc3",
    "dsge_taylor_phi": 1.5,
    "dsge_persistence": 0.75,
    "aiyagari_beta": 0.94,
    "aiyagari_sigma": 2.0,
    "aiyagari_alpha": 0.36,
    "aiyagari_delta": 0.08,
    "voter_count": 25,
    "polarization": 0.35,
    "shapley_players": 4,
    "matching_pairs": 4,
    "ts_length": 120,
    "var_lag": 2,
    "irf_horizon": 16,
    "var_persistence": 0.72,
    "garch_alpha": 0.14,
    "garch_beta": 0.76
  }
}"#;

inventory::submit! {
    StarterPresetMetadata {
        id: "econ_econometrics_ols_iv_did",
        title: "Econometrics: OLS, 2SLS/GMM & DiD",
        description: "Estimate HC3/HAC OLS, 2SLS instrumental variables, two-step GMM with Hansen J, TWFE DiD, and Zero-Inflated Poisson count models.",
        category: "Economics",
        icon: "📊",
        domain: "economics",
        tool_name: Some("EconomicsWorkbenchTool"),
        preset_generator: || PRESET_ECON_ECONOMETRICS,
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "econ_macro_dsge_aiyagari",
        title: "Macroeconomics: DSGE, Aiyagari & Kalman",
        description: "Classify Blanchard-Kahn QZ determinacy, solve Aiyagari/HANK stationary wealth equilibrium, and filter latent DSGE states.",
        category: "Economics",
        icon: "🏛",
        domain: "economics",
        tool_name: Some("EconomicsWorkbenchTool"),
        preset_generator: || PRESET_ECON_MACRO,
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "econ_social_choice_voting_shapley",
        title: "Social Choice: Voting, Matching & Shapley",
        description: "Compare Condorcet, Schulze beatpaths, Borda count, IRV, Gale-Shapley stable matching, and exact cooperative Shapley values.",
        category: "Economics",
        icon: "🗳",
        domain: "economics",
        tool_name: Some("EconomicsWorkbenchTool"),
        preset_generator: || PRESET_ECON_SOCIAL_CHOICE,
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "econ_time_series_var_garch",
        title: "Time Series: SVAR IRF, FEVD & GARCH(1,1)",
        description: "Fit multivariate VAR(p), compute Cholesky structural impulse responses and FEVD, and estimate ARCH/GARCH(1,1) volatility.",
        category: "Economics",
        icon: "📈",
        domain: "economics",
        tool_name: Some("EconomicsWorkbenchTool"),
        preset_generator: || PRESET_ECON_TIME_SERIES,
    }
}

/// Formats a CSV audit summary for the active Economics view.
pub fn format_econ_csv(
    state: &EconomicsState,
    econ: Option<&EconometricsCache>,
    mac: Option<&MacroeconomicsCache>,
    sc: Option<&SocialChoiceCache>,
    ts: Option<&TimeSeriesCache>,
) -> String {
    let mut out = String::from("view,metric,value\n");
    match state.view {
        EconomicsView::Econometrics => {
            if let Some(c) = econ {
                out.push_str(&format!("Econometrics,OLS_Slope,{:.4}\n", c.ols_slope));
                out.push_str(&format!("Econometrics,OLS_R2,{:.4}\n", c.ols_r2));
                out.push_str(&format!("Econometrics,TwoSLS_Slope,{:.4}\n", c.tsls_slope));
                out.push_str(&format!("Econometrics,GMM_HansenJ,{:.4}\n", c.gmm_hansen_j));
                out.push_str(&format!("Econometrics,TWFE_DiD_ATT,{:.4}\n", c.did_att));
                out.push_str(&format!("Econometrics,ZIP_AIC,{:.4}\n", c.zip_aic));
            }
        }
        EconomicsView::Macroeconomics => {
            if let Some(c) = mac {
                out.push_str(&format!("Macroeconomics,DSGE_Status,{}\n", c.dsge_status));
                out.push_str(&format!(
                    "Macroeconomics,Aiyagari_r_star,{:.6}\n",
                    c.aiyagari_r
                ));
                out.push_str(&format!(
                    "Macroeconomics,Aiyagari_w_star,{:.4}\n",
                    c.aiyagari_w
                ));
                out.push_str(&format!(
                    "Macroeconomics,Aiyagari_K_star,{:.4}\n",
                    c.aiyagari_k
                ));
            }
        }
        EconomicsView::SocialChoice => {
            if let Some(c) = sc {
                out.push_str(&format!(
                    "SocialChoice,Schulze_Winner,{}\n",
                    c.schulze_winner
                ));
                out.push_str(&format!("SocialChoice,Borda_Winner,{}\n", c.borda_winner));
                out.push_str(&format!("SocialChoice,IRV_Winner,{}\n", c.irv_winner));
                out.push_str(&format!(
                    "SocialChoice,Shapley_Sum,{:.4}\n",
                    c.shapley_vals.iter().sum::<f64>()
                ));
            }
        }
        EconomicsView::TimeSeries => {
            if let Some(c) = ts {
                out.push_str(&format!("TimeSeries,VAR_Obs,{}\n", c.var_effective_obs));
                out.push_str(&format!(
                    "TimeSeries,FEVD_CrossShare,{:.4}\n",
                    c.fevd_share_h
                ));
                out.push_str(&format!("TimeSeries,GARCH_Omega,{:.6}\n", c.garch_omega));
                out.push_str(&format!("TimeSeries,GARCH_Alpha,{:.4}\n", c.garch_alpha));
                out.push_str(&format!("TimeSeries,GARCH_Beta,{:.4}\n", c.garch_beta));
            }
        }
    }
    out
}

// [cite:economics]
