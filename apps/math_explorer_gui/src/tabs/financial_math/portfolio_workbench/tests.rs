use super::io::{MAX_IMPORT_BYTES, MAX_IMPORT_ROWS};
use super::state::{AssetConfig, WorkbenchView};
use super::PortfolioCopulaWorkbenchTool;
use crate::framework::InteractiveTool;
use crate::framework::ToolExporter as _;
use crate::framework::ToolPersistence as _;

#[test]
fn test_default_three_asset_rho_060_benchmark_metrics() {
    let tool = PortfolioCopulaWorkbenchTool::default();
    let cov_sol = tool
        .kelly_cache
        .cov_kelly
        .as_ref()
        .expect("covariance kelly computed");
    let ind_sol = tool
        .kelly_cache
        .indep_kelly
        .as_ref()
        .expect("independent kelly computed");
    let tail = tool
        .kelly_cache
        .cov_sim_tail
        .expect("simulated tail risk computed");

    assert!((cov_sol.metrics.gross_leverage - 30.0 / 11.0).abs() < 1e-6);
    assert!((cov_sol.metrics.excess_log_growth - 1.2 / 11.0).abs() < 1e-6);
    assert!((ind_sol.metrics.gross_leverage - 6.0).abs() < 1e-6);
    assert!((ind_sol.metrics.excess_log_growth - (-0.048)).abs() < 1e-6);
    assert!(
        (tail.cvar_95 - 550.08).abs() < 25.0,
        "got cvar_95 = {}",
        tail.cvar_95
    );

    assert!((tool.copula_cache.active_sgp_prob - 0.3272).abs() < 0.006);
    assert!((tool.copula_cache.active_crash_prob - 0.00767).abs() < 0.0015);
    assert!((tool.copula_cache.crash_multiplier - 61.35).abs() < 5.0);
}

#[test]
fn test_all_four_views_export_non_empty_datasets_and_render_cleanly() {
    let mut tool = PortfolioCopulaWorkbenchTool::default();
    let ctx = eframe::egui::Context::default();
    let screen_rect = Some(eframe::egui::Rect::from_min_size(
        eframe::egui::Pos2::ZERO,
        eframe::egui::vec2(1280.0, 800.0),
    ));

    for view in [
        WorkbenchView::KellyFrontier,
        WorkbenchView::CopulaTailCrash,
        WorkbenchView::OuMeanReversion,
        WorkbenchView::BlackScholesGreeks,
    ] {
        tool.state.view = view;
        let datasets = tool.export_datasets();
        assert!(!datasets.is_empty(), "empty datasets for {view:?}");
        assert!(datasets
            .iter()
            .all(|(_, pts)| !pts.is_empty()
                && pts.iter().all(|[x, y]| x.is_finite() && y.is_finite())));

        let _ = ctx.run(
            eframe::egui::RawInput {
                screen_rect,
                ..Default::default()
            },
            |ctx| tool.show(ctx),
        );
    }
}

#[test]
fn test_csv_and_json_return_import_and_bounds_enforcement() {
    let mut tool = PortfolioCopulaWorkbenchTool::default();
    let csv = "\u{feff}Date,Tech,Rates,Gold\n2026-01-01,0.012,-0.004,0.003\n2026-01-02,-0.008,0.005,0.002\n2026-01-03,0.015,0.001,-0.003\n2026-01-04,0.004,-0.002,0.006\n2026-01-05,-0.011,0.003,0.004\n";
    tool.import_return_series_str("sample.csv", csv)
        .expect("valid CSV import");
    assert_eq!(tool.state.assets.len(), 3);
    assert_eq!(tool.state.assets[0].label, "Tech");
    assert!(tool.kelly_cache.empirical_tail.is_some());

    let json = r#"{"columns":["Alpha","Beta"],"returns":[[0.01,0.02],[-0.01,0.005],[0.015,-0.004],[0.008,0.011]]}"#;
    tool.import_return_series_str("sample.json", json)
        .expect("valid JSON import");
    assert_eq!(tool.state.assets.len(), 2);

    let oversized = "0.01,0.02\n".repeat((MAX_IMPORT_BYTES / 10) + 10);
    assert!(tool
        .import_return_series_str("huge.csv", &oversized)
        .is_err());

    let too_many_rows = "0.1,0.2\n".repeat(MAX_IMPORT_ROWS + 2);
    assert!(tool
        .import_return_series_str("rows.csv", &too_many_rows)
        .is_err());
}

#[test]
fn test_tearsheet_exports_and_12_asset_url_state_budget() {
    let mut tool = PortfolioCopulaWorkbenchTool::default();
    tool.state.assets[0].label = "=SUM(A1:A2)".to_string();
    let csv = tool.export_tearsheet_csv();
    assert!(
        csv.contains("\"'=SUM(A1:A2)\""),
        "CSV tear-sheet must neutralize formula injection: {csv}"
    );
    assert!(csv.contains("VaR_95_USD") && csv.contains("Black_Scholes"));

    let json = tool.export_tearsheet_json();
    let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid tearsheet JSON");
    assert!(parsed.get("kelly_weights").is_some());
    assert!(parsed.get("tail_risk_usd").is_some());
    assert!(parsed.get("ou_analyzer").is_some());
    assert!(parsed.get("black_scholes_greeks").is_some());

    tool.state.assets = (0..12).map(AssetConfig::benchmark_leg).collect();
    tool.state.copula_legs = 12;
    tool.recalculate_all();
    let saved = tool.save_state().expect("serializes 12-asset state");
    assert!(
        saved.len() < 2_048,
        "12-asset state must fit comfortably inside 4,096-byte URL budget (got {} bytes)",
        saved.len()
    );
    let mut restored = PortfolioCopulaWorkbenchTool::default();
    restored
        .try_load_state(&saved)
        .expect("roundtrips 12-asset state");
    assert_eq!(restored.state.assets.len(), 12);
}

#[test]
fn test_gaussian_copula_corr_upper_ou_sliders_and_horizon_matched_empirical_var() {
    let mut tool = PortfolioCopulaWorkbenchTool::default();
    tool.state.copula_legs = 3;
    tool.state.assets = (0..3).map(AssetConfig::benchmark_leg).collect();
    // Heterogeneous correlation matrix with a strong negative hedge leg vs equicorrelated mean_rho.
    tool.state.corr_upper = vec![0.8, -0.5, -0.5];
    tool.recalculate_all();
    let hetero_joint = tool.copula_cache.active_crash_prob;

    let mean_rho = (0.8 - 0.5 - 0.5) / 3.0;
    tool.state.corr_upper = vec![mean_rho, mean_rho, mean_rho];
    tool.recalculate_all();
    let equi_joint = tool.copula_cache.active_crash_prob;
    assert!(
        equi_joint > 2.0 * hetero_joint && (hetero_joint - equi_joint).abs() > 1e-5,
        "GaussianCopula must use full corr_upper ({hetero_joint} vs equicorrelated {equi_joint})"
    );

    // Import returns, verify OU sliders update cones & tearsheet half_life, and horizon scales empirical VaR.
    let csv = "A,B,C\n0.012,0.009,0.006\n-0.028,-0.022,-0.018\n0.015,0.011,0.008\n-0.035,-0.029,-0.024\n0.010,0.007,0.005\n-0.019,-0.014,-0.011\n0.014,0.012,0.009\n-0.025,-0.018,-0.015\n";
    tool.import_return_series_str("returns.csv", csv)
        .expect("CSV import");
    tool.state.ou_theta = 4.0;
    tool.recalculate_all();
    let hl_fast = tool.ou_cache.half_life;
    let cone_fast = tool.ou_cache.p05_band.last().copied().unwrap().y;
    tool.state.ou_theta = 0.5;
    tool.recalculate_all();
    let hl_slow = tool.ou_cache.half_life;
    let cone_slow = tool.ou_cache.p05_band.last().copied().unwrap().y;
    assert!((hl_fast - (2.0_f64.ln() / 4.0)).abs() < 1e-12);
    assert!((hl_slow - (2.0_f64.ln() / 0.5)).abs() < 1e-12);
    assert!((cone_slow - cone_fast).abs() > 1e-4);
    let ts: serde_json::Value = serde_json::from_str(&tool.export_tearsheet_json()).unwrap();
    assert!((ts["ou_analyzer"]["half_life"].as_f64().unwrap() - hl_slow).abs() < 1e-12);

    tool.state.horizon = 1.0 / 252.0;
    tool.recalculate_all();
    let var_1d = tool.kelly_cache.empirical_tail.as_ref().unwrap().var_95;
    tool.state.horizon = 1.0;
    tool.recalculate_all();
    let var_1y = tool.kelly_cache.empirical_tail.as_ref().unwrap().var_95;
    assert!(
        (var_1y - var_1d).abs() > 1.0 && var_1y > var_1d,
        "Horizon-scaled empirical VaR must scale from 1-day ({var_1d}) to 1-year ({var_1y})"
    );

    // Session save_state round-trips imported dataset; URL save_url_state omits it.
    let session = tool.save_state().expect("session serializes");
    let url = tool.save_url_state().expect("URL serializes");
    assert!(session.contains("returns.csv"));
    assert!(!url.contains("returns.csv"));
    let mut restored = PortfolioCopulaWorkbenchTool::default();
    restored.try_load_state(&session).expect("session restores");
    assert!(restored.imported.is_some());
    assert!(restored.kelly_cache.empirical_tail.is_some());
}
