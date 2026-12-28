//! Unit and rendering tests for `FinancialMathTab` market pricing calculators.

#![cfg_attr(any(), verified(opt_out = "tests"))]

#[cfg(feature = "analytics")]
use super::market_devig::MarketDeviggingTool;
#[cfg(feature = "analytics")]
use super::market_execution::{ExecutionCalculatorMode, MarketExecutionTool};
use super::FinancialMathTab;
use crate::framework::InteractiveToolExt;
use crate::framework::{ExportFormat, InteractiveTool, SimulationFramework};
use crate::tabs::ExplorerTab;
use eframe::egui;

fn smoke_check_tool<T: InteractiveTool + Default>(ctx: &egui::Context) {
    let mut tool = T::default();
    let _ = tool.name();
    let _ = tool.theory();
    let _ = tool.export_datasets();
    let _ = tool.export_figure_options();
    let _ = gui_framework::headless::run(ctx, egui::RawInput::default(), |ctx| {
        tool.show(ctx);
    });
}

#[test]
fn test_financial_math_tools_smoke() {
    let ctx = egui::Context::default();
    let ctx = &ctx;
    smoke_check_tool::<super::bet_size::BetSizeCalculatorTool>(ctx);
    smoke_check_tool::<super::bankroll_growth::BankrollGrowthTool>(ctx);
    smoke_check_tool::<super::correlated_risk::CorrelatedRiskScenarioTool>(ctx);
    #[cfg(feature = "analytics")]
    smoke_check_tool::<MarketDeviggingTool>(ctx);
    #[cfg(feature = "analytics")]
    smoke_check_tool::<MarketExecutionTool>(ctx);
    smoke_check_tool::<super::monte_carlo_workbench::MonteCarloWorkbenchTool>(ctx);
    smoke_check_tool::<super::portfolio_workbench::PortfolioCopulaWorkbenchTool>(ctx);
    smoke_check_tool::<super::tail_risk::TailRiskDrawdownTool>(ctx);
    #[cfg(feature = "finance")]
    smoke_check_tool::<super::markowitz::MarkowitzFrontierTool>(ctx);
    #[cfg(feature = "finance")]
    smoke_check_tool::<super::derivatives_surface::DerivativesRoughVolTool>(ctx);
    #[cfg(feature = "finance")]
    smoke_check_tool::<super::yield_microstructure::YieldMicrostructureTool>(ctx);
}

fn run_export_frame(framework: &mut SimulationFramework, format: ExportFormat) {
    let ctx = egui::Context::default();
    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::Vec2::new(1200.0, 860.0),
        )),
        ..Default::default()
    };
    let _ = gui_framework::headless::run(&ctx, raw_input, |ctx| {
        egui_plot::clear_last_plot_datasets(ctx);
        framework.export.show_modal = true;
        framework.queue_export(format);
        framework.show(ctx, "financial_math_test");
    });
}

#[test]
fn test_financial_math_tab_selects_market_pricing_tools() {
    let mut tab = FinancialMathTab::default();
    #[cfg(feature = "analytics")]
    assert!(tab.select_tool_by_name("Fair Odds & +EV Devigger"));
    #[cfg(feature = "analytics")]
    assert!(tab.select_tool_by_name("Arbitrage, Dutching & Hedge"));
    assert!(tab.select_tool_by_name("Tail Risk & Drawdown"));
    assert!(tab.select_tool_by_name("Portfolio & Copula Risk Workbench"));
    #[cfg(feature = "finance")]
    assert!(tab.select_tool_by_name("Markowitz Efficient Frontier"));
    #[cfg(feature = "finance")]
    assert!(tab.select_tool_by_name("Derivatives & Rough Volatility"));
    #[cfg(feature = "finance")]
    assert!(tab.select_tool_by_name("Yield Curves & Hawkes Microstructure"));
    let saved = tab.save_state().expect("tab state serializes");
    tab.load_state(&saved);
}

#[cfg(feature = "finance")]
#[test]
fn test_financial_math_workbenches_deferred_csv_json_png_svg_exports() {
    for id in [
        "BetSizeCalculatorTool",
        "BankrollGrowthTool",
        "CorrelatedRiskScenarioTool",
        "PortfolioCopulaWorkbenchTool",
        "TailRiskDrawdownTool",
        "MarkowitzFrontierTool",
        "DerivativesRoughVolTool",
        "YieldMicrostructureTool",
    ] {
        let meta = inventory::iter::<crate::framework::ToolMetadata>
            .into_iter()
            .find(|m| m.id == id)
            .unwrap_or_else(|| panic!("Missing financial_math tool {id}"));
        let mut fw = SimulationFramework::new("__fin_export_audit__");
        fw.active_tool = Some((meta.build)());

        run_export_frame(&mut fw, ExportFormat::Csv);
        let csv = fw.export.queue.last_exported_content.as_deref();
        assert!(
            csv.is_some_and(|s| s.lines().count() >= 5),
            "Short CSV for {id}"
        );

        run_export_frame(&mut fw, ExportFormat::Json);
        let json = fw.export.queue.last_exported_content.as_deref();
        assert!(json.is_some_and(|s| serde_json::from_str::<serde_json::Value>(s).is_ok()));

        run_export_frame(&mut fw, ExportFormat::Png);
        let png = fw
            .export
            .queue
            .last_exported_bytes
            .as_deref()
            .expect("PNG exported");
        assert!(png.len() > 200);
        if id == "DerivativesRoughVolTool" {
            let _ = std::fs::write(
                crate::test_isolation::unique_temp_artifact_path("derivatives_rough_vol_smile.png"),
                png,
            );
        } else if id == "YieldMicrostructureTool" {
            let _ = std::fs::write(
                crate::test_isolation::unique_temp_artifact_path("yield_microstructure_curves.png"),
                png,
            );
        }

        run_export_frame(&mut fw, ExportFormat::Svg);
        assert!(fw
            .export
            .queue
            .last_exported_content
            .as_deref()
            .is_some_and(|s| s.contains("<svg")));
    }
}

#[cfg(feature = "analytics")]
#[test]
fn test_market_devigger_renders_1x2_and_6way_simplex_guard_with_exports() {
    let mut framework = SimulationFramework::new("__devig_test__");
    framework.active_tool = Some(Box::new(MarketDeviggingTool::default()));

    run_export_frame(&mut framework, ExportFormat::Csv);
    let csv = framework
        .export
        .queue
        .last_exported_content
        .clone()
        .expect("CSV exported");
    assert!(csv.contains("Raw Implied %"));
    assert!(csv.contains("Shin %"));

    run_export_frame(&mut framework, ExportFormat::Png);
    let png = framework
        .export
        .queue
        .last_exported_bytes
        .clone()
        .expect("PNG exported");
    assert!(png.len() > 200);
    let _ = std::fs::write(
        crate::test_isolation::unique_temp_artifact_path("market_devig_probabilities.png"),
        &png,
    );

    let mut six_way = MarketDeviggingTool::default();
    six_way
        .try_load_state(
            r#"{"bankroll":1500.0,"quote_format":"Decimal","method":"Additive","decimal_quotes":[1.9,3.25,6.5,10.0,21.0,101.0],"target_outcome":5,"offered_decimal_odds":110.0}"#,
        )
        .expect("6-way state loads");
    framework.active_tool = Some(Box::new(six_way));
    run_export_frame(&mut framework, ExportFormat::Svg);
    let svg = framework
        .export
        .queue
        .last_exported_content
        .clone()
        .expect("SVG exported");
    assert!(svg.contains("<svg"));
}

#[cfg(feature = "analytics")]
#[test]
fn test_market_execution_renders_all_four_modes_and_exports_figures() {
    for (mode, out_png) in [
        (
            ExecutionCalculatorMode::Arbitrage,
            Some("/tmp/market_execution_arbitrage.png"),
        ),
        (ExecutionCalculatorMode::Dutching, None),
        (ExecutionCalculatorMode::Middle, None),
        (
            ExecutionCalculatorMode::Hedge,
            Some("/tmp/market_execution_hedge_payoff.png"),
        ),
    ] {
        let mut tool = MarketExecutionTool::default();
        let mut json_val: serde_json::Value =
            serde_json::from_str(&tool.save_state().expect("state")).expect("valid json");
        json_val["mode"] = serde_json::to_value(mode).expect("mode json");
        tool.try_load_state(&json_val.to_string())
            .expect("mode state loads");

        let mut framework = SimulationFramework::new("__exec_test__");
        framework.active_tool = Some(Box::new(tool));
        run_export_frame(&mut framework, ExportFormat::Png);
        let png = framework
            .export
            .queue
            .last_exported_bytes
            .clone()
            .expect("execution PNG exported");
        assert!(png.len() > 200);
        if let Some(path) = out_png {
            let _ = std::fs::write(crate::test_isolation::unique_temp_artifact_path(path), &png);
        }
    }
}
