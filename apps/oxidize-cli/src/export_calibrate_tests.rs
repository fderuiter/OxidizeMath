//! Unit and integration tests for hardened `oxidize-cli export` and `oxidize-cli calibrate` contracts.

use crate::calibrate::format_flat_json_csv;
#[cfg(any(
    feature = "finance",
    feature = "medicine",
    all(feature = "economics", feature = "analytics")
))]
use crate::calibrate::run_calibrator;
use crate::cli::{CliCommand, OutputFormat, parse_args, resolve_export_format};
use crate::export::{handle_export, render_text_export};
#[cfg(any(
    feature = "actuarial",
    feature = "finance",
    feature = "medicine",
    all(feature = "economics", feature = "analytics")
))]
use serde_json::Value;
use serde_json::json;
use std::path::Path;

#[test]
fn test_export_cli_resolves_per_kind_defaults() {
    let cases = [
        ("table", OutputFormat::Csv),
        ("actuarial-audit", OutputFormat::Csv),
        ("waterfall", OutputFormat::Csv),
        ("shader-domain-coloring", OutputFormat::Wgsl),
        ("shader-fractal", OutputFormat::Wgsl),
        ("shader-pde-compute", OutputFormat::Wgsl),
        ("wav-sine", OutputFormat::Wav),
    ];
    for (kind, expected) in cases {
        assert_eq!(resolve_export_format(kind, None).unwrap(), expected);
    }
    let parsed = parse_args(&["export".into(), "--kind".into(), "wav-sine".into()]).unwrap();
    assert_eq!(
        parsed,
        CliCommand::Export {
            kind: "wav-sine".into(),
            input: None,
            output: None,
            format: None,
        }
    );
}

#[test]
fn test_export_cli_rejects_unsupported_formats() {
    let invalid = [
        ("table", "obj"),
        ("wav-sine", "json"),
        ("shader-fractal", "csv"),
        ("actuarial-audit", "wgsl"),
        ("waterfall", "wav"),
    ];
    for (kind, fmt) in invalid {
        let res = parse_args(&[
            "export".into(),
            "--kind".into(),
            kind.into(),
            "--format".into(),
            fmt.into(),
        ]);
        assert!(res.is_err(), "expected `{kind}` to reject `--format {fmt}`");
    }
    assert!(render_text_export("table", None, OutputFormat::Obj).is_err());
}

#[test]
fn test_export_shader_pde_compute_rejects_input() {
    let pde_err = handle_export(
        "shader-pde-compute",
        Some(Path::new("nonexistent.txt")),
        None,
        None,
    )
    .unwrap_err();
    assert!(pde_err.contains("shader-pde-compute"));
    assert!(render_text_export("shader-pde-compute", Some("ignored"), OutputFormat::Wgsl).is_err());
}

#[test]
fn test_export_table_validates_json_strictly() {
    let invalid_payloads = [
        r#"{"headers":[123,"y"],"rows":[[1,2]]}"#,
        r#"{"headers":[],"rows":[]}"#,
        r#"{"headers":["x","y"],"rows":["not-an-array"]}"#,
        r#"{"headers":["x","y"],"rows":[[1.0]]}"#,
        r#"{"headers":["x","y"],"rows":[[1.0, null]]}"#,
        r#"{"headers":["x","y"],"rows":[[1e400, 2.0]]}"#,
        r#"{"name":42,"headers":["x"],"rows":[[1.0]]}"#,
    ];
    for payload in invalid_payloads {
        assert!(
            render_text_export("table", Some(payload), OutputFormat::Csv).is_err(),
            "expected malformed table JSON to fail: {payload}"
        );
    }
}

#[cfg(feature = "actuarial")]
#[test]
fn test_export_actuarial_audit_emits_only_mack_reserving_fields() {
    let csv = render_text_export("actuarial-audit", None, OutputFormat::Csv).unwrap();
    assert!(csv.contains("Mack Chain-Ladder Paid ($)"));
    assert!(csv.contains("Mack Chain-Ladder IBNR ($)"));
    assert!(csv.contains("Mack Chain-Ladder Ultimate ($)"));
    for forbidden in [
        "Whole-Life",
        "Discrete Reserve",
        "Thiele",
        "Pareto Ruin",
        "Exponential Ruin",
        "XL Layer",
        "Buhlmann-Straub",
        "Solvency II",
        "Catastrophe",
        "Clayton",
    ] {
        assert!(
            !csv.contains(forbidden),
            "actuarial-audit CSV must not emit fabricated placeholder `{forbidden}`"
        );
    }

    let json_text = render_text_export("actuarial-audit", None, OutputFormat::Json).unwrap();
    let parsed: Value = serde_json::from_str(&json_text).expect("valid audit json");
    assert_eq!(parsed["scope"], "reserving");
    let summary = parsed["summary"].as_object().expect("summary object");
    assert_eq!(summary.len(), 3);
    assert!(summary["total_paid"].as_f64().unwrap() > 0.0);
    assert!(summary["total_ibnr"].as_f64().unwrap() > 0.0);
    assert!(summary["total_ultimate"].as_f64().unwrap() > summary["total_paid"].as_f64().unwrap());
}

#[cfg(feature = "medicine")]
#[test]
fn test_export_waterfall_evaluates_multi_tier_csv_and_tsv() {
    // Tier 1 ties for all pairs; Tier 2 decides all 4 pairs in favor of treatment
    let two_tier_csv = concat!(
        "arm,survival_days,qol_score\n",
        "treatment,100,90\n",
        "treatment,100,85\n",
        "control,100,60\n",
        "control,100,55\n",
    );
    let json_text =
        render_text_export("waterfall", Some(two_tier_csv), OutputFormat::Json).unwrap();
    let parsed: Value = serde_json::from_str(&json_text).expect("valid waterfall json");
    let tiers = parsed["tiers"].as_array().expect("tiers array");
    assert_eq!(tiers.len(), 2);
    assert_eq!(tiers[0]["label"], "survival_days");
    assert_eq!(tiers[0]["wins"], 0);
    assert_eq!(tiers[0]["ties"], 4);
    assert_eq!(tiers[1]["label"], "qol_score");
    assert_eq!(tiers[1]["wins"], 4);
    assert_eq!(tiers[1]["losses"], 0);

    // 4-tier TSV where Tiers 1..3 tie and Tier 4 decides
    let four_tier_tsv = concat!(
        "arm\tt1\tt2\tt3\tt4\n",
        "treatment\t10\t20\t30\t99\n",
        "treatment\t10\t20\t30\t95\n",
        "control\t10\t20\t30\t50\n",
        "control\t10\t20\t30\t40\n",
    );
    let four_json =
        render_text_export("waterfall", Some(four_tier_tsv), OutputFormat::Json).unwrap();
    let four_parsed: Value = serde_json::from_str(&four_json).expect("valid 4-tier json");
    let four_tiers = four_parsed["tiers"].as_array().expect("4 tiers");
    assert_eq!(four_tiers.len(), 4);
    assert_eq!(four_tiers[3]["label"], "t4");
    assert_eq!(four_tiers[3]["wins"], 4);
}

#[test]
fn test_calibrate_flat_csv_unwraps_strings_without_triple_quotes() {
    let val = json!({
        "target": "battery",
        "rows": 5,
        "formula_like": "=SUM(A1:A2)",
    });
    let csv = format_flat_json_csv(&val);
    assert!(csv.contains("target,battery\n"));
    assert!(!csv.contains("\"\"\"battery\"\"\""));
    assert!(csv.contains("rows,5\n"));
    assert!(csv.contains("formula_like,\"'=SUM(A1:A2)\"\n"));
}

#[cfg(feature = "medicine")]
#[test]
fn test_calibrate_win_ratio_emits_infinity_sentinel_instead_of_null() {
    let csv = concat!(
        "arm,fatal_time,fatal_event,nonfatal_time,nonfatal_event\n",
        "treatment,120.0,0,120.0,0\n",
        "treatment,110.0,0,110.0,0\n",
        "control,60.0,1,55.0,1\n",
        "control,70.0,1,65.0,1\n",
    );
    let out = run_calibrator("win-ratio", "wr.csv", csv).expect("win-ratio calibration");
    assert_eq!(out["win_ratio"], Value::String("Infinity".to_string()));
    assert_eq!(out["win_ratio_is_finite"], Value::Bool(false));
    assert!(out["net_benefit"].as_f64().unwrap() > 0.0);
}

#[cfg(feature = "finance")]
#[test]
fn test_calibrate_portfolio_emits_fitted_moments_correlation_and_ou() {
    let csv = concat!(
        "date,SPY,TLT\n",
        "2026-01-01,0.01,-0.005\n",
        "2026-01-02,-0.02,0.01\n",
        "2026-01-03,0.015,-0.002\n",
        "2026-01-04,0.005,0.003\n",
        "2026-01-05,-0.01,0.004\n",
    );
    let out = run_calibrator("portfolio", "returns.csv", csv).expect("portfolio calibration");
    let moments = out["asset_moments"]
        .as_array()
        .expect("asset_moments array");
    assert_eq!(moments.len(), 2);
    assert_eq!(moments[0]["label"], "SPY");
    assert!(moments[0]["mu"].as_f64().unwrap().is_finite());
    assert!(moments[0]["sigma"].as_f64().unwrap() > 0.0);
    assert!(moments[0]["marginal_u"].as_f64().unwrap().is_finite());
    assert!(out["mean_rho"].as_f64().unwrap().is_finite());
    assert_eq!(out["corr_upper"].as_array().unwrap().len(), 1);
    assert!(out.get("ou_calibrated").is_some());
}

#[cfg(feature = "medicine")]
#[test]
fn test_calibrate_survival_and_composite_win_ratio_emit_domain_estimates() {
    let surv_csv = concat!(
        "arm,time,event\n",
        "treatment,10.0,1\n",
        "treatment,14.0,0\n",
        "treatment,18.0,1\n",
        "control,4.0,1\n",
        "control,6.0,1\n",
        "control,8.0,1\n",
    );
    let surv = run_calibrator("survival", "surv.csv", surv_csv).expect("survival calibration");
    assert!(surv["kaplan_meier_points"].as_u64().unwrap() >= 4);
    assert!(surv["final_survival"].as_f64().unwrap().is_finite());
    let lr = surv["log_rank"].as_object().expect("log_rank object");
    assert!(lr["statistic"].as_f64().unwrap().is_finite());
    assert!(lr["p_value"].as_f64().unwrap().is_finite());
    assert!(surv["hazard_ratio"].as_f64().unwrap() > 0.0);
    assert_eq!(surv["hazard_ratio_is_finite"], Value::Bool(true));

    let comp_csv = concat!(
        "arm,survival,qol\n",
        "treatment,120,80\n",
        "treatment,110,75\n",
        "treatment,90,70\n",
        "control,100,65\n",
        "control,60,60\n",
        "control,50,55\n",
    );
    let comp = run_calibrator("composite-win-ratio", "comp.csv", comp_csv)
        .expect("composite-win-ratio calibration");
    assert_eq!(comp["total_pairs"], 9);
    assert!(comp["wins"].as_u64().unwrap() > comp["losses"].as_u64().unwrap());
    assert!(comp["win_ratio"].as_f64().unwrap() > 1.0);
    assert_eq!(comp["win_ratio_is_finite"], Value::Bool(true));
    assert!(comp["p_value"].as_f64().unwrap().is_finite());
    assert_eq!(comp["tiers"].as_array().unwrap().len(), 2);
}

#[cfg(all(feature = "economics", feature = "analytics"))]
#[test]
fn test_calibrate_glicko2_emits_updated_player_ratings() {
    let csv = concat!(
        "period,player_a,player_b,score_a\n",
        "1,Alice,Bob,1.0\n",
        "1,Alice,Carol,1.0\n",
        "1,Bob,Carol,0.5\n",
    );
    let out = run_calibrator("glicko2", "matches.csv", csv).expect("glicko2 calibration");
    assert_eq!(out["players"], 3);
    assert_eq!(out["periods"], 1);
    assert_eq!(out["matches"], 3);
    let ratings = out["ratings"].as_array().expect("ratings array");
    assert_eq!(ratings.len(), 3);
    let alice = ratings
        .iter()
        .find(|r| r["name"] == "Alice")
        .expect("Alice rating");
    let carol = ratings
        .iter()
        .find(|r| r["name"] == "Carol")
        .expect("Carol rating");
    assert!(alice["rating"].as_f64().unwrap() > 1500.0);
    assert!(carol["rating"].as_f64().unwrap() < 1500.0);
    assert!(alice["rd"].as_f64().unwrap() < 350.0);
}
