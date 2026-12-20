//! Regression tests for CLI solver input contracts, CERA inference, and CLI usability flags.

use crate::cli::{CliCommand, OutputFormat, parse_args};
use crate::io::{parse_stdin_payload, read_bounded_payload};
use crate::solvers::{describe_solver, run_solver, solver_catalog};
use serde_json::Value;
#[cfg(any(feature = "ai", feature = "actuarial", feature = "climate"))]
use serde_json::json;
use std::path::PathBuf;

#[cfg(feature = "ai")]
#[test]
fn test_ai_transformer_rejects_invalid_heads_and_bounds_without_panicking() {
    assert!(run_solver("ai_transformer", &json!({ "d_model": 8, "heads": 3 })).is_err());
    assert!(run_solver("ai_transformer", &json!({ "d_model": 8, "heads": 0 })).is_err());
    assert!(run_solver("ai_transformer", &json!({ "seq_len": 0 })).is_err());
    assert!(run_solver("ai_transformer", &json!({ "seq_len": 65 })).is_err());
    assert!(run_solver("ai_transformer", &json!({ "d_model": 1, "heads": 1 })).is_err());
    assert!(run_solver("ai_transformer", &json!({ "d_model": 129, "heads": 1 })).is_err());

    let ok = run_solver(
        "ai_transformer",
        &json!({ "seq_len": 4, "d_model": 8, "heads": 2 }),
    )
    .expect("valid ai_transformer config must succeed");
    assert_eq!(ok.metrics["rows"], json!(4));
    assert_eq!(ok.metrics["cols"], json!(8));
    assert!(ok.metrics["mean_abs"].as_f64().unwrap().is_finite());
}

#[cfg(feature = "actuarial")]
#[test]
fn test_actuarial_life_rejects_out_of_range_age_and_emits_consistent_age() {
    assert!(run_solver("actuarial_life", &json!({ "age": 96 })).is_err());
    assert!(run_solver("actuarial_life", &json!({ "age": 120 })).is_err());

    for age in [0_usize, 40, 95] {
        let out = run_solver("actuarial_life", &json!({ "age": age }))
            .unwrap_or_else(|e| panic!("valid actuarial age {age} failed: {e}"));
        assert_eq!(out.metrics["age"], json!(age));
        assert_eq!(out.series.len(), 1);
        assert!((out.series[0][0] - (age as f64)).abs() < 1e-12);
        assert!(out.metrics["whole_life_nsp"].as_f64().unwrap().is_finite());
        assert!(out.metrics["annuity_due"].as_f64().unwrap().is_finite());
    }
}

#[cfg(feature = "climate")]
#[test]
fn test_climate_cera_runs_real_inference_and_validates_num_levels() {
    assert!(run_solver("climate_cera", &json!({ "num_levels": 0 })).is_err());
    assert!(run_solver("climate_cera", &json!({ "num_levels": 1 })).is_err());
    assert!(run_solver("climate_cera", &json!({ "num_levels": 33 })).is_err());

    let out = run_solver("climate_cera", &json!({ "num_levels": 6 }))
        .expect("valid climate_cera num_levels must succeed");
    assert_eq!(out.metrics["num_levels"], json!(6));
    assert_eq!(out.metrics["pred_rows"], json!(2));
    assert_eq!(out.metrics["pred_cols"], json!(3));
    assert!(out.metrics["pred_mean"].as_f64().unwrap().is_finite());
    assert!(out.metrics["pred_l2_norm"].as_f64().unwrap().is_finite());
    assert_eq!(out.series.len(), 6);
    assert!(out.series.iter().all(|pair| pair[1].is_finite()));
}

#[test]
fn test_describe_positional_and_example_json_work_for_every_solver() {
    assert_eq!(
        parse_args(&["describe".into(), "ai_transformer".into()]).unwrap(),
        CliCommand::Describe {
            solver: "ai_transformer".into(),
            format: OutputFormat::Text,
        }
    );
    assert_eq!(
        parse_args(&[
            "describe".into(),
            "climate_cera".into(),
            "--format".into(),
            "json".into(),
        ])
        .unwrap(),
        CliCommand::Describe {
            solver: "climate_cera".into(),
            format: OutputFormat::Json,
        }
    );
    assert!(parse_args(&["describe".into(), "a".into(), "b".into()]).is_err());

    for entry in solver_catalog() {
        let schema = describe_solver(entry.id).expect("schema registered");
        let parsed: Value = serde_json::from_str(&schema.example_json).unwrap_or_else(|e| {
            panic!("example_json for `{}` is invalid JSON: {e}", entry.id);
        });
        if entry.available {
            let out = run_solver(entry.id, &parsed).unwrap_or_else(|e| {
                panic!("example_json for `{}` failed execution: {e}", entry.id);
            });
            assert_eq!(out.solver, entry.id);
        }
    }
}

#[test]
fn test_version_list_solvers_and_stdin_dash_cli_parsing() {
    assert_eq!(
        parse_args(&["--version".into()]).unwrap(),
        CliCommand::Version
    );
    assert_eq!(parse_args(&["-V".into()]).unwrap(), CliCommand::Version);
    assert_eq!(
        parse_args(&["list-solvers".into()]).unwrap(),
        CliCommand::ListSolvers {
            format: OutputFormat::Text,
        }
    );
    assert_eq!(
        parse_args(&[
            "run".into(),
            "--solver".into(),
            "linalg_lu".into(),
            "--input".into(),
            "-".into(),
        ])
        .unwrap(),
        CliCommand::Run {
            solver: "linalg_lu".into(),
            input: Some(PathBuf::from("-")),
            output: None,
            format: OutputFormat::Json,
        }
    );
    let raw = read_bounded_payload(b"{\"matrix\":[2,1,5,3],\"rhs\":[3,8]}\n".as_slice(), 1024)
        .expect("read stdin json");
    let payload = parse_stdin_payload(&raw).expect("parse stdin json");
    let out = run_solver("linalg_lu", &payload).expect("run linalg_lu from stdin payload");
    assert_eq!(out.solver, "linalg_lu");
}
