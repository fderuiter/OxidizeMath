//! Unit and integration tests for `oxidize-cli` subcommands, bounds, fixtures, and offline verification.

use crate::cli::{CliCommand, OutputFormat, parse_args};
use crate::io::{
    MAX_INPUT_BYTES, format_solver_output, parse_csv_payload, parse_stdin_payload,
    read_bounded_payload,
};
use crate::solvers::{describe_solver, run_solver, solver_catalog};
use crate::summary_banner;
use crate::verify::run_offline_verification;
use oxidize_traceability::traceability::{
    LeanProofBinding, TraceabilityManifestPayload, TraceabilityReport, VerificationCertificate,
    sha256_hex,
};
use oxidizemath::prelude::TheoryDescribable;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(label: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "oxidize_cli_test_{}_{}_{}",
        std::process::id(),
        seq,
        label
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn test_summary_banner_reports_version_and_catalog_hint() {
    let text = summary_banner();
    assert!(text.contains("oxidize-cli v"));
    assert!(text.contains("--package oxidize-cli"));
    let tier = oxidizemath::fit::FitModel::Linear.maturity_tier();
    assert!(text.contains(&format!("tier: {tier:?}")));
}

#[test]
fn test_cli_flag_parsing_covers_all_subcommands() {
    assert_eq!(parse_args(&[]).unwrap(), CliCommand::Banner);
    assert_eq!(parse_args(&["--help".into()]).unwrap(), CliCommand::Help);
    assert_eq!(
        parse_args(&["--version".into()]).unwrap(),
        CliCommand::Version
    );
    assert_eq!(parse_args(&["-V".into()]).unwrap(), CliCommand::Version);
    assert_eq!(
        parse_args(&[
            "describe".into(),
            "--solver".into(),
            "analytics_glicko2".into(),
            "--format".into(),
            "json".into(),
        ])
        .unwrap(),
        CliCommand::Describe {
            solver: "analytics_glicko2".into(),
            format: OutputFormat::Json,
        }
    );
    assert!(
        parse_args(&[
            "describe".into(),
            "--solver".into(),
            "linalg_lu".into(),
            "--format".into(),
            "csv".into(),
        ])
        .is_err()
    );
    assert_eq!(
        parse_args(&["list-solvers".into(), "--format".into(), "json".into()]).unwrap(),
        CliCommand::ListSolvers {
            format: OutputFormat::Json
        }
    );
    assert_eq!(
        parse_args(&[
            "run".into(),
            "--solver".into(),
            "linalg_lu".into(),
            "--format".into(),
            "csv".into(),
        ])
        .unwrap(),
        CliCommand::Run {
            solver: "linalg_lu".into(),
            input: None,
            output: None,
            format: OutputFormat::Csv,
        }
    );
    assert!(parse_args(&["verify-certificate".into()]).is_err());
    assert!(parse_args(&["unknown-cmd".into()]).is_err());
}

#[test]
fn test_all_six_tier2_engines_execute_and_respect_bounds() {
    let empty = Value::Object(Map::new());
    for id in [
        "linalg_lu",
        "opt_linear_fit",
        "diffeq_rk4",
        "pde_heat_1d",
        "spectral_fft",
        "symbolic_poly",
        "prob_beta_binomial",
    ] {
        let out = run_solver(id, &empty).unwrap_or_else(|e| panic!("engine `{id}` failed: {e}"));
        assert_eq!(out.solver, id);
        let json_text = format_solver_output(&out, OutputFormat::Json).unwrap();
        assert!(json_text.contains(id));
        let csv_text = format_solver_output(&out, OutputFormat::Csv).unwrap();
        assert!(csv_text.contains(','));
    }

    // Bounds enforcement against MAX_GRID_SIZE and MAX_ITERATIONS
    let too_large = json!({ "grid_size": 5000 });
    assert!(run_solver("pde_heat_1d", &too_large).is_err());
    let too_many_steps = json!({ "steps": 99_999 });
    assert!(run_solver("diffeq_rk4", &too_many_steps).is_err());
}

#[test]
fn test_csv_table_input_runs_linear_fit() {
    let csv = "x,y\n0,1\n1,3\n2,5\n3,7\n";
    let payload = parse_csv_payload(csv).expect("parse csv points");
    let out = run_solver("opt_linear_fit", &payload).expect("linear fit from CSV");
    let r2 = out.metrics["r_squared"].as_f64().unwrap();
    assert!((r2 - 1.0).abs() < 1e-12);
}

#[test]
fn test_csv_quoted_kv_parsing_and_formula_safe_csv_output() {
    let kv_csv =
        "\u{feff}# header comment\nkey,value\n\"label, one\",\"hello, \"\"world\"\"\"\nsteps,10\n";
    let parsed = parse_csv_payload(kv_csv).expect("parse quoted kv csv");
    assert_eq!(parsed["label, one"], json!("hello, \"world\""));
    assert_eq!(parsed["steps"], json!(10));

    assert!(parse_csv_payload("\"unterminated,1\n").is_err());

    let mut metrics = Map::new();
    metrics.insert("=cmd|'/C calc'!A0".to_string(), json!("+SUM(A1:A2)"));
    metrics.insert("comma,key".to_string(), json!("say \"hi\""));
    metrics.insert("safe_metric".to_string(), json!(42));
    metrics.insert("negative_metric".to_string(), json!(-65.0));
    metrics.insert("sci_metric".to_string(), json!(1e-6));
    metrics.insert("neg_sci_metric".to_string(), json!(-1.5e-7));
    metrics.insert("flag_metric".to_string(), json!(true));
    metrics.insert("null_metric".to_string(), Value::Null);
    let out = crate::io::SolverOutput {
        solver: "test_solver",
        metrics,
        series: Vec::new(),
        obj_mesh: None,
    };
    let csv = format_solver_output(&out, OutputFormat::Csv).expect("format csv");
    assert!(csv.starts_with("metric,value\n"));
    assert!(csv.contains("\"'=cmd|'/C calc'!A0\",\"'+SUM(A1:A2)\"\n"));
    assert!(csv.contains("\"comma,key\",\"say \"\"hi\"\"\"\n"));
    assert!(csv.contains("safe_metric,42\n"));
    assert!(csv.contains("negative_metric,-65.0\n"));
    assert!(csv.contains("sci_metric,1e-6\n"));
    assert!(csv.contains("neg_sci_metric,-1.5e-7\n"));
    assert!(csv.contains("flag_metric,true\n"));
    assert!(csv.contains("null_metric,null\n"));
}

#[test]
fn test_solver_catalog_registers_all_engines_and_domains() {
    let catalog = solver_catalog();
    assert_eq!(catalog.len(), 21);
    assert!(catalog.iter().any(|s| s.id == "linalg_lu" && s.available));
    assert!(
        catalog
            .iter()
            .any(|s| s.id == "prob_beta_binomial" && s.available)
    );
    assert!(catalog.iter().any(|s| s.id == "analytics_glicko2"));
    assert!(catalog.iter().any(|s| s.id == "analytics_roughness"));
    assert!(catalog.iter().any(|s| s.id == "cs_isosurface_torus"));
    assert!(catalog.iter().any(|s| s.id == "or_eoq"));
    for entry in &catalog {
        let schema = describe_solver(entry.id).expect("every catalog solver has a schema");
        assert_eq!(schema.id, entry.id);
        assert!(!schema.parameters.is_empty());
    }
    assert!(describe_solver("nonexistent_solver").is_err());
}

#[test]
fn test_every_available_solver_rejects_unknown_fields() {
    let bad_payload = json!({ "__unknown_typo_field__": 123 });
    for entry in solver_catalog().into_iter().filter(|e| e.available) {
        let res = run_solver(entry.id, &bad_payload);
        assert!(
            res.is_err(),
            "solver `{}` must reject unknown JSON fields",
            entry.id
        );
    }
}

#[test]
fn test_csv_output_preserves_metrics_and_series_with_rfc4180_escaping() {
    let out = run_solver("opt_linear_fit", &Value::Object(Map::new())).expect("linear fit");
    let csv = format_solver_output(&out, OutputFormat::Csv).expect("csv output");
    assert!(csv.starts_with("# metric,value\n"));
    assert!(csv.contains("# r_squared,"));
    assert!(csv.contains("# formula,\"y = "));
    assert!(csv.contains("\nx,y\n"));
    let roundtrip = parse_csv_payload(&csv).expect("round-trip series from csv with metric header");
    assert_eq!(roundtrip["points"].as_array().unwrap().len(), 4);
}

#[test]
fn test_bounded_stdin_reads_json_and_csv_and_enforces_cap() {
    let json_raw = read_bounded_payload(b"{\"degree\":1}".as_slice(), 64).expect("bounded json");
    let parsed_json = parse_stdin_payload(&json_raw).expect("parse json stdin");
    assert_eq!(parsed_json["degree"], json!(1));

    let csv_raw = read_bounded_payload(b"x,y\n0,1\n1,3\n".as_slice(), 64).expect("bounded csv");
    let parsed_csv = parse_stdin_payload(&csv_raw).expect("parse csv stdin");
    assert_eq!(parsed_csv["points"].as_array().unwrap().len(), 2);

    let over_cap = vec![b'a'; 65];
    assert!(read_bounded_payload(over_cap.as_slice(), 64).is_err());
    assert!(parse_stdin_payload("   ").is_err());
    assert_eq!(MAX_INPUT_BYTES, 8 * 1024 * 1024);
}

#[cfg(feature = "analytics")]
#[test]
fn test_analytics_glicko2_and_roughness_solvers() {
    let glicko = run_solver("analytics_glicko2", &Value::Object(Map::new())).expect("glicko2");
    let rating = glicko.metrics["rating"].as_f64().unwrap();
    assert!(rating > 1700.0 && rating < 1800.0);
    assert_eq!(glicko.metrics["matches_played"], json!(1));

    let rough = run_solver("analytics_roughness", &Value::Object(Map::new())).expect("roughness");
    assert!(rough.metrics["roughness"].as_f64().unwrap() > 0.0);
}

#[cfg(feature = "cs")]
#[test]
fn test_cs_isosurface_emits_wavefront_obj() {
    let out = run_solver("cs_isosurface_torus", &json!({ "dim": 12 })).expect("torus mesh");
    let obj = format_solver_output(&out, OutputFormat::Obj).expect("obj mesh text");
    assert!(obj.contains("v "));
    assert!(obj.contains("f "));
}

fn sample_certificate() -> VerificationCertificate {
    let mut tier_counts = BTreeMap::new();
    for tier in [
        "Tier1_Convergence",
        "Tier2_Properties",
        "Tier3_Fixtures",
        "Tier4_Stochastic",
        "Tier5_Intervals",
        "Tier6_Formal",
    ] {
        tier_counts.insert(tier.to_string(), 5);
    }
    let mut interval_bounds = BTreeMap::new();
    interval_bounds.insert("unit".to_string(), [0.9999999, 1.0000001]);
    let mut digests = BTreeMap::new();
    digests.insert("Proof.lean".to_string(), "a".repeat(64));
    let mut bindings = BTreeMap::new();
    bindings.insert(
        "Proof.lean".to_string(),
        LeanProofBinding {
            kernel_verified: true,
            rust_modules: vec!["pure_math".to_string()],
            theorems: vec!["unit_ok".to_string()],
        },
    );
    let mut cert = VerificationCertificate {
        native_execution_coverage_pct: 84.5,
        wasm_path_coverage_pct: 78.0,
        total_assertion_density: 0.72,
        verified_modules_density: 0.61,
        unverified_modules_density: 0.45,
        total_production_assertion_density: 0.05,
        verified_production_assertion_density: 0.14,
        test_assertion_density: 3.4,
        passed: true,
        certified_solvers: 55,
        max_interval_width: 1e-7,
        tier_counts,
        interval_bounds,
        lean4_proof_digests: digests,
        lean4_proof_bindings: bindings,
        schema_version: 2,
        git_commit_sha: "0".repeat(40),
        commit_timestamp: "1970-01-01T00:00:00Z".to_string(),
        artifact_digests: BTreeMap::new(),
        public_key: String::new(),
        signature: String::new(),
    };
    cert.sign_with_seed(&[42u8; 32]);
    cert
}

#[test]
fn test_offline_certificate_manifest_and_sha256sums_verification_in_empty_dir() {
    let dir = fresh_temp_dir("offline_cert");
    let asset_path = dir.join("release.tar.gz");
    fs::write(&asset_path, b"release-archive-bytes").unwrap();

    let mut cert = sample_certificate();
    cert.artifact_digests.insert(
        "release.tar.gz".to_string(),
        sha256_hex(b"release-archive-bytes"),
    );
    cert.sign_with_seed(&[42u8; 32]);
    let test_pk = cert.public_key.clone();

    let cert_path = dir.join("Verification_Certificate.json");
    let cert_json = serde_json::to_string_pretty(&cert).unwrap();
    fs::write(&cert_path, &cert_json).unwrap();

    let manifest = TraceabilityManifestPayload {
        report: TraceabilityReport::default(),
        certificate: Some(cert),
    };
    let manifest_path = dir.join("traceability_manifest.json");
    let manifest_json = serde_json::to_string_pretty(&manifest).unwrap();
    fs::write(&manifest_path, &manifest_json).unwrap();

    let sums_path = dir.join("SHA256SUMS");
    let sums_body = format!(
        "{}  Verification_Certificate.json\n{}  traceability_manifest.json\n",
        sha256_hex(cert_json.as_bytes()),
        sha256_hex(manifest_json.as_bytes()),
    );
    fs::write(&sums_path, sums_body).unwrap();

    // Unpinned self-signed key MUST fail default pinned verification
    assert!(
        run_offline_verification(Some(&cert_path), None, None, Some(&dir), None).is_err(),
        "self-signed cert must fail default pinned release key check"
    );

    let summary = run_offline_verification(
        Some(&cert_path),
        Some(&manifest_path),
        Some(&sums_path),
        Some(&dir),
        Some(&test_pk),
    )
    .expect("offline verification must succeed with matching --public-key");
    assert_eq!(summary.checked_certificates, 2);
    assert_eq!(summary.checked_manifest_files, 1);
    assert_eq!(summary.verified_checksum_files, 4);

    // Tampering with an artifact covered by artifact_digests must fail closed
    fs::write(&asset_path, b"tampered-bytes").unwrap();
    assert!(
        run_offline_verification(Some(&cert_path), None, None, Some(&dir), Some(&test_pk)).is_err(),
        "tampered artifact must fail artifact_digests verification"
    );

    // Tampering with a file must fail SHA-256 verification
    fs::write(&cert_path, format!("{cert_json}\n ")).unwrap();
    assert!(
        run_offline_verification(None, None, Some(&sums_path), Some(&dir), None).is_err(),
        "tampered file must fail SHA256SUMS verification"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_calibrate_and_export_cli_parsing_and_execution() {
    let cal_cmd = parse_args(&[
        "calibrate".into(),
        "--target".into(),
        "battery".into(),
        "--input".into(),
        "lab.csv".into(),
        "--format".into(),
        "json".into(),
    ])
    .expect("parse calibrate");
    assert!(matches!(cal_cmd, CliCommand::Calibrate { .. }));

    let exp_cmd = parse_args(&[
        "export".into(),
        "--kind".into(),
        "shader-domain-coloring".into(),
        "--format".into(),
        "wgsl".into(),
    ])
    .expect("parse export");
    assert!(matches!(exp_cmd, CliCommand::Export { .. }));

    let wgsl = crate::export::render_text_export(
        "shader-domain-coloring",
        Some("z^2 + c"),
        OutputFormat::Wgsl,
    )
    .expect("domain coloring wgsl");
    assert!(wgsl.contains("@fragment"));

    let pde_wgsl =
        crate::export::render_text_export("shader-pde-compute", None, OutputFormat::Wgsl)
            .expect("pde compute wgsl");
    assert!(pde_wgsl.contains("@compute"));

    let table_csv = crate::export::render_text_export("table", None, OutputFormat::Csv)
        .expect("default table csv");
    assert!(table_csv.contains("x,y"));

    #[cfg(feature = "engineering")]
    {
        let bat = crate::calibrate::run_calibrator(
            "battery",
            "lab.csv",
            "cycles,soh\n0,1.0\n250,0.94\n500,0.89\n1000,0.82\n1500,0.76\n",
        )
        .expect("battery calibrator");
        assert_eq!(bat["rows"], 5);
    }
    #[cfg(feature = "actuarial")]
    {
        let tri = crate::calibrate::run_calibrator(
            "loss-triangle",
            "claims.csv",
            "100,150,180\n120,175\n140\n",
        )
        .expect("loss triangle calibrator");
        assert_eq!(tri["origin_years"], 3);
        let audit = crate::export::render_text_export("actuarial-audit", None, OutputFormat::Csv)
            .expect("actuarial audit csv");
        assert!(audit.contains("Mack Chain-Ladder IBNR"));
    }
}
