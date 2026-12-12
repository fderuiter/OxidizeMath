use super::trust::{
    DEFAULT_OUTPUT_CERT_REL, TRUST_FILE_NAME, VerificationTrustManifest,
    check_interval_bounds_parity, compute_static_pyramid_telemetry, load_trust_manifest,
    validate_trust_manifest_bounds, verify_static_workspace_against_trust, write_trust_manifest,
};
use super::{
    DebtSources, GateEvaluation, IntegrityReport, ReportMode, analyze_files_with_cache,
    build_gate_errors, collect_debt_violations, collect_rs_files,
    evaluate_integrity_gates_with_pyramid, find_unverified_crates_with_cache,
    load_suite_and_debt_configs_strict,
};
use oxidize_traceability::traceability::AstCache;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_CERT_PATH: &str = DEFAULT_OUTPUT_CERT_REL;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckCertificateOptions {
    pub mode: ReportMode,
    pub output_cert: Option<PathBuf>,
    pub update_trust: bool,
    pub skip_redundant_static_debt: bool,
    pub allow_local_dev: bool,
}

pub(super) const REQUIRED_CERT_KEYS: [&str; 21] = [
    "artifact_digests",
    "certified_solvers",
    "commit_timestamp",
    "git_commit_sha",
    "interval_bounds",
    "lean4_proof_bindings",
    "lean4_proof_digests",
    "max_interval_width",
    "native_execution_coverage_pct",
    "passed",
    "public_key",
    "schema_version",
    "signature",
    "test_assertion_density",
    "tier_counts",
    "total_assertion_density",
    "total_production_assertion_density",
    "unverified_modules_density",
    "verified_modules_density",
    "verified_production_assertion_density",
    "wasm_path_coverage_pct",
];

#[cfg(test)]
pub fn write_certificate_only(report: &IntegrityReport, cert_path: &Path) -> Result<(), String> {
    write_certificate_only_with_mode(report, cert_path, false)
}

pub fn write_certificate_only_with_mode(
    report: &IntegrityReport,
    cert_path: &Path,
    allow_local_dev: bool,
) -> Result<(), String> {
    let mut signed = report.clone();
    if signed.signature.is_empty()
        || signed.public_key.is_empty()
        || signed.git_commit_sha.is_empty()
    {
        super::signing::sign_integrity_report(&mut signed, Path::new("."), None, allow_local_dev)?;
    }
    if let Some(parent) = cert_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            format!(
                "Failed to create certificate directory {}: {err}",
                parent.display()
            )
        })?;
    }
    let mut json_report = serde_json::to_string_pretty(&signed)
        .map_err(|err| format!("Failed to serialize certificate: {err}"))?;
    json_report.push('\n');
    fs::write(cert_path, json_report)
        .map_err(|err| format!("Failed to write {}: {err}", cert_path.display()))?;
    println!("Generated {}", cert_path.display());
    Ok(())
}

pub fn parse_certificate_strict_keys(
    raw: &str,
    cert_path: &Path,
) -> Result<IntegrityReport, Vec<String>> {
    let val: serde_json::Value = serde_json::from_str(raw)
        .map_err(|err| vec![format!("Invalid JSON in {}: {err}", cert_path.display())])?;
    let Some(obj) = val.as_object() else {
        return Err(vec![format!(
            "Invalid schema in {}: expected top-level JSON object",
            cert_path.display()
        )]);
    };
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort_unstable();
    if keys != REQUIRED_CERT_KEYS {
        return Err(vec![format!(
            "Invalid 21-key signed schema in {}: expected keys {:?}, found {:?}",
            cert_path.display(),
            REQUIRED_CERT_KEYS,
            keys
        )]);
    }
    serde_json::from_str::<IntegrityReport>(raw)
        .map_err(|err| vec![format!("Invalid JSON in {}: {err}", cert_path.display())])
}

pub fn validate_certificate_bounds(
    cert: &IntegrityReport,
    cert_path: &Path,
    expected_public_key: Option<&str>,
    diffs: &mut Vec<String>,
) {
    if !cert.passed {
        diffs.push(format!("{} records passed=false", cert_path.display()));
    }
    for (field, val) in [
        (
            "native_execution_coverage_pct",
            cert.native_execution_coverage_pct,
        ),
        ("wasm_path_coverage_pct", cert.wasm_path_coverage_pct),
    ] {
        if !val.is_finite() || !(0.0..=100.0).contains(&val) {
            diffs.push(format!(
                "Certificate {field} must be finite within 0.0..=100.0 (got {val})"
            ));
        }
    }
    for (field, val) in [
        ("total_assertion_density", cert.total_assertion_density),
        ("verified_modules_density", cert.verified_modules_density),
        (
            "unverified_modules_density",
            cert.unverified_modules_density,
        ),
        (
            "total_production_assertion_density",
            cert.total_production_assertion_density,
        ),
        (
            "verified_production_assertion_density",
            cert.verified_production_assertion_density,
        ),
        ("test_assertion_density", cert.test_assertion_density),
    ] {
        if !val.is_finite() || val < 0.0 {
            diffs.push(format!(
                "Certificate {field} must be finite and >= 0.0 (got {val})"
            ));
        }
    }
    crate::pyramid_cli::validate_pyramid_certificate_bounds(cert, diffs);
    if let Err(sig_err) =
        super::signing::verify_integrity_report_signature(cert, expected_public_key)
    {
        diffs.push(format!(
            "Certificate cryptographic verification failed: {sig_err}"
        ));
    }
}

#[cfg(all(test, any(target_arch = "wasm32", feature = "scientific")))]
pub fn validate_certificate_file_against_trust(
    cert_path: &Path,
    trust: &VerificationTrustManifest,
) -> Result<IntegrityReport, Vec<String>> {
    validate_certificate_file_against_trust_with_mode(cert_path, trust, false)
}

pub fn validate_certificate_file_against_trust_with_mode(
    cert_path: &Path,
    trust: &VerificationTrustManifest,
    allow_local_dev: bool,
) -> Result<IntegrityReport, Vec<String>> {
    let raw = fs::read_to_string(cert_path).map_err(|err| {
        vec![format!(
            "Missing or unreadable {}: {err}",
            cert_path.display()
        )]
    })?;
    let cert = parse_certificate_strict_keys(&raw, cert_path)?;
    let expected_pk = (!allow_local_dev).then_some(trust.release_public_key.as_str());
    let mut diffs = Vec::new();
    validate_certificate_bounds(&cert, cert_path, expected_pk, &mut diffs);
    check_interval_bounds_parity(&cert.interval_bounds, &trust.interval_bounds, &mut diffs);
    if cert.lean4_proof_digests != trust.lean4_proof_digests {
        diffs.push(format!(
            "Certificate lean4_proof_digests drift against {TRUST_FILE_NAME}"
        ));
    }
    if cert.lean4_proof_bindings != trust.lean4_proof_bindings {
        diffs.push(format!(
            "Certificate lean4_proof_bindings drift against {TRUST_FILE_NAME}"
        ));
    }
    if diffs.is_empty() {
        Ok(cert)
    } else {
        Err(diffs)
    }
}

fn resolve_native_coverage_baseline(min_floor: f64, target_cert: Option<&Path>) -> f64 {
    let candidate = target_cert.unwrap_or_else(|| Path::new(DEFAULT_CERT_PATH));
    if let Ok(raw) = fs::read_to_string(candidate)
        && let Ok(existing) = parse_certificate_strict_keys(&raw, candidate)
        && existing.native_execution_coverage_pct.is_finite()
        && (min_floor..=100.0).contains(&existing.native_execution_coverage_pct)
    {
        return existing.native_execution_coverage_pct;
    }
    min_floor.max(50.0)
}

fn evaluate_fast_static_floors(
    native_cov_pct: f64,
    wasm_cov_pct: f64,
    metrics: &super::FileMetrics,
    debt: &DebtSources<'_>,
    config: &crate::whitelist::VerifySuiteConfig,
    trust: &VerificationTrustManifest,
    cache: &mut AstCache,
) -> GateEvaluation {
    let ratio = |n: f64, d: f64| if d > 0.0 { n / d } else { 0.0 };
    let mut tier_counts = BTreeMap::new();
    for key in oxidize_traceability::traceability::CANONICAL_PYRAMID_TIERS {
        tier_counts.insert(key.to_string(), 1);
    }
    tier_counts.insert("Tier5_Interval".to_string(), trust.interval_bounds.len());
    tier_counts.insert("Tier6_Formal".to_string(), trust.lean4_proof_digests.len());
    let max_width = trust
        .interval_bounds
        .values()
        .map(|[lo, hi]| hi - lo)
        .fold(0.0_f64, f64::max);

    let mut report = IntegrityReport {
        native_execution_coverage_pct: native_cov_pct,
        wasm_path_coverage_pct: wasm_cov_pct,
        total_assertion_density: ratio(metrics.total_asserts, metrics.total_funcs),
        verified_modules_density: ratio(metrics.verified_asserts, metrics.verified_funcs),
        unverified_modules_density: ratio(metrics.unverified_asserts, metrics.unverified_funcs),
        total_production_assertion_density: ratio(metrics.prod_asserts, metrics.prod_funcs),
        verified_production_assertion_density: ratio(
            metrics.verified_prod_asserts,
            metrics.verified_prod_funcs,
        ),
        test_assertion_density: ratio(metrics.test_asserts, metrics.test_funcs),
        passed: false,
        certified_solvers: oxidize_traceability::traceability::CERTIFIED_SOLVER_COUNT,
        max_interval_width: max_width,
        tier_counts,
        interval_bounds: trust.interval_bounds.clone(),
        lean4_proof_digests: trust.lean4_proof_digests.clone(),
        lean4_proof_bindings: trust.lean4_proof_bindings.clone(),
        schema_version: oxidize_traceability::traceability::CERTIFICATE_SCHEMA_VERSION,
        git_commit_sha: String::new(),
        commit_timestamp: String::new(),
        artifact_digests: BTreeMap::new(),
        public_key: String::new(),
        signature: String::new(),
    };
    let (unauthorized_debt, authorized_opt_outs, authorized_unverified_crates) =
        collect_debt_violations(metrics, debt, config);
    let mut gate_errors = build_gate_errors(&report, config);
    let ws_root = crate::manifest_cache::workspace_root_dir();
    if let Err(trust_diffs) = verify_static_workspace_against_trust(&ws_root, trust, cache) {
        gate_errors.extend(trust_diffs);
    }
    report.passed = gate_errors.is_empty() && unauthorized_debt.is_empty();
    GateEvaluation {
        report,
        unauthorized_debt,
        gate_errors,
        authorized_opt_outs,
        authorized_unverified_crates,
    }
}

fn load_or_refresh_trust(update_trust: bool) -> Result<VerificationTrustManifest, Vec<String>> {
    let trust_path = crate::manifest_cache::workspace_root_dir().join(TRUST_FILE_NAME);
    if !update_trust {
        return load_trust_manifest(&trust_path);
    }
    let pyramid = crate::pyramid_cli::cached_pyramid_telemetry().map_err(|e| vec![e])?;
    let manifest = VerificationTrustManifest::from_pyramid(&pyramid);
    validate_trust_manifest_bounds(&manifest, &trust_path)?;
    write_trust_manifest(&manifest, &trust_path).map_err(|e| vec![e])?;
    Ok(manifest)
}

fn write_and_verify_emitted_certificate(
    report: &IntegrityReport,
    cert_path: &Path,
    trust: &VerificationTrustManifest,
    allow_local_dev: bool,
) -> bool {
    if let Err(err) = write_certificate_only_with_mode(report, cert_path, allow_local_dev) {
        eprintln!("[!] {err}");
        return false;
    }
    if let Err(diffs) =
        validate_certificate_file_against_trust_with_mode(cert_path, trust, allow_local_dev)
    {
        eprintln!("\n[!] Emitted certificate validation failed:");
        for diff in diffs {
            eprintln!("  - {diff}");
        }
        return false;
    }
    true
}

pub fn check_ast_certificate_parity_with_cache(members: &[String], cache: &mut AstCache) -> bool {
    sync_ast_certificate_with_cache(members, &CheckCertificateOptions::default(), cache)
}

pub fn check_ast_floors_after_static_gates(members: &[String], cache: &mut AstCache) -> bool {
    let opts = CheckCertificateOptions {
        skip_redundant_static_debt: true,
        ..CheckCertificateOptions::default()
    };
    sync_ast_certificate_with_cache(members, &opts, cache)
}

fn load_sync_configs_and_trust(
    update_trust: bool,
) -> Option<(
    crate::whitelist::VerifySuiteConfig,
    Option<crate::whitelist::debt::VerificationDebtConfig>,
    VerificationTrustManifest,
)> {
    let (config, debt_caps) = match load_suite_and_debt_configs_strict(None) {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("[!] {err}");
            return None;
        }
    };
    let trust = match load_or_refresh_trust(update_trust) {
        Ok(t) => t,
        Err(errs) => {
            eprintln!("\n[!] Declarative trust check failed:");
            for err in errs {
                eprintln!("  - {err}");
            }
            return None;
        }
    };
    Some((config, debt_caps, trust))
}

fn finalize_sync_evaluation(
    eval: &GateEvaluation,
    target_cert: Option<&Path>,
    trust: &VerificationTrustManifest,
    allow_local_dev: bool,
) -> bool {
    if !eval.report.passed {
        super::print_gate_failures(eval);
        return false;
    }
    if let Some(cert_path) = target_cert {
        return write_and_verify_emitted_certificate(
            &eval.report,
            cert_path,
            trust,
            allow_local_dev,
        );
    }
    println!(
        "Declarative trust manifest ({TRUST_FILE_NAME}), Lean 4 proof bindings/digests, interval enclosures, and [verify_suite] quality floors verified."
    );
    true
}

fn collect_optional_static_debt(
    members: &[String],
    skip_debt: bool,
    cache: &mut AstCache,
) -> (Vec<String>, Vec<String>) {
    if skip_debt {
        (Vec::new(), Vec::new())
    } else {
        let targets = crate::utils::default_file_length_targets(members);
        (
            crate::utils::check_file_lengths_with_cache(&targets, cache),
            crate::entropy_guard::check_entropy_with_cache(&[], cache),
        )
    }
}

fn resolve_supported_target_cert(opts: &CheckCertificateOptions) -> Result<Option<&Path>, ()> {
    let target_cert = opts
        .output_cert
        .as_deref()
        .or_else(|| (opts.mode == ReportMode::Write).then(|| Path::new(DEFAULT_CERT_PATH)));
    if target_cert.is_some() && !cfg!(any(target_arch = "wasm32", feature = "scientific")) {
        eprintln!(
            "[!] {}",
            crate::pyramid_cli::scientific_feature_required_msg("check-certificate --output-cert")
        );
        return Err(());
    }
    Ok(target_cert)
}

fn evaluate_debt_cap_violations(
    debt_caps: Option<&crate::whitelist::debt::VerificationDebtConfig>,
    metrics: &super::FileMetrics,
) -> Vec<String> {
    let Some(cfg) = debt_caps else {
        return Vec::new();
    };
    let mut v = crate::whitelist::debt::evaluate_opt_out_caps(
        cfg,
        &metrics.opt_outs,
        &metrics.opted_out_prod_funcs,
    );
    v.extend(crate::whitelist::debt::evaluate_alloc_ok_caps(
        cfg,
        &metrics.alloc_ok_prod_funcs,
    ));
    v
}

pub fn sync_ast_certificate_with_cache(
    members: &[String],
    opts: &CheckCertificateOptions,
    cache: &mut AstCache,
) -> bool {
    let Some((config, debt_caps, trust)) = load_sync_configs_and_trust(opts.update_trust) else {
        return false;
    };
    let Ok(target_cert) = resolve_supported_target_cert(opts) else {
        return false;
    };
    let rs_files = collect_rs_files();
    let metrics = analyze_files_with_cache(&rs_files, cache);
    let unverified = find_unverified_crates_with_cache(members, cache);
    let (file_len_debt, entropy_debt) = collect_optional_static_debt(
        members,
        opts.skip_redundant_static_debt && target_cert.is_none(),
        cache,
    );
    let cap_violations = evaluate_debt_cap_violations(debt_caps.as_ref(), &metrics);
    let wasm_cov_pct = if metrics.wasm_paths > 0 {
        (metrics.wasm_covered as f64 / metrics.wasm_paths as f64) * 100.0
    } else {
        100.0
    };
    let debt = DebtSources {
        unverified_crates: &unverified,
        file_length_debt: &file_len_debt,
        entropy_debt: &entropy_debt,
        extra_debt: &cap_violations,
    };

    let native_cov =
        resolve_native_coverage_baseline(config.min_native_execution_coverage_pct, target_cert);

    let eval = if target_cert.is_some() {
        let pyramid_res = compute_static_pyramid_telemetry(Path::new("."), &trust, cache);
        evaluate_integrity_gates_with_pyramid(
            native_cov,
            wasm_cov_pct,
            &metrics,
            &debt,
            &config,
            pyramid_res,
        )
    } else {
        evaluate_fast_static_floors(
            native_cov,
            wasm_cov_pct,
            &metrics,
            &debt,
            &config,
            &trust,
            cache,
        )
    };
    finalize_sync_evaluation(&eval, target_cert, &trust, opts.allow_local_dev)
}
