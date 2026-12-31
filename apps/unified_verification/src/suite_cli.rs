use crate::{
    api_drift, ast_visitor, batch, entropy_guard, manifest_cache, policy_audit, profile,
    pyramid_cli, records, report,
};
use ci_verification::vulnerabilities;
use std::path::PathBuf;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VerifySuiteOptions {
    pub mode: report::ReportMode,
    pub auto_fix: bool,
    pub coverage_only: bool,
    pub output_report_path: Option<PathBuf>,
    pub update_trust: bool,
    pub allow_local_dev: bool,
}

pub(crate) fn parse_non_empty_output_path(raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("--output-cert requires a non-empty file path".to_string());
    }
    Ok(PathBuf::from(trimmed))
}

pub(crate) fn parse_verify_suite_args(args: &[String]) -> Result<VerifySuiteOptions, String> {
    let mut saw_check = false;
    let mut saw_write = false;
    let mut auto_fix = false;
    let mut coverage_only = false;
    let mut output_report_path = None;
    let mut update_trust = false;
    let mut allow_local_dev = false;

    let mut idx = 0usize;
    while idx < args.len() {
        let arg = args[idx].as_str();
        match arg {
            "--check" => saw_check = true,
            "--write" => saw_write = true,
            "--auto-fix" => auto_fix = true,
            "--coverage-only" => coverage_only = true,
            "--update-trust" | "--write-trust" => update_trust = true,
            "--allow-local-dev" => allow_local_dev = true,
            "--output-cert" => {
                idx += 1;
                let Some(next) = args.get(idx) else {
                    return Err("Missing value for --output-cert <path>".to_string());
                };
                output_report_path = Some(parse_non_empty_output_path(next)?);
            }
            _ if arg.starts_with("--output-cert=") => {
                let raw = &arg["--output-cert=".len()..];
                output_report_path = Some(parse_non_empty_output_path(raw)?);
            }
            other => {
                return Err(format!(
                    "Unknown verify-suite flag `{other}` (expected `--check`, `--write`, `--coverage-only`, `--output-cert <path>`, `--write-trust`, `--update-trust`, or `--write --auto-fix`)"
                ));
            }
        }
        idx += 1;
    }
    if saw_write && saw_check {
        return Err("Cannot pass `--write` together with `--check` to `verify-suite`".to_string());
    }
    let mode = if saw_write {
        report::ReportMode::Write
    } else {
        report::ReportMode::Check
    };
    if auto_fix && mode != report::ReportMode::Write {
        return Err(
            "`--auto-fix` requires `--write` so read-only `--check` mode never mutates files"
                .to_string(),
        );
    }
    Ok(VerifySuiteOptions {
        mode,
        auto_fix,
        coverage_only,
        output_report_path,
        update_trust,
        allow_local_dev,
    })
}

pub(crate) fn run_security_checks_with_hooks(
    member_refs: &[&str],
    auto_fix: bool,
    cache: &mut oxidize_traceability::traceability::AstCache,
    manifest_cache: &mut manifest_cache::ManifestCache,
    check_osv: fn() -> bool,
    check_deps_ast: fn() -> bool,
) -> (bool, Vec<String>) {
    println!("Running security and traceability checks...");
    let mut passed_security = true;

    if !profile::check_profiles_with_cache(member_refs, auto_fix, manifest_cache) {
        passed_security = false;
    }
    if !check_osv() {
        passed_security = false;
    }
    if !check_deps_ast() {
        passed_security = false;
    }
    if !ast_visitor::run_clone_detector_with_cache(cache) {
        passed_security = false;
    }
    if !batch::run_traceability_with_cache(auto_fix, cache) {
        passed_security = false;
    }
    if !policy_audit::run_policy_audit_with_caches(member_refs, cache, manifest_cache) {
        passed_security = false;
    }
    let entropy_debt = entropy_guard::check_entropy_with_cache(&[], cache);
    if !entropy_debt.is_empty() {
        for item in &entropy_debt {
            println!("{item}");
        }
        passed_security = false;
    }
    (passed_security, entropy_debt)
}

fn run_security_checks(
    member_refs: &[&str],
    auto_fix: bool,
    cache: &mut oxidize_traceability::traceability::AstCache,
    manifest_cache: &mut manifest_cache::ManifestCache,
) -> Vec<String> {
    let (passed_security, entropy_debt) = run_security_checks_with_hooks(
        member_refs,
        auto_fix,
        cache,
        manifest_cache,
        vulnerabilities::check_osv_vulnerabilities,
        ast_visitor::run_ast_visitor,
    );
    if !passed_security {
        eprintln!("Security verification failed!");
        std::process::exit(1);
    }
    entropy_debt
}

pub(crate) fn evaluate_coverage_and_report_in_dir_with<F>(
    ws_root: &std::path::Path,
    members: &[String],
    entropy_debt: &[String],
    opts: &VerifySuiteOptions,
    cache: &mut oxidize_traceability::traceability::AstCache,
    collect_cov: F,
) -> Result<bool, String>
where
    F: FnOnce(report::ReportMode) -> Result<serde_json::Value, String>,
{
    println!("Gathering native execution coverage...");

    let cov_json = collect_cov(opts.mode)?;
    let rs_files = report::collect_rs_files_in_dir(ws_root);
    let (native_lines_total, native_lines_covered) = report::parse_coverage(&cov_json);
    let m = report::analyze_files_with_cache(&rs_files, cache);
    let unverified_crates =
        report::find_unverified_crates_in_dir_with_cache(ws_root, members, cache);
    let file_len_debt = if opts.coverage_only {
        Vec::new()
    } else {
        let targets: Vec<String> = crate::utils::default_file_length_targets(members)
            .into_iter()
            .map(|t| {
                manifest_cache::resolve_workspace_path_from(ws_root, &t)
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        crate::utils::check_file_lengths_with_cache(&targets, cache)
    };

    let native_cov_pct = if native_lines_total > 0.0 {
        native_lines_covered / native_lines_total * 100.0
    } else {
        0.0
    };
    let wasm_cov_pct = if m.wasm_paths > 0 {
        (m.wasm_covered as f64 / m.wasm_paths as f64) * 100.0
    } else {
        100.0
    };

    let debt = report::DebtSources {
        unverified_crates: &unverified_crates,
        file_length_debt: &file_len_debt,
        entropy_debt,
        extra_debt: &[],
    };
    Ok(report::run_report_in_dir_with_options(
        ws_root,
        native_cov_pct,
        wasm_cov_pct,
        &m,
        &debt,
        report::ReportRunOptions {
            mode: opts.mode,
            output_report_path: opts.output_report_path.as_deref(),
            update_trust: opts.update_trust,
            allow_local_dev: opts.allow_local_dev,
        },
    ))
}

fn run_default_verify_suite_static_gates(
    members: &[String],
    auto_fix: bool,
    update_trust: bool,
    cache: &mut oxidize_traceability::traceability::AstCache,
) -> Vec<String> {
    let member_refs: Vec<&str> = members.iter().map(String::as_str).collect();
    let mut manifests = manifest_cache::ManifestCache::new();
    let entropy_debt = run_security_checks(&member_refs, auto_fix, cache, &mut manifests);

    println!("Running ADR and API drift checks...");
    if !records::verify_records(&[]) {
        std::process::exit(1);
    }
    if !api_drift::check_api_drift_with_cache(cache) {
        std::process::exit(1);
    }
    if !pyramid_cli::dispatch_pyramid_cmd_with_trust("verify-pyramid", update_trust) {
        std::process::exit(1);
    }
    entropy_debt
}

pub(crate) fn run_verify_suite_in_dir_with<S, C>(
    ws_root: &std::path::Path,
    opts: VerifySuiteOptions,
    members: &[String],
    cache: &mut oxidize_traceability::traceability::AstCache,
    run_static_gates: S,
    collect_cov: C,
) -> Result<bool, String>
where
    S: FnOnce(&[String], bool, &mut oxidize_traceability::traceability::AstCache) -> Vec<String>,
    C: FnOnce(report::ReportMode) -> Result<serde_json::Value, String>,
{
    let entropy_debt = if opts.coverage_only {
        Vec::new()
    } else {
        run_static_gates(members, opts.auto_fix, cache)
    };
    evaluate_coverage_and_report_in_dir_with(
        ws_root,
        members,
        &entropy_debt,
        &opts,
        cache,
        collect_cov,
    )
}

pub(crate) fn verify_suite_opt(args: &[String], no_ast_cache: bool) -> bool {
    if !cfg!(any(target_arch = "wasm32", feature = "scientific")) {
        eprintln!(
            "[!] {}",
            pyramid_cli::scientific_feature_required_msg("verify-suite")
        );
        return false;
    }
    let (flag_bypass, filtered) = crate::strip_no_ast_cache_flag(args);
    let opts = match parse_verify_suite_args(&filtered) {
        Ok(opts) => opts,
        Err(err) => {
            eprintln!("Error: {err}");
            std::process::exit(1);
        }
    };
    if !opts.coverage_only && !cfg!(any(target_arch = "wasm32", feature = "advisories")) {
        eprintln!(
            "[!] {}",
            vulnerabilities::advisories_feature_required_msg("verify-suite")
        );
        return false;
    }
    println!("=== High-Integrity Verified Suite ({:?}) ===", opts.mode);

    let (ws_root, members) = manifest_cache::discover_workspace();
    let mut cache = crate::workspace_ast_cache(no_ast_cache || flag_bypass);
    let update_trust = opts.update_trust;
    let passed = match run_verify_suite_in_dir_with(
        &ws_root,
        opts,
        &members,
        &mut cache,
        |m, auto_fix, ast_cache| {
            run_default_verify_suite_static_gates(m, auto_fix, update_trust, ast_cache)
        },
        report::collect_llvm_cov_json,
    ) {
        Ok(passed) => passed,
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(1);
        }
    };
    if !passed {
        std::process::exit(1);
    }
    println!(
        "\nAll integrity checks passed! ({} unique Rust files parsed)",
        cache.parse_calls()
    );
    true
}
