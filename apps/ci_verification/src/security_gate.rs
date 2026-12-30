mod ffi_boundary;
mod toolchain_eol;

use crate::config::{SecurityConfig, WHITELIST_FILE_NAME, load_ci_whitelist_strict};
use crate::vulnerabilities;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SecurityGateOptions {
    pub skip_network: bool,
    pub skip_tests: bool,
    pub whitelist_path: Option<PathBuf>,
}

pub(crate) fn parse_check_security_args(args: &[String]) -> Result<SecurityGateOptions, String> {
    let mut opts = SecurityGateOptions::default();
    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--skip-network" => opts.skip_network = true,
            "--skip-tests" => opts.skip_tests = true,
            "--whitelist" => {
                idx += 1;
                let Some(raw) = args.get(idx) else {
                    return Err("Missing value for --whitelist <path>".to_string());
                };
                if raw.trim().is_empty() {
                    return Err("--whitelist requires a non-empty path".to_string());
                }
                opts.whitelist_path = Some(PathBuf::from(raw.trim()));
            }
            other => {
                return Err(format!(
                    "Unknown check-security flag `{other}` (expected `--skip-network`, `--skip-tests`, or `--whitelist <path>`)"
                ));
            }
        }
        idx += 1;
    }
    Ok(opts)
}

fn validate_mandatory_security_packages(
    packages: &[workspace_manifest::WorkspacePackageMeta],
) -> Result<(), String> {
    let violations: Vec<String> = packages
        .iter()
        .filter(|pkg| pkg.is_security_mandatory() && !pkg.is_security_required())
        .map(|pkg| {
            let maturity = pkg.metadata.maturity.map_or("unknown", |m| m.as_str());
            format!(
                "[!] Crate `{}` ({}) is `{maturity}` in a mandatory tier/role and cannot set `security_required = false`",
                pkg.package_name, pkg.member_path
            )
        })
        .collect();
    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations.join("\n"))
    }
}

fn load_security_policy(
    ws_root: &Path,
    explicit_whitelist: Option<&Path>,
) -> Result<SecurityConfig, String> {
    let default_path = ws_root.join(WHITELIST_FILE_NAME);
    let target_path = explicit_whitelist.unwrap_or(&default_path);
    if !target_path.is_file() {
        return Err(format!(
            "[!] Missing required security policy file: {}",
            target_path.display()
        ));
    }
    let parsed = load_ci_whitelist_strict(Some(target_path), &[] as &[&Path])?;
    let Some(mut cfg) = parsed.security else {
        return Err(format!(
            "[!] {} is missing required `[security]` table",
            target_path.display()
        ));
    };
    if let Ok(packages) = workspace_manifest::discover_workspace_packages_std(ws_root) {
        validate_mandatory_security_packages(&packages)?;
        if cfg.required_security_crates.is_empty() {
            let mut derived: Vec<String> = packages
                .into_iter()
                .filter(workspace_manifest::WorkspacePackageMeta::is_security_required)
                .map(|p| p.package_name)
                .collect();
            derived.sort();
            cfg.required_security_crates = derived;
        }
    }
    if cfg.allowed_sources.is_empty()
        || cfg.allowed_licenses.is_empty()
        || cfg.required_security_crates.is_empty()
        || cfg.max_duplicate_crate_families.is_none()
    {
        return Err(format!(
            "[!] `[security]` in {} must specify allowed_sources, allowed_licenses, max_duplicate_crate_families, and at least one security_required crate",
            target_path.display()
        ));
    }
    Ok(cfg)
}

fn collect_security_test_stems(tests_dir: &Path) -> Vec<String> {
    let Ok(entries) = fs::read_dir(tests_dir) else {
        return Vec::new();
    };
    let mut stems = Vec::new();
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if !path.is_file() || path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str())
            && stem.starts_with("security_")
        {
            stems.push(stem.to_string());
        }
    }
    stems.sort();
    stems
}

pub(crate) fn discover_crate_security_suites(
    ws_root: &Path,
    required_crates: &[String],
) -> Result<Vec<(String, Vec<String>)>, Vec<String>> {
    let mut suites = Vec::with_capacity(required_crates.len());
    let mut violations = Vec::new();

    for krate in required_crates {
        let Some(member_rel) = workspace_manifest::find_package_member_path_std(ws_root, krate)
        else {
            violations.push(format!(
                "[!] Required security crate `{krate}` was not found in workspace"
            ));
            continue;
        };
        let tests_dir = ws_root.join(&member_rel).join("tests");
        let stems = collect_security_test_stems(&tests_dir);
        if stems.is_empty() {
            violations.push(format!(
                "[!] Crate `{krate}` ({member_rel}) is missing `tests/security_*.rs` boundary suites"
            ));
        } else {
            suites.push((krate.clone(), stems));
        }
    }

    if violations.is_empty() {
        Ok(suites)
    } else {
        Err(violations)
    }
}

pub(crate) fn detect_orphaned_security_suites(
    ws_root: &Path,
    required_crates: &[String],
) -> Result<(), Vec<String>> {
    let packages = workspace_manifest::discover_workspace_packages_std(ws_root).map_err(|err| {
        vec![format!(
            "[!] Failed to discover workspace packages while checking orphaned security suites: {err}"
        )]
    })?;
    let mut violations = Vec::new();
    for pkg in packages {
        if required_crates.iter().any(|k| k == &pkg.package_name) {
            continue;
        }
        let tests_dir = ws_root.join(&pkg.member_path).join("tests");
        let stems = collect_security_test_stems(&tests_dir);
        if !stems.is_empty() {
            violations.push(format!(
                "[!] Crate `{}` ({}) is not `security_required = true` but contains orphaned `tests/security_*.rs` suites: {}",
                pkg.package_name,
                pkg.member_path,
                stems.join(", ")
            ));
        }
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}

pub(crate) fn build_batched_security_test_args(suites: &[(String, Vec<String>)]) -> Vec<String> {
    let mut args = vec!["test".to_string(), "--all-features".to_string()];
    for (krate, _) in suites {
        args.push("-p".to_string());
        args.push(krate.clone());
    }
    args.push("--test".to_string());
    args.push("security_*".to_string());
    args
}

fn run_security_test_suites(ws_root: &Path, suites: &[(String, Vec<String>)]) -> bool {
    if suites.is_empty() {
        return true;
    }
    let args = build_batched_security_test_args(suites);
    let crate_names: Vec<&str> = suites.iter().map(|(k, _)| k.as_str()).collect();
    println!(
        "Running batched Tier 5 security suites across {} crates: {}",
        suites.len(),
        crate_names.join(", ")
    );
    let status = Command::new("cargo")
        .current_dir(ws_root)
        .args(&args)
        .status();
    if !status.is_ok_and(|s| s.success()) {
        eprintln!("[!] Batched security test suite execution failed");
        return false;
    }
    true
}

fn check_lockfile_and_licenses(ws_root: &Path, lock_path: &Path, cfg: &SecurityConfig) -> bool {
    let mut ok = true;
    match vulnerabilities::lockfile::check_lockfile_sources_and_duplicates(lock_path, cfg) {
        Ok(dups) => println!(
            "[OK] Cargo.lock sources & SHA-256 checksums verified ({dups}/{} duplicate crate families).",
            cfg.max_duplicate_crate_families.unwrap_or(0)
        ),
        Err(errs) => {
            for err in errs {
                eprintln!("{err}");
            }
            ok = false;
        }
    }
    if let Some(max_host_dups) = cfg.max_host_duplicate_crate_families {
        match vulnerabilities::lockfile::check_host_duplicate_crate_families(ws_root, max_host_dups)
        {
            Ok(dups) => println!(
                "[OK] Compiled host dependency graph verified ({dups}/{max_host_dups} duplicate crate families)."
            ),
            Err(errs) => {
                for err in errs {
                    eprintln!("{err}");
                }
                ok = false;
            }
        }
    }
    match vulnerabilities::lockfile::check_metadata_licenses(ws_root, &cfg.allowed_licenses) {
        Ok(count) => {
            println!("[OK] Verified SPDX licenses across {count} workspace and external crates.")
        }
        Err(errs) => {
            for err in errs {
                eprintln!("{err}");
            }
            ok = false;
        }
    }
    ok
}

fn check_toolchain_eol_gate(ws_root: &Path, cfg: &SecurityConfig) -> bool {
    let Some(ref eol_policy) = cfg.toolchain_eol else {
        return true;
    };
    match toolchain_eol::check_toolchain_eol(ws_root, eol_policy) {
        Ok(count) => {
            println!(
                "[OK] Verified {count} toolchain, binding manifest, and workflow runtime pins against [security.toolchain_eol]."
            );
            true
        }
        Err(errs) => {
            for err in errs {
                eprintln!("{err}");
            }
            false
        }
    }
}

fn check_ffi_boundary_gate(ws_root: &Path) -> bool {
    match ffi_boundary::check_ffi_boundary_invariants(ws_root) {
        Ok(count) => {
            if count > 0 {
                println!(
                    "[OK] Verified FFI unwind & span-disjointness invariants across {count} `oxidize_ffi` C ABI entrypoints."
                );
            }
            true
        }
        Err(errs) => {
            for err in errs {
                eprintln!("{err}");
            }
            false
        }
    }
}

pub(crate) fn run_check_security_in_workspace(ws_root: &Path, opts: &SecurityGateOptions) -> bool {
    if !opts.skip_network && !cfg!(any(target_arch = "wasm32", feature = "advisories")) {
        eprintln!(
            "[!] {}",
            vulnerabilities::advisories_feature_required_msg("check-security")
        );
        return false;
    }

    let cfg = match load_security_policy(ws_root, opts.whitelist_path.as_deref()) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("{err}");
            return false;
        }
    };

    let lock_path = ws_root.join("Cargo.lock");
    let mut all_passed = check_lockfile_and_licenses(ws_root, &lock_path, &cfg);
    all_passed &= check_toolchain_eol_gate(ws_root, &cfg);
    all_passed &= check_ffi_boundary_gate(ws_root);

    let suites = match discover_crate_security_suites(ws_root, &cfg.required_security_crates) {
        Ok(suites) => {
            let total_files: usize = suites.iter().map(|(_, s)| s.len()).sum();
            println!(
                "[OK] Discovered {total_files} `tests/security_*.rs` targets across {} math crates.",
                suites.len()
            );
            Some(suites)
        }
        Err(errs) => {
            for err in errs {
                eprintln!("{err}");
            }
            all_passed = false;
            None
        }
    };

    if let Err(errs) = detect_orphaned_security_suites(ws_root, &cfg.required_security_crates) {
        for err in errs {
            eprintln!("{err}");
        }
        all_passed = false;
    }

    if !opts.skip_network
        && !vulnerabilities::check_osv_vulnerabilities_in_workspace(
            ws_root,
            "https://api.osv.dev/v1/querybatch",
        )
    {
        all_passed = false;
    }

    if !opts.skip_tests
        && let Some(ref discovered) = suites
        && !run_security_test_suites(ws_root, discovered)
    {
        all_passed = false;
    }

    all_passed
}

/// CLI entrypoint for `unified_verification check-security`.
pub fn run_check_security_cli(args: &[String]) -> bool {
    let opts = match parse_check_security_args(args) {
        Ok(opts) => opts,
        Err(err) => {
            eprintln!("Error: {err}");
            return false;
        }
    };
    let ws_root = crate::workspace_root_dir();
    run_check_security_in_workspace(&ws_root, &opts)
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod toolchain_eol_tests;
