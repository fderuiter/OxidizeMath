use super::IntegrityReport;
use super::certificate::{
    parse_certificate_strict_keys, validate_certificate_bounds, write_certificate_only_with_mode,
};
#[cfg(not(target_arch = "wasm32"))]
use oxidize_traceability::traceability::verify_certificate_artifact_digests;
use oxidize_traceability::traceability::{
    CERTIFICATE_SCHEMA_VERSION, PINNED_RELEASE_PUBLIC_KEY_HEX, VerificationCertificate,
    decode_hex_fixed, derive_deterministic_signing_seed, sha256_hex, sign_certificate_with_seed,
    verify_certificate_signature,
};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const FALLBACK_COMMIT_SHA: &str = "0000000000000000000000000000000000000000";
const FALLBACK_COMMIT_TIMESTAMP: &str = "1970-01-01T00:00:00Z";

pub fn resolve_git_commit_provenance(repo_root: &Path) -> (String, String) {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["show", "-s", "--format=%H%n%cI", "HEAD"])
        .output();
    if let Ok(out) = output
        && out.status.success()
    {
        let stdout = String::from_utf8_lossy(&out.stdout);
        let mut lines = stdout.lines().map(str::trim).filter(|l| !l.is_empty());
        if let (Some(sha), Some(ts)) = (lines.next(), lines.next())
            && sha.len() == 40
            && sha.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return (sha.to_ascii_lowercase(), ts.to_string());
        }
    }
    (
        FALLBACK_COMMIT_SHA.to_string(),
        FALLBACK_COMMIT_TIMESTAMP.to_string(),
    )
}

fn is_tracked_artifact_ext(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some(
            "pdf"
                | "html"
                | "js"
                | "wasm"
                | "gz"
                | "zip"
                | "deb"
                | "dmg"
                | "msi"
                | "exe"
                | "wix"
                | "whl"
                | "json"
        )
    )
}

fn is_self_referential_manifest(path: &Path) -> bool {
    matches!(
        path.file_name().and_then(|n| n.to_str()),
        Some("Verification_Certificate.json" | "traceability_manifest.json")
    )
}

fn collect_dir_digests(base_dir: &Path, cur_dir: &Path, digests: &mut BTreeMap<String, String>) {
    let Ok(entries) = fs::read_dir(cur_dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_dir_digests(base_dir, &path, digests);
        } else if meta.is_file() && is_tracked_artifact_ext(&path) {
            if is_self_referential_manifest(&path) {
                continue;
            }
            if let Ok(rel) = path.strip_prefix(base_dir)
                && let Ok(bytes) = fs::read(&path)
            {
                let key = rel.to_string_lossy().replace('\\', "/");
                digests.insert(key, sha256_hex(&bytes));
            }
        }
    }
}

pub fn collect_artifact_digests(
    workspace_root: &Path,
    artifacts_dir: Option<&Path>,
) -> BTreeMap<String, String> {
    let mut digests = BTreeMap::new();
    if let Some(dir) = artifacts_dir {
        collect_dir_digests(dir, dir, &mut digests);
        return digests;
    }
    for rel in ["verification_trust.json", "traceability.toml"] {
        let path = workspace_root.join(rel);
        if let Ok(bytes) = fs::read(&path) {
            digests.insert(rel.to_string(), sha256_hex(&bytes));
        }
    }
    digests
}

pub fn resolve_signing_seed(
    git_commit_sha: &str,
    allow_local_dev: bool,
) -> Result<([u8; 32], bool), String> {
    if let Ok(raw_hex) = env::var("OXIDIZE_SIGNING_KEY_HEX") {
        let mut raw_bytes = raw_hex.into_bytes();
        let decoded = std::str::from_utf8(&raw_bytes).ok().and_then(|s| {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(decode_hex_fixed::<32>(trimmed))
            }
        });
        oxidize_traceability::traceability::ed25519::zeroize_bytes(&mut raw_bytes);
        if let Some(opt_seed) = decoded {
            let seed = opt_seed.ok_or_else(|| {
                "OXIDIZE_SIGNING_KEY_HEX must be a 64-character hexadecimal 32-byte Ed25519 seed"
                    .to_string()
            })?;
            return Ok((seed, false));
        }
    }
    if allow_local_dev {
        return Ok((derive_deterministic_signing_seed(git_commit_sha), true));
    }
    Err(
        "OXIDIZE_SIGNING_KEY_HEX is unset; refusing to derive a commit-based signing key without explicit `--allow-local-dev`"
            .to_string(),
    )
}

pub fn report_to_certificate(report: &IntegrityReport) -> VerificationCertificate {
    VerificationCertificate {
        native_execution_coverage_pct: report.native_execution_coverage_pct,
        wasm_path_coverage_pct: report.wasm_path_coverage_pct,
        total_assertion_density: report.total_assertion_density,
        verified_modules_density: report.verified_modules_density,
        unverified_modules_density: report.unverified_modules_density,
        total_production_assertion_density: report.total_production_assertion_density,
        verified_production_assertion_density: report.verified_production_assertion_density,
        test_assertion_density: report.test_assertion_density,
        passed: report.passed,
        certified_solvers: report.verified_solver_count,
        max_interval_width: report.max_interval_width,
        tier_counts: report.tier_counts.clone(),
        interval_bounds: report.interval_bounds.clone(),
        lean4_proof_digests: report.lean4_proof_digests.clone(),
        lean4_proof_bindings: report.lean4_proof_bindings.clone(),
        schema_version: report.schema_version,
        git_commit_sha: report.git_commit_sha.clone(),
        commit_timestamp: report.commit_timestamp.clone(),
        artifact_digests: report.artifact_digests.clone(),
        public_key: report.public_key.clone(),
        signature: report.signature.clone(),
    }
}

pub fn sign_integrity_report(
    report: &mut IntegrityReport,
    workspace_root: &Path,
    artifacts_dir: Option<&Path>,
    allow_local_dev: bool,
) -> Result<bool, String> {
    let (commit_sha, commit_ts) = resolve_git_commit_provenance(workspace_root);
    report.schema_version = CERTIFICATE_SCHEMA_VERSION;
    if report.git_commit_sha.is_empty() {
        report.git_commit_sha = commit_sha;
    }
    if report.commit_timestamp.is_empty() {
        report.commit_timestamp = commit_ts;
    }
    if artifacts_dir.is_some() || report.artifact_digests.is_empty() {
        report.artifact_digests = collect_artifact_digests(workspace_root, artifacts_dir);
    }
    let (mut seed, used_local_dev) = resolve_signing_seed(&report.git_commit_sha, allow_local_dev)?;
    let mut cert = report_to_certificate(report);
    sign_certificate_with_seed(&mut cert, &seed);
    oxidize_traceability::traceability::ed25519::zeroize_bytes(&mut seed);
    report.public_key = cert.public_key;
    report.signature = cert.signature;
    Ok(used_local_dev)
}

pub fn verify_integrity_report_signature(
    report: &IntegrityReport,
    expected_public_key: Option<&str>,
) -> Result<(), String> {
    let cert = report_to_certificate(report);
    verify_certificate_signature(&cert, expected_public_key).map_err(|err| err.to_string())
}

struct ReportCliArgs {
    manifest_path: PathBuf,
    output_path: Option<PathBuf>,
    artifacts_dir: Option<PathBuf>,
    expected_pk: Option<String>,
    allow_local_dev: bool,
}

fn parse_report_cli_args(args: &[String], cmd_name: &str) -> Result<ReportCliArgs, String> {
    let mut manifest_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut artifacts_dir: Option<PathBuf> = None;
    let mut expected_pk: Option<String> = None;
    let mut allow_local_dev = false;
    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--cert" => {
                idx += 1;
                manifest_path = Some(PathBuf::from(
                    args.get(idx).ok_or("Missing value for --cert")?,
                ));
            }
            "--out" | "--output" | "--output-cert" => {
                idx += 1;
                output_path = Some(PathBuf::from(
                    args.get(idx).ok_or("Missing value for --output")?,
                ));
            }
            "--artifacts-dir" => {
                idx += 1;
                artifacts_dir = Some(PathBuf::from(
                    args.get(idx).ok_or("Missing value for --artifacts-dir")?,
                ));
            }
            "--public-key" => {
                idx += 1;
                expected_pk = Some(
                    args.get(idx)
                        .ok_or("Missing value for --public-key")?
                        .trim()
                        .to_ascii_lowercase(),
                );
            }
            "--allow-local-dev" => {
                allow_local_dev = true;
            }
            other if !other.starts_with('-') && manifest_path.is_none() => {
                manifest_path = Some(PathBuf::from(other));
            }
            other => {
                return Err(format!("Unknown argument `{other}` for `{cmd_name}`"));
            }
        }
        idx += 1;
    }
    let manifest_path =
        manifest_path.unwrap_or_else(|| PathBuf::from(super::certificate::DEFAULT_CERT_PATH));
    Ok(ReportCliArgs {
        manifest_path,
        output_path,
        artifacts_dir,
        expected_pk,
        allow_local_dev,
    })
}

pub fn sign_certificate_cli(args: &[String]) -> bool {
    let parsed = match parse_report_cli_args(args, "sign-certificate") {
        Ok(p) => p,
        Err(err) => {
            eprintln!("Error: {err}");
            return false;
        }
    };
    let raw = match fs::read_to_string(&parsed.manifest_path) {
        Ok(r) => r,
        Err(err) => {
            eprintln!(
                "Error: Failed to read {}: {err}",
                parsed.manifest_path.display()
            );
            return false;
        }
    };
    let mut report: IntegrityReport = match serde_json::from_str(&raw) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("Error: Invalid certificate JSON: {err}");
            return false;
        }
    };
    let used_local_dev = match sign_integrity_report(
        &mut report,
        Path::new("."),
        parsed.artifacts_dir.as_deref(),
        parsed.allow_local_dev,
    ) {
        Ok(local) => local,
        Err(err) => {
            eprintln!("Error: {err}");
            return false;
        }
    };
    let out_path = parsed
        .output_path
        .as_deref()
        .unwrap_or(&parsed.manifest_path);
    if let Err(err) = write_certificate_only_with_mode(&report, out_path, parsed.allow_local_dev) {
        eprintln!("Error: {err}");
        return false;
    }
    let mode_label = if used_local_dev {
        "unpinned local-dev key (NOT release-verified)"
    } else {
        "release signing key"
    };
    let target_path = out_path.display();
    let signer_id_prefix = &report.public_key[..16];
    let commit_prefix = &report.git_commit_sha[..12];
    let digest_count = report.artifact_digests.len();
    println!(
        "Signed {target_path} with Ed25519 {mode_label} {signer_id_prefix} (commit {commit_prefix}, {digest_count} artifact digests)."
    );
    true
}

fn resolve_expected_verify_pk<'a>(
    parsed: &'a ReportCliArgs,
    env_pk: &'a Option<String>,
) -> Option<&'a str> {
    if let Some(pk) = parsed.expected_pk.as_deref() {
        return Some(pk);
    }
    if let Some(pk) = env_pk.as_deref() {
        return Some(pk);
    }
    if parsed.allow_local_dev {
        None
    } else {
        Some(PINNED_RELEASE_PUBLIC_KEY_HEX)
    }
}

fn load_integrity_report(path: &Path) -> Option<IntegrityReport> {
    let raw = match fs::read_to_string(path) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("Error: Failed to read {}: {err}", path.display());
            return None;
        }
    };
    match parse_certificate_strict_keys(&raw, path) {
        Ok(r) => Some(r),
        Err(errs) => {
            for e in errs {
                eprintln!("[!] {e}");
            }
            None
        }
    }
}

pub fn verify_certificate_cli(args: &[String]) -> bool {
    let parsed = match parse_report_cli_args(args, "verify-certificate") {
        Ok(p) => p,
        Err(err) => {
            eprintln!("Error: {err}");
            return false;
        }
    };
    let Some(report) = load_integrity_report(&parsed.manifest_path) else {
        return false;
    };
    let env_pk = env::var("OXIDIZE_VERIFY_PUBLIC_KEY_HEX")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let expected_pk = resolve_expected_verify_pk(&parsed, &env_pk);
    let mut diffs = Vec::new();
    validate_certificate_bounds(&report, &parsed.manifest_path, expected_pk, &mut diffs);
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(dir) = parsed.artifacts_dir.as_deref() {
        let cert = report_to_certificate(&report);
        if let Err(digest_errs) = verify_certificate_artifact_digests(&cert, dir) {
            diffs.extend(digest_errs);
        }
    }
    if !diffs.is_empty() {
        eprintln!("[!] Certificate verification FAILED:");
        for d in diffs {
            eprintln!("  - {d}");
        }
        return false;
    }
    let trust_label = if expected_pk.is_some() {
        "pinned Ed25519"
    } else {
        "unpinned local-dev Ed25519 (NOT release-verified)"
    };
    let manifest_path = parsed.manifest_path.display();
    let schema_version = report.schema_version;
    let commit_prefix = &report.git_commit_sha[..12];
    let signer_id_prefix = &report.public_key[..16];
    let digest_count = report.artifact_digests.len();
    println!(
        "Verified {trust_label} certificate {manifest_path} (schema v{schema_version}, commit {commit_prefix}, key {signer_id_prefix}…, {digest_count} digests)."
    );
    true
}
