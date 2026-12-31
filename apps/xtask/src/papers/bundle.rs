use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, exit};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct CompilePapersOptions {
    pub cert_path: Option<PathBuf>,
    pub html_only: bool,
    pub no_cert: bool,
}

pub(super) fn parse_compile_papers_args(args: &[String]) -> Result<CompilePapersOptions, String> {
    let mut opts = CompilePapersOptions::default();
    let mut idx = 0;
    while idx < args.len() {
        let arg = args[idx].as_str();
        if arg == "--cert-path" {
            let Some(val) = args.get(idx + 1) else {
                return Err("`--cert-path` requires a file path argument".to_string());
            };
            opts.cert_path = Some(PathBuf::from(val));
            idx += 2;
        } else if let Some(val) = arg.strip_prefix("--cert-path=") {
            if val.is_empty() {
                return Err("`--cert-path=` requires a non-empty file path".to_string());
            }
            opts.cert_path = Some(PathBuf::from(val));
            idx += 1;
        } else if arg == "--html-only" {
            opts.html_only = true;
            idx += 1;
        } else if arg == "--no-cert" {
            opts.no_cert = true;
            idx += 1;
        } else {
            return Err(format!(
                "Unknown compile-papers argument: `{arg}` (expected `--cert-path <path>`, `--no-cert`, or `--html-only`)"
            ));
        }
    }
    if opts.no_cert && opts.cert_path.is_some() {
        return Err("Cannot combine `--no-cert` with `--cert-path`".to_string());
    }
    Ok(opts)
}

pub(super) fn is_safe_bundle_filename(name: &str) -> bool {
    !name.starts_with('-')
        && (name.ends_with(".pdf")
            || name == "Verification_Certificate.json"
            || name == "index.html")
        && name != "SHA256SUMS"
}

fn is_safe_html_bundle_filename(name: &str) -> bool {
    !name.starts_with('-')
        && !name.contains('/')
        && !name.contains('\\')
        && (name.ends_with(".html") || name == "paper-embed.js")
}

pub(super) fn collect_bundle_artifacts(output_dir: &Path) -> Vec<String> {
    let entries = fs::read_dir(output_dir).unwrap();
    let mut artifacts = Vec::new();
    for entry in entries.filter_map(|e| e.ok()) {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('-') {
            eprintln!("Warning: ignoring filename with leading dash: {}", name);
            continue;
        }
        if is_safe_bundle_filename(&name) {
            artifacts.push(name);
        }
    }
    let html_dir = output_dir.join("html");
    if html_dir.is_dir()
        && super::reject_if_symlink(&html_dir).is_ok()
        && let Ok(html_entries) = fs::read_dir(&html_dir)
    {
        for entry in html_entries.filter_map(|e| e.ok()) {
            let name = entry.file_name().to_string_lossy().to_string();
            if is_safe_html_bundle_filename(&name) {
                artifacts.push(format!("html/{name}"));
            }
        }
    }
    artifacts.sort();
    artifacts.dedup();
    artifacts
}

pub(super) fn build_tar_args(files_to_pack: &[String]) -> Vec<&str> {
    let mut tar_args = vec!["-czf", "papers-bundle.tar.gz", "--"];
    let file_refs: Vec<&str> = files_to_pack.iter().map(String::as_str).collect();
    tar_args.extend(file_refs);
    tar_args
}

pub(super) fn build_checksum_args<'a>(cmd: &str, checksum_targets: &'a [String]) -> Vec<&'a str> {
    let mut cmd_args: Vec<&'a str> = Vec::new();
    if cmd == "shasum" {
        cmd_args.push("-a");
        cmd_args.push("256");
    }
    cmd_args.push("--");
    let target_refs: Vec<&'a str> = checksum_targets.iter().map(String::as_str).collect();
    cmd_args.extend(target_refs);
    cmd_args
}

fn resolve_unified_verification_bin() -> PathBuf {
    if let Ok(bin) = std::env::var("UNIFIED_VERIFICATION_BIN") {
        let trimmed = bin.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    let ws_root = crate::gates::workspace_root();
    let target_dir = crate::gates::resolve_target_dir(&ws_root);
    crate::gates::ensure_verification_built_in(&ws_root, &target_dir)
}

fn verify_bundle_certificate(cert_path: &Path) -> Result<(), String> {
    let bin = resolve_unified_verification_bin();
    let output = Command::new(&bin)
        .arg("verify-certificate")
        .arg("--cert")
        .arg(cert_path)
        .arg("--allow-local-dev")
        .output()
        .map_err(|err| {
            format!(
                "Failed to execute {} verify-certificate for {}: {err}",
                bin.display(),
                cert_path.display()
            )
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let detail = if !stderr.trim().is_empty() {
            stderr.trim()
        } else {
            stdout.trim()
        };
        return Err(format!(
            "Certificate verification failed for {}: {detail}",
            cert_path.display()
        ));
    }
    Ok(())
}

/// Stages an optional `Verification_Certificate.json` into `output_dir` from an explicit
/// `--cert-path` or `<target_dir>/verification/Verification_Certificate.json` without reading
/// any tracked workspace-root certificate file.
pub(super) fn stage_bundle_certificate(
    output_dir: &Path,
    explicit_cert_path: Option<&Path>,
) -> Result<(), String> {
    let dst = output_dir.join("Verification_Certificate.json");
    if let Some(cert_path) = explicit_cert_path {
        if cert_path.as_os_str().is_empty() {
            return Err("Certificate path must not be empty".to_string());
        }
        if cert_path.as_os_str().to_string_lossy().starts_with('-') {
            return Err(format!(
                "Refusing certificate path with leading dash: {}",
                cert_path.display()
            ));
        }
        super::reject_if_symlink(cert_path)?;
        let meta = fs::metadata(cert_path).map_err(|err| {
            format!(
                "Explicit certificate path {} is unreadable: {err}",
                cert_path.display()
            )
        })?;
        if !meta.is_file() {
            return Err(format!(
                "Explicit certificate path {} is not a regular file",
                cert_path.display()
            ));
        }
        verify_bundle_certificate(cert_path)?;
        if cert_path != dst {
            fs::copy(cert_path, &dst).map_err(|err| {
                format!(
                    "Failed to copy certificate from {} to {}: {err}",
                    cert_path.display(),
                    dst.display()
                )
            })?;
        }
        return Ok(());
    }

    Ok(())
}

/// Resolves an explicit or pre-existing `verify-suite` workspace certificate without ever invoking
/// `check-certificate --output-cert`. Returns `Ok(None)` when `--no-cert` is requested.
pub(super) fn resolve_or_generate_workspace_certificate(
    explicit_cert_path: Option<&Path>,
    no_cert: bool,
) -> Result<Option<PathBuf>, String> {
    if no_cert {
        return Ok(None);
    }
    if let Some(explicit) = explicit_cert_path {
        return Ok(Some(explicit.to_path_buf()));
    }
    let ws_root = crate::gates::workspace_root();
    let default_cert = crate::gates::resolve_target_dir(&ws_root)
        .join("verification")
        .join("Verification_Certificate.json");
    if default_cert.is_file() && super::reject_if_symlink(&default_cert).is_ok() {
        return Ok(Some(default_cert));
    }
    Err(format!(
        "Missing verification certificate at {}. Generate one with `cargo run -p xtask -- verify-suite --check --output-cert {}`, pass `--cert-path <path>`, or pass `--no-cert` for draft compilation.",
        default_cert.display(),
        default_cert.display()
    ))
}

/// Package compiled PDFs, index HTML, and optional verification certificate into a release tarball with SHA-256 checksums.
#[cfg(all(test, unix))]
pub fn package_release_bundle(output_dir: &Path) {
    package_release_bundle_with_cert(output_dir, None);
}

/// Package compiled PDFs, index HTML, and an optional explicit verification certificate into a release tarball with SHA-256 checksums.
pub fn package_release_bundle_with_cert(output_dir: &Path, explicit_cert_path: Option<&Path>) {
    if let Err(err) = stage_bundle_certificate(output_dir, explicit_cert_path) {
        eprintln!("Error: {err}");
        exit(1);
    }

    let bundle_file = output_dir.join("papers-bundle.tar.gz");
    let files_to_pack = collect_bundle_artifacts(output_dir);
    let tar_args = build_tar_args(&files_to_pack);

    let tar_status = Command::new("tar")
        .current_dir(output_dir)
        .args(&tar_args)
        .status();

    if !tar_status.map(|s| s.success()).unwrap_or(false) {
        eprintln!("Error creating papers bundle archive.");
        exit(1);
    }
    println!("Created release bundle at {:?}", bundle_file);

    // Generate SHA256 checksums
    generate_sha256sums(output_dir);
}

fn generate_sha256sums(output_dir: &Path) {
    let (cmd, flag) = if Command::new("sha256sum").arg("--version").output().is_ok() {
        ("sha256sum", "-c")
    } else {
        ("shasum", "-c")
    };

    let mut checksum_targets = vec!["papers-bundle.tar.gz".to_string()];
    checksum_targets.extend(collect_bundle_artifacts(output_dir));
    checksum_targets.sort();
    checksum_targets.dedup();

    let cmd_args = build_checksum_args(cmd, &checksum_targets);

    let output = Command::new(cmd)
        .current_dir(output_dir)
        .args(&cmd_args)
        .output();

    match output {
        Ok(out) if out.status.success() => {
            let sums_path = output_dir.join("SHA256SUMS");
            fs::write(&sums_path, &out.stdout).unwrap();
            println!("Generated SHA256SUMS at {:?}", sums_path);

            let check_status = Command::new(cmd)
                .current_dir(output_dir)
                .arg(flag)
                .arg("--")
                .arg("SHA256SUMS")
                .status();
            if !check_status.map(|s| s.success()).unwrap_or(false) {
                eprintln!("Checksum verification failed!");
                exit(1);
            }
            println!("SHA256 checksums successfully verified.");
        }
        _ => {
            eprintln!("Error generating SHA-256 sums.");
            exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_compile_papers_args_and_resolution() {
        assert_eq!(
            parse_compile_papers_args(&[]).unwrap(),
            CompilePapersOptions::default()
        );
        assert_eq!(
            parse_compile_papers_args(&[
                "--cert-path".to_string(),
                "target/verification/Verification_Certificate.json".to_string()
            ])
            .unwrap(),
            CompilePapersOptions {
                cert_path: Some(std::path::PathBuf::from(
                    "target/verification/Verification_Certificate.json"
                )),
                html_only: false,
                no_cert: false,
            }
        );
        assert_eq!(
            parse_compile_papers_args(&[
                "--cert-path=custom/cert.json".to_string(),
                "--html-only".to_string(),
            ])
            .unwrap(),
            CompilePapersOptions {
                cert_path: Some(std::path::PathBuf::from("custom/cert.json")),
                html_only: true,
                no_cert: false,
            }
        );
        assert_eq!(
            parse_compile_papers_args(&["--no-cert".to_string()]).unwrap(),
            CompilePapersOptions {
                cert_path: None,
                html_only: false,
                no_cert: true,
            }
        );
        assert!(
            parse_compile_papers_args(&[
                "--no-cert".to_string(),
                "--cert-path=custom/cert.json".to_string()
            ])
            .is_err()
        );
        assert!(parse_compile_papers_args(&["--cert-path".to_string()]).is_err());
        assert!(parse_compile_papers_args(&["--cert-path=".to_string()]).is_err());
        assert!(parse_compile_papers_args(&["--unknown".to_string()]).is_err());
        assert_eq!(
            resolve_or_generate_workspace_certificate(None, true),
            Ok(None)
        );
        assert_eq!(
            resolve_or_generate_workspace_certificate(Some(Path::new("custom/cert.json")), false),
            Ok(Some(PathBuf::from("custom/cert.json")))
        );
    }

    const UNSIGNED_TEST_CERT_JSON: &str = r#"{
  "native_execution_coverage_pct": 85.0,
  "wasm_path_coverage_pct": 80.0,
  "total_assertion_density": 3.5,
  "verified_modules_density": 3.5,
  "unverified_modules_density": 0.0,
  "total_production_assertion_density": 3.0,
  "verified_production_assertion_density": 3.0,
  "test_assertion_density": 4.0,
  "passed": true,
  "certified_solvers": 100,
  "max_interval_width": 1e-12,
  "tier_counts": {
    "tier_1_static_contracts": 1,
    "tier_2_property_tests": 1,
    "tier_3_convergence_and_invariants": 1,
    "tier_4_reference_oracles": 1,
    "tier_5_interval_enclosures": 1,
    "tier_6_formal_proofs": 1
  },
  "interval_bounds": { "pi": [3.141592653589793, 3.141592653589794] },
  "lean4_proof_digests": {
    "p1.lean": "0000000000000000000000000000000000000000000000000000000000000001",
    "p2.lean": "0000000000000000000000000000000000000000000000000000000000000002",
    "p3.lean": "0000000000000000000000000000000000000000000000000000000000000003",
    "p4.lean": "0000000000000000000000000000000000000000000000000000000000000004",
    "p5.lean": "0000000000000000000000000000000000000000000000000000000000000005",
    "p6.lean": "0000000000000000000000000000000000000000000000000000000000000006"
  },
  "lean4_proof_bindings": {
    "p1.lean": { "kernel_verified": true, "rust_modules": ["m1"], "theorems": ["t1"] },
    "p2.lean": { "kernel_verified": true, "rust_modules": ["m2"], "theorems": ["t2"] },
    "p3.lean": { "kernel_verified": true, "rust_modules": ["m3"], "theorems": ["t3"] },
    "p4.lean": { "kernel_verified": true, "rust_modules": ["m4"], "theorems": ["t4"] },
    "p5.lean": { "kernel_verified": true, "rust_modules": ["m5"], "theorems": ["t5"] },
    "p6.lean": { "kernel_verified": true, "rust_modules": ["m6"], "theorems": ["t6"] }
  },
  "schema_version": 2,
  "git_commit_sha": "0000000000000000000000000000000000000000",
  "commit_timestamp": "1970-01-01T00:00:00Z",
  "artifact_digests": {},
  "public_key": "",
  "signature": ""
}"#;

    fn write_signed_test_certificate(cert_path: &Path) {
        fs::write(cert_path, UNSIGNED_TEST_CERT_JSON).unwrap();
        let bin = resolve_unified_verification_bin();
        let out = Command::new(&bin)
            .env_remove("OXIDIZE_SIGNING_KEY_HEX")
            .args(["sign-certificate", "--cert"])
            .arg(cert_path)
            .arg("--out")
            .arg(cert_path)
            .arg("--allow-local-dev")
            .output()
            .expect("sign-certificate should execute");
        assert!(
            out.status.success(),
            "sign-certificate failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn test_explicit_cert_staging_and_bundle_packaging() {
        let tmp =
            std::env::temp_dir().join(format!("oxidize_bundle_cert_stage_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let out_dir = tmp.join("output");
        fs::create_dir_all(out_dir.join("html")).unwrap();
        fs::create_dir_all(out_dir.join("pages-html")).unwrap();
        fs::write(out_dir.join("sample.pdf"), b"%PDF-1.4\n").unwrap();
        fs::write(out_dir.join("index.html"), b"<html></html>").unwrap();
        fs::write(out_dir.join("html/sample.html"), b"<html>archive</html>").unwrap();
        fs::write(
            out_dir.join("pages-html/sample.html"),
            b"<html>pages</html>",
        )
        .unwrap();

        let invalid_cert = tmp.join("invalid_cert.json");
        fs::write(&invalid_cert, br#"{"passed":true}"#).unwrap();

        assert!(stage_bundle_certificate(&out_dir, Some(&tmp.join("missing.json"))).is_err());
        assert!(stage_bundle_certificate(&out_dir, Some(Path::new("-bad.json"))).is_err());
        let invalid_err = stage_bundle_certificate(&out_dir, Some(&invalid_cert)).unwrap_err();
        assert!(
            invalid_err.contains("Certificate verification failed"),
            "malformed cert must fail verification, got: {invalid_err}"
        );
        assert!(!out_dir.join("Verification_Certificate.json").exists());

        let signed_cert = tmp.join("signed_cert.json");
        write_signed_test_certificate(&signed_cert);
        let signed_raw = fs::read_to_string(&signed_cert).unwrap();

        let tampered_cert = tmp.join("tampered_cert.json");
        fs::write(
            &tampered_cert,
            signed_raw.replacen(
                "\"certified_solvers\": 100",
                "\"certified_solvers\": 101",
                1,
            ),
        )
        .unwrap();
        let tampered_err = stage_bundle_certificate(&out_dir, Some(&tampered_cert)).unwrap_err();
        assert!(
            tampered_err.contains("Certificate verification failed"),
            "tampered cert must fail verification, got: {tampered_err}"
        );
        assert!(!out_dir.join("Verification_Certificate.json").exists());

        package_release_bundle_with_cert(&out_dir, Some(&signed_cert));
        assert_eq!(
            fs::read_to_string(out_dir.join("Verification_Certificate.json")).unwrap(),
            signed_raw
        );
        let sums = fs::read_to_string(out_dir.join("SHA256SUMS")).unwrap();
        assert!(sums.contains("Verification_Certificate.json"));
        assert!(sums.contains("html/sample.html"));
        assert!(!sums.contains("pages-html/"));
        let _ = fs::remove_dir_all(&tmp);
    }
}
