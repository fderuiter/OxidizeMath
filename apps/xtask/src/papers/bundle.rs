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

    #[test]
    fn test_explicit_cert_staging_and_bundle_packaging() {
        let tmp =
            std::env::temp_dir().join(format!("oxidize_bundle_cert_stage_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let out_dir = tmp.join("output");
        fs::create_dir_all(&out_dir).unwrap();
        fs::write(out_dir.join("sample.pdf"), b"%PDF-1.4\n").unwrap();
        fs::write(out_dir.join("index.html"), b"<html></html>").unwrap();

        let generated_cert = tmp.join("generated_cert.json");
        fs::write(&generated_cert, br#"{"passed":true}"#).unwrap();

        assert!(stage_bundle_certificate(&out_dir, Some(&tmp.join("missing.json"))).is_err());
        assert!(stage_bundle_certificate(&out_dir, Some(Path::new("-bad.json"))).is_err());

        package_release_bundle_with_cert(&out_dir, Some(&generated_cert));
        assert_eq!(
            fs::read_to_string(out_dir.join("Verification_Certificate.json")).unwrap(),
            r#"{"passed":true}"#
        );
        let sums = fs::read_to_string(out_dir.join("SHA256SUMS")).unwrap();
        assert!(sums.contains("Verification_Certificate.json"));
        let _ = fs::remove_dir_all(&tmp);
    }
}
