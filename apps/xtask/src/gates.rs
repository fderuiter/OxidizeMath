use crate::markdown_links::check_markdown_links;
pub use crate::wasm::test_wasm;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, exit};
use std::sync::atomic::{AtomicBool, Ordering};

pub use workspace_manifest as workspace_wasm;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VerificationMode {
    Static,
    Scientific,
}

static STATIC_VERIFICATION_BUILT: AtomicBool = AtomicBool::new(false);
static SCIENTIFIC_VERIFICATION_BUILT: AtomicBool = AtomicBool::new(false);

pub(crate) fn resolve_workspace_root() -> PathBuf {
    std::env::current_dir()
        .ok()
        .and_then(|cwd| workspace_wasm::find_workspace_root(&cwd))
        .or_else(|| workspace_wasm::find_workspace_root(Path::new(env!("CARGO_MANIFEST_DIR"))))
        .unwrap_or_else(|| {
            eprintln!("Error: Unable to locate workspace root Cargo.toml");
            exit(1);
        })
}

pub const HOST_CLIPPY_ARGS: &[&str] = &[
    "clippy",
    "--workspace",
    "--all-targets",
    "--all-features",
    "--",
    "-D",
    "warnings",
];

pub const WASM_CLIPPY_ARGS: &[&str] = &[
    "clippy",
    "--workspace",
    "--lib",
    "--bins",
    "--tests",
    "--target",
    "wasm32-unknown-unknown",
    "--all-features",
    "--",
    "-D",
    "warnings",
];

pub fn run_cmd(cmd: &str, args: &[&str]) {
    run_cmd_with_env(cmd, args, &[]);
}

pub fn run_cmd_with_env(cmd: &str, args: &[&str], envs: &[(&str, &str)]) {
    println!("Running: {} {}", cmd, args.join(" "));
    let mut command = Command::new(cmd);
    command.args(args);
    for (k, v) in envs {
        command.env(k, v);
    }
    let status = command.status();
    match status {
        Ok(s) if s.success() => (),
        _ => {
            eprintln!("Command failed!");
            exit(1);
        }
    }
}

pub(crate) fn run_cmd_in_dir_with_env(cmd: &str, args: &[&str], dir: &Path, envs: &[(&str, &str)]) {
    println!("Running (in {}): {} {}", dir.display(), cmd, args.join(" "));
    let mut command = Command::new(cmd);
    command.current_dir(dir).args(args);
    for (k, v) in envs {
        command.env(k, v);
    }
    let status = command.status();
    match status {
        Ok(s) if s.success() => (),
        _ => {
            eprintln!("Command failed!");
            exit(1);
        }
    }
}

fn has_workspace_section(manifest_path: &Path) -> bool {
    fs::read_to_string(manifest_path)
        .map(|content| content.contains("[workspace]"))
        .unwrap_or(false)
}

pub(crate) fn workspace_root() -> PathBuf {
    if let Some(top) = git_trim_stdout_in_dir(
        Path::new("."),
        &["--no-optional-locks", "rev-parse", "--show-toplevel"],
    ) {
        let candidate = PathBuf::from(top);
        if has_workspace_section(&candidate.join("Cargo.toml")) {
            return candidate;
        }
    }
    resolve_workspace_root()
}

pub(crate) fn resolve_target_dir(root: &Path) -> PathBuf {
    match std::env::var_os("CARGO_TARGET_DIR") {
        Some(raw) => {
            let path = PathBuf::from(raw);
            if path.is_absolute() {
                path
            } else {
                root.join(path)
            }
        }
        None => root.join("target"),
    }
}

pub(crate) fn unified_verification_bin_for_mode(
    target_dir: &Path,
    mode: VerificationMode,
) -> PathBuf {
    let bin_name = match mode {
        VerificationMode::Static => "unified_verification",
        VerificationMode::Scientific => "unified_verification_scientific",
    };
    let mut bin = target_dir.join("debug").join(bin_name);
    if !std::env::consts::EXE_EXTENSION.is_empty() {
        bin.set_extension(std::env::consts::EXE_EXTENSION);
    }
    bin
}

#[cfg(test)]
pub(crate) fn unified_verification_bin() -> PathBuf {
    let root = workspace_root();
    unified_verification_bin_for_mode(&resolve_target_dir(&root), VerificationMode::Static)
}

pub(crate) fn verification_build_args(mode: VerificationMode) -> &'static [&'static str] {
    match mode {
        VerificationMode::Static => &[
            "build",
            "-p",
            "unified_verification",
            "--bin",
            "unified_verification",
            "-q",
        ],
        VerificationMode::Scientific => &[
            "build",
            "-p",
            "unified_verification",
            "--features",
            "scientific",
            "--bin",
            "unified_verification_scientific",
            "-q",
        ],
    }
}

pub(crate) fn ensure_verification_built_in_mode(
    build_dir: &Path,
    target_dir: &Path,
    mode: VerificationMode,
) -> PathBuf {
    let built_flag = match mode {
        VerificationMode::Static => &STATIC_VERIFICATION_BUILT,
        VerificationMode::Scientific => &SCIENTIFIC_VERIFICATION_BUILT,
    };
    if !built_flag.swap(true, Ordering::SeqCst) {
        let target_str = target_dir.to_string_lossy();
        run_cmd_in_dir_with_env(
            "cargo",
            verification_build_args(mode),
            build_dir,
            &[("CARGO_TARGET_DIR", target_str.as_ref())],
        );
    }
    unified_verification_bin_for_mode(target_dir, mode)
}

pub(crate) fn ensure_verification_built_in(build_dir: &Path, target_dir: &Path) -> PathBuf {
    ensure_verification_built_in_mode(build_dir, target_dir, VerificationMode::Static)
}

pub(crate) fn run_verification_in_dir_with_env(
    subcmd: &str,
    extra_args: &[&str],
    build_and_run_dir: &Path,
    target_dir: &Path,
    envs: &[(&str, &str)],
) {
    let bin = ensure_verification_built_in(build_and_run_dir, target_dir);
    let bin_str = bin.to_string_lossy();
    let mut args = Vec::with_capacity(1 + extra_args.len());
    args.push(subcmd);
    args.extend_from_slice(extra_args);
    run_cmd_in_dir_with_env(&bin_str, &args, build_and_run_dir, envs);
}

fn run_verification_with_mode(
    mode: VerificationMode,
    subcmd: &str,
    extra_args: &[&str],
    envs: &[(&str, &str)],
) {
    let root = workspace_root();
    let target_dir = resolve_target_dir(&root);
    let bin = ensure_verification_built_in_mode(&root, &target_dir, mode);
    let bin_str = bin.to_string_lossy();
    let mut args = Vec::with_capacity(1 + extra_args.len());
    args.push(subcmd);
    args.extend_from_slice(extra_args);
    run_cmd_in_dir_with_env(&bin_str, &args, &root, envs);
}

pub fn run_verification_with_env(subcmd: &str, extra_args: &[&str], envs: &[(&str, &str)]) {
    run_verification_with_mode(VerificationMode::Static, subcmd, extra_args, envs);
}

pub fn run_verification_with_args(subcmd: &str, extra_args: &[&str]) {
    run_verification_with_env(subcmd, extra_args, &[]);
}

pub fn run_verification(subcmd: &str) {
    run_verification_with_args(subcmd, &[]);
}

pub fn run_scientific_verification_with_args(subcmd: &str, extra_args: &[&str]) {
    run_verification_with_mode(VerificationMode::Scientific, subcmd, extra_args, &[]);
}

pub fn run_scientific_verification(subcmd: &str) {
    run_scientific_verification_with_args(subcmd, &[]);
}

pub(crate) fn check_certificate_requires_scientific(args: &[&str]) -> bool {
    args.iter().any(|&arg| {
        matches!(
            arg,
            "--write" | "--update-trust" | "--write-trust" | "--output-cert"
        ) || arg.starts_with("--output-cert=")
    })
}

fn git_trim_stdout_in_dir(repo_dir: &Path, args: &[&str]) -> Option<String> {
    Command::new("git")
        .current_dir(repo_dir)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
}

pub(crate) fn branch_records_base_sha_in_dir(
    repo_dir: &Path,
    raw_base_sha: Option<&str>,
) -> Option<String> {
    let has_explicit_base = raw_base_sha
        .map(|s| s.trim().trim_matches('"').trim())
        .is_some_and(|s| !s.is_empty() && !s.chars().all(|c| c == '0'));
    if has_explicit_base {
        return None;
    }

    let head = git_trim_stdout_in_dir(
        repo_dir,
        &["rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
    )?;
    for candidate in ["origin/main", "main"] {
        let verify_spec = format!("{candidate}^{{commit}}");
        if git_trim_stdout_in_dir(
            repo_dir,
            &["rev-parse", "--verify", "--quiet", &verify_spec],
        )
        .is_some()
            && let Some(merge_base) =
                git_trim_stdout_in_dir(repo_dir, &["merge-base", "HEAD", candidate])
        {
            return (merge_base != head).then_some(merge_base);
        }
    }
    None
}

fn branch_records_base_sha() -> Option<String> {
    let raw_base = std::env::var("BASE_SHA").ok();
    branch_records_base_sha_in_dir(&workspace_root(), raw_base.as_deref())
}

fn run_clippy_lints() {
    println!("\n--- Step 3a: Clippy Lints (Host) ---");
    run_cmd("cargo", HOST_CLIPPY_ARGS);

    println!("\n--- Step 3b: Clippy Lints (WebAssembly) ---");
    run_cmd("cargo", WASM_CLIPPY_ARGS);
}

fn run_fast_preflight_gates() {
    println!("\n--- Step 1: Format Check ---");
    run_cmd("cargo", &["fmt", "--all", "--", "--check"]);

    println!("\n--- Step 2: Batched Static & Single-Pass AST Verification ---");
    if let Some(base_sha) = branch_records_base_sha() {
        run_verification_with_env(
            "batch-static",
            &[],
            &[("BASE_SHA", base_sha.as_str()), ("HEAD_SHA", "HEAD")],
        );
    } else {
        run_verification("batch-static");
    }
}

fn run_compile_and_doc_gates() {
    println!("\n--- Step 3: Clippy Lints ---");
    run_clippy_lints();

    println!("\n--- Step 4: Cargo Doc Verification ---");
    check_cargo_docs();

    println!("\n--- Step 5: Doc Tests ---");
    run_cmd("cargo", &["test", "--doc", "--workspace", "--all-features"]);

    println!("\n--- Step 5b: #![no_std] & Bare-Metal Verification ---");
    crate::no_std::check_no_std(&["--skip-std-default-docs".to_string()]);

    println!("\n--- Step 6: Markdown Documentation Links ---");
    check_markdown_links();

    println!("\n--- Step 6b: System Overview Freshness ---");
    crate::overview::generate_overview(&["--check".to_string()]);
}

fn run_audit_gates() {
    println!("\n--- Step 7: Supply-Chain & Numerical Security Gate ---");
    check_security(&[]);

    println!("\n--- Step 8: 6-Tier Scientific Verification Pyramid ---");
    run_scientific_verification("verify-pyramid");
}

pub fn lint_all() {
    println!("=== Running Workspace Lint Suite ===");
    run_fast_preflight_gates();
    run_compile_and_doc_gates();
    run_audit_gates();
    println!("\n=== All Lint Checks Passed Successfully ===");
}

pub fn verify_suite(args: &[String]) {
    println!("=== High-Integrity Verified Suite ===");
    let extra: Vec<&str> = args.iter().map(String::as_str).collect();
    run_scientific_verification_with_args("verify-suite", &extra);
}

pub fn check_certificate(args: &[String]) {
    println!("=== Check Verification Certificate ===");
    let extra: Vec<&str> = args.iter().map(String::as_str).collect();
    if check_certificate_requires_scientific(&extra) {
        run_scientific_verification_with_args("check-certificate", &extra);
    } else {
        run_verification_with_args("check-certificate", &extra);
    }
}

pub fn verify_records(args: &[String]) {
    println!("=== Verify Records ===");
    let extra: Vec<&str> = args.iter().map(String::as_str).collect();
    run_verification_with_args("verify-records", &extra);
}

pub fn traceability() {
    println!("=== Traceability Report ===");
    run_verification("traceability");
}

pub fn lint_workflows() {
    println!("=== Lint CI Workflows ===");
    run_verification("lint-workflows");
}

pub fn check_docs() {
    println!("=== Check Crate Documentation ===");
    run_verification("check-docs");
}

pub const CARGO_DOC_ARGS: &[&str] = &["doc", "--workspace", "--no-deps", "--all-features"];

pub fn check_cargo_docs() {
    println!("=== Cargo Doc Verification ===");
    run_cmd_with_env("cargo", CARGO_DOC_ARGS, &[("RUSTDOCFLAGS", "-D warnings")]);
}

pub fn check_file_lengths() {
    println!("=== Check File Lengths ===");
    run_verification("check-file-lengths");
}

pub fn check_duplicates() {
    println!("=== Check AST Code Duplicates ===");
    run_verification("check-duplicates");
}

pub fn check_api_drift() {
    println!("=== Check Public API Drift ===");
    run_verification("check-api-drift");
}

pub fn check_maturity(args: &[String]) {
    println!("=== Check Maturity Qualification Gates ===");
    let ast_only = args.iter().any(|a| a == "--ast-only");
    let forwarded: Vec<&str> = args
        .iter()
        .filter(|a| a.as_str() != "--ast-only")
        .map(String::as_str)
        .collect();
    run_verification_with_args("check-maturity", &forwarded);
    if !ast_only {
        println!("\n--- Verifying Workspace Compile Health ---");
        run_cmd_in_path(
            "cargo",
            &["check", "--workspace", "--lib", "--tests"],
            &workspace_root(),
        );
    }
}

pub fn check_profiles() {
    println!("=== Check Cargo Profiles ===");
    run_verification("check-profiles");
}

pub fn check_dag() {
    println!("=== Check Workspace Tier DAG ===");
    run_verification("check-dag");
}

pub fn check_release_tag(args: &[String]) {
    println!("=== Check Release Tag Parity ===");
    let extra: Vec<&str> = args.iter().map(String::as_str).collect();
    run_verification_with_args("check-release-tag", &extra);
}

pub fn check_entropy() {
    println!("=== Check Entropy and Secrets ===");
    run_verification("check-entropy");
}

pub fn check_security(args: &[String]) {
    println!("=== Check Supply-Chain & Numerical Security Gate ===");
    let extra: Vec<&str> = args.iter().map(String::as_str).collect();
    run_verification_with_args("check-security", &extra);
}

pub fn check_vulnerabilities() {
    println!("=== Check Dependency Vulnerabilities ===");
    run_verification("check-vulnerabilities");
}

pub fn test_policy_audit() {
    println!("=== Run Policy Audit ===");
    run_verification("test-policy-audit");
}

pub fn check_staged_duplicates() {
    run_verification("check-staged-duplicates");
}

pub fn regenerate_baseline(args: &[String]) {
    println!("=== Regenerate Public API Baseline ===");
    let extra: Vec<&str> = args.iter().map(String::as_str).collect();
    run_verification_with_args("regenerate-baseline", &extra);
}

pub(crate) fn run_cmd_in_path(cmd: &str, args: &[&str], dir: &Path) {
    println!("Running (in {}): {cmd} {}", dir.display(), args.join(" "));
    let status = Command::new(cmd).args(args).current_dir(dir).status();
    match status {
        Ok(s) if s.success() => (),
        _ => {
            eprintln!("Command failed!");
            exit(1);
        }
    }
}

#[cfg(test)]
mod tests;
