use super::{resolve_target_dir, run_cmd_in_dir_with_env, workspace_root};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VerificationMode {
    Static,
    Advisories,
    Scientific,
    ScientificAdvisories,
}

static STATIC_VERIFICATION_BUILT: AtomicBool = AtomicBool::new(false);
static ADVISORIES_VERIFICATION_BUILT: AtomicBool = AtomicBool::new(false);
static SCIENTIFIC_VERIFICATION_BUILT: AtomicBool = AtomicBool::new(false);
static SCIENTIFIC_ADVISORIES_VERIFICATION_BUILT: AtomicBool = AtomicBool::new(false);

pub(crate) fn unified_verification_bin_for_mode(
    target_dir: &Path,
    mode: VerificationMode,
) -> PathBuf {
    let bin_name = match mode {
        VerificationMode::Static => "unified_verification",
        VerificationMode::Advisories => "unified_verification_advisories",
        VerificationMode::Scientific | VerificationMode::ScientificAdvisories => {
            "unified_verification_scientific"
        }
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
        VerificationMode::Advisories => &[
            "build",
            "-p",
            "unified_verification",
            "--features",
            "advisories",
            "--bin",
            "unified_verification_advisories",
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
        VerificationMode::ScientificAdvisories => &[
            "build",
            "-p",
            "unified_verification",
            "--features",
            "scientific,advisories",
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
        VerificationMode::Advisories => &ADVISORIES_VERIFICATION_BUILT,
        VerificationMode::Scientific => &SCIENTIFIC_VERIFICATION_BUILT,
        VerificationMode::ScientificAdvisories => &SCIENTIFIC_ADVISORIES_VERIFICATION_BUILT,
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

fn invoke_verification_bin(
    bin: &Path,
    subcmd: &str,
    extra_args: &[&str],
    run_dir: &Path,
    envs: &[(&str, &str)],
) {
    let bin_str = bin.to_string_lossy();
    let mut args = Vec::with_capacity(1 + extra_args.len());
    args.push(subcmd);
    args.extend_from_slice(extra_args);
    run_cmd_in_dir_with_env(&bin_str, &args, run_dir, envs);
}

pub(crate) fn run_verification_in_dir_with_env(
    subcmd: &str,
    extra_args: &[&str],
    build_and_run_dir: &Path,
    target_dir: &Path,
    envs: &[(&str, &str)],
) {
    let bin = ensure_verification_built_in(build_and_run_dir, target_dir);
    invoke_verification_bin(&bin, subcmd, extra_args, build_and_run_dir, envs);
}

pub(crate) fn run_verification_with_mode(
    mode: VerificationMode,
    subcmd: &str,
    extra_args: &[&str],
    envs: &[(&str, &str)],
) {
    let root = workspace_root();
    let target_dir = resolve_target_dir(&root);
    let bin = ensure_verification_built_in_mode(&root, &target_dir, mode);
    invoke_verification_bin(&bin, subcmd, extra_args, &root, envs);
}

pub(crate) fn check_certificate_requires_scientific(args: &[&str]) -> bool {
    args.iter().any(|&arg| {
        matches!(
            arg,
            "--write" | "--update-trust" | "--write-trust" | "--output-cert"
        ) || arg.starts_with("--output-cert=")
    })
}

pub(crate) fn check_security_requires_advisories(args: &[&str]) -> bool {
    !args.contains(&"--skip-network")
}

pub(crate) fn verify_suite_requires_advisories(args: &[&str]) -> bool {
    !args.contains(&"--coverage-only")
}
