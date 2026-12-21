use super::*;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};

static GATE_REPO_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    assert!(out.status.success(), "git {:?} failed", args);
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn init_gate_repo() -> PathBuf {
    let id = GATE_REPO_COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("xtask_gates_test_{}_{}", std::process::id(), id));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    git(&dir, &["init"]);
    git(&dir, &["branch", "-M", "main"]);
    git(&dir, &["config", "user.email", "test@example.com"]);
    git(&dir, &["config", "user.name", "Test"]);
    fs::write(dir.join("README.md"), "init\n").unwrap();
    git(&dir, &["add", "."]);
    git(&dir, &["commit", "-m", "init"]);
    dir
}

#[test]
fn test_branch_records_base_sha_handles_staged_files_and_origin_main() {
    let dir = init_gate_repo();
    let base = git(&dir, &["rev-parse", "HEAD"]);
    assert_eq!(branch_records_base_sha_in_dir(&dir, None), None);

    // Set refs/remotes/origin/main to base, then commit directly on local main
    git(&dir, &["update-ref", "refs/remotes/origin/main", &base]);
    fs::write(dir.join("crates_touch.txt"), "branch edit\n").unwrap();
    git(&dir, &["add", "crates_touch.txt"]);
    git(
        &dir,
        &["commit", "-m", "commit on local main ahead of origin/main"],
    );

    // Prefer origin/main over local main when local main == HEAD
    assert_eq!(
        branch_records_base_sha_in_dir(&dir, None),
        Some(base.clone())
    );

    // Staged files must NOT clear branch_records_base_sha
    fs::write(dir.join("staged_note.txt"), "staged\n").unwrap();
    git(&dir, &["add", "staged_note.txt"]);
    assert_eq!(
        branch_records_base_sha_in_dir(&dir, None),
        Some(base.clone())
    );

    // Zero BASE_SHA still computes merge-base; explicit non-zero BASE_SHA defers to caller
    let zero40 = "0".repeat(40);
    assert_eq!(
        branch_records_base_sha_in_dir(&dir, Some(&zero40)),
        Some(base)
    );
    assert_eq!(branch_records_base_sha_in_dir(&dir, Some("deadbeef")), None);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_verification_modes_separate_binaries_and_check_certificate_routing() {
    let target_dir = Path::new("/tmp/oxidize_target_probe");
    let static_bin = unified_verification_bin_for_mode(target_dir, VerificationMode::Static);
    let adv_bin = unified_verification_bin_for_mode(target_dir, VerificationMode::Advisories);
    let sci_bin = unified_verification_bin_for_mode(target_dir, VerificationMode::Scientific);
    assert_ne!(static_bin, adv_bin);
    assert_ne!(static_bin, sci_bin);
    assert_ne!(adv_bin, sci_bin);
    assert!(
        static_bin
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("unified_verification")
    );
    assert!(
        adv_bin
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("unified_verification_advisories")
    );
    assert!(
        sci_bin
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("unified_verification_scientific")
    );
    assert!(!verification_build_args(VerificationMode::Static).contains(&"--features"));
    let adv_args = verification_build_args(VerificationMode::Advisories);
    assert!(adv_args.contains(&"--features") && adv_args.contains(&"advisories"));
    assert!(adv_args.contains(&"--bin") && adv_args.contains(&"unified_verification_advisories"));
    let sci_args = verification_build_args(VerificationMode::Scientific);
    assert!(sci_args.contains(&"--features") && sci_args.contains(&"scientific"));
    assert!(sci_args.contains(&"--bin") && sci_args.contains(&"unified_verification_scientific"));

    assert!(!check_certificate_requires_scientific(&[]));
    assert!(!check_certificate_requires_scientific(&["--check"]));
    assert!(!check_certificate_requires_scientific(&[
        "--output-cert",
        "target/verification/Verification_Certificate.json"
    ]));
    assert!(!check_certificate_requires_scientific(&[
        "--output-cert=target/cert.json"
    ]));
    assert!(!check_certificate_requires_scientific(&["--write"]));
    assert!(check_certificate_requires_scientific(&["--update-trust"]));
    assert!(check_certificate_requires_scientific(&["--write-trust"]));

    assert!(check_security_requires_advisories(&[]));
    assert!(check_security_requires_advisories(&["--skip-tests"]));
    assert!(!check_security_requires_advisories(&["--skip-network"]));
    assert!(!check_security_requires_advisories(&[
        "--skip-network",
        "--skip-tests"
    ]));
}

#[test]
fn test_verify_suite_routing_and_scientific_advisories_mode() {
    let target_dir = Path::new("/tmp/oxidize_target_probe");
    let sci_bin = unified_verification_bin_for_mode(target_dir, VerificationMode::Scientific);
    let sci_adv_bin =
        unified_verification_bin_for_mode(target_dir, VerificationMode::ScientificAdvisories);
    assert_eq!(sci_bin, sci_adv_bin);

    let sci_adv_args = verification_build_args(VerificationMode::ScientificAdvisories);
    assert!(sci_adv_args.contains(&"--features"));
    assert!(sci_adv_args.contains(&"scientific,advisories"));
    assert!(sci_adv_args.contains(&"--bin"));
    assert!(sci_adv_args.contains(&"unified_verification_scientific"));

    assert!(verify_suite_requires_advisories(&[]));
    assert!(verify_suite_requires_advisories(&[
        "--check",
        "--output-cert",
        "target/verification/Verification_Certificate.json"
    ]));
    assert!(!verify_suite_requires_advisories(&["--coverage-only"]));
    assert!(!verify_suite_requires_advisories(&[
        "--coverage-only",
        "--check",
        "--allow-local-dev"
    ]));
}

fn parse_workspace_package_version(cargo_toml: &str) -> Option<String> {
    let mut in_workspace_package = false;
    for raw_line in cargo_toml.lines() {
        let line = raw_line.trim();
        if line.starts_with('[') {
            in_workspace_package = line == "[workspace.package]";
            continue;
        }
        if in_workspace_package
            && let Some(rest) = line.strip_prefix("version")
            && let Some(rhs) = rest.trim_start().strip_prefix('=')
        {
            let value = rhs.trim().trim_matches('"');
            if !value.is_empty() {
                return Some(value.to_string());
            }
        }
    }
    None
}

#[test]
fn test_agents_md_matches_workspace_version_and_ci_verification() {
    let root = workspace_root();
    let cargo_toml =
        fs::read_to_string(root.join("Cargo.toml")).expect("failed to read root Cargo.toml");
    let version = parse_workspace_package_version(&cargo_toml)
        .expect("missing [workspace.package].version in root Cargo.toml");
    let agents_md = fs::read_to_string(root.join("AGENTS.md")).expect("failed to read AGENTS.md");

    let expected_tag = format!("RELEASE_TAG=v{version}");
    assert!(
        agents_md.contains(&expected_tag),
        "AGENTS.md must document {expected_tag} to match [workspace.package].version"
    );
    assert!(
        agents_md.contains("cargo test -p ci_verification workflow_linter"),
        "AGENTS.md must target ci_verification for workflow_linter tests"
    );
    assert!(
        !agents_md.contains("cargo test -p unified_verification workflow_linter"),
        "AGENTS.md must not reference relocated unified_verification workflow_linter tests"
    );
}
