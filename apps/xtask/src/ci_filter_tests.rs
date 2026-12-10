use crate::ci_matrix::evaluate_changed_paths;
use crate::staged::parse_workspace_members;
use std::fs;
use std::path::Path;

const NON_INSTALLER_MEMBERS: &[&str] = &[
    "apps/xtask",
    "crates/04_bindings/markdown_tests",
    "apps/unified_verification",
];

pub(super) fn assert_ci_static_and_dedup_parity(ci_yaml: &str) {
    for required_cmd in [
        "cargo build -p unified_verification",
        "cargo run -p unified_verification -- batch-static",
        "cargo run -p unified_verification -- check-release-tag",
        "cargo run -p unified_verification -- check-release-tag --require-tag --github-output \"$GITHUB_OUTPUT\"",
        "cargo run -p unified_verification -- verify-suite --coverage-only",
        "cargo run -p xtask -- ci-detect-changes --github-output \"$GITHUB_OUTPUT\"",
        "uses: ./.github/actions/setup-lean",
        "uses: ./.github/actions/setup-rust-env",
        "uses: ./.github/actions/verify-sha256sums",
        "cargo run -p xtask -- generate-overview --check",
        "- name: Build (Native)\n        if: runner.os != 'Linux'",
    ] {
        assert!(
            ci_yaml.contains(required_cmd),
            "ci.yml missing expected CI command: {required_cmd}"
        );
    }
    for forbidden in [
        "unified_verification --release",
        "name: Check Workspace (WASM)",
        "name: Check Workspace Tests (WASM)",
    ] {
        assert!(
            !ci_yaml.contains(forbidden),
            "ci.yml must not retain redundant step or release verification flag: {forbidden}"
        );
    }
}

fn slice_job_block<'a>(ci_yaml: &'a str, job_id: &str, next_job_id: Option<&str>) -> &'a str {
    let header = format!("\n  {job_id}:\n");
    let start = ci_yaml
        .find(&header)
        .unwrap_or_else(|| panic!("ci.yml missing job '{job_id}'"));
    match next_job_id {
        Some(next) => {
            let next_header = format!("\n  {next}:\n");
            let rel_end = ci_yaml[start..]
                .find(&next_header)
                .unwrap_or_else(|| panic!("ci.yml missing job '{next}' after '{job_id}'"));
            &ci_yaml[start..start + rel_end]
        }
        None => &ci_yaml[start..],
    }
}

fn assert_feature_matrix_dynamic(feature_matrix_seed: &str, feature_matrix: &str) {
    assert!(feature_matrix_seed.contains("cache-scope: features-shared"));
    assert!(feature_matrix_seed.contains("cache-profile: dev"));
    assert!(feature_matrix_seed.contains("cache-restore-only: \"false\""));
    assert!(feature_matrix_seed.contains("if: steps.rust-env.outputs.target-cache-hit != 'true'"));
    assert!(feature_matrix.contains("\n    needs: [detect-changes, feature-matrix-seed]\n"));
    assert!(feature_matrix.contains("fromJson(needs.detect-changes.outputs.feature_matrix)"));
    assert!(feature_matrix.contains("cache-restore-only: \"true\""));
    assert!(!feature_matrix.contains("cache_seed_feature"));
    assert!(!feature_matrix.contains("Seed Shared Feature Cache"));
    for hardcoded_domain in [
        "- pure_math",
        "- applied",
        "- ai",
        "- biology",
        "- climate",
        "- engineering",
        "- epidemiology",
        "- physics",
        "matrix.feature == 'climate'",
        "matrix.feature != 'climate'",
    ] {
        assert!(
            !feature_matrix.contains(hardcoded_domain),
            "feature-matrix must not hardcode domain '{hardcoded_domain}'"
        );
    }
}

fn assert_parallel_dag_invariants(ci_yaml: &str) {
    let detect_changes = slice_job_block(ci_yaml, "detect-changes", Some("pre-flight"));
    let preflight = slice_job_block(ci_yaml, "pre-flight", Some("build-native"));
    let build_native = slice_job_block(ci_yaml, "build-native", Some("build-wasm"));
    let build_wasm = slice_job_block(ci_yaml, "build-wasm", Some("compile-papers"));
    let compile_papers = slice_job_block(ci_yaml, "compile-papers", Some("feature-matrix-seed"));
    let feature_matrix_seed =
        slice_job_block(ci_yaml, "feature-matrix-seed", Some("feature-matrix"));
    let feature_matrix = slice_job_block(ci_yaml, "feature-matrix", Some("package"));
    let package = slice_job_block(ci_yaml, "package", Some("deploy-pages"));
    let deploy_pages = slice_job_block(ci_yaml, "deploy-pages", Some("publish-release"));
    let publish_release = slice_job_block(ci_yaml, "publish-release", None);

    assert!(detect_changes.contains("timeout-minutes: 5"));
    assert!(detect_changes.contains("feature_matrix:"));
    assert!(!detect_changes.contains("cache_seed_feature:"));

    for (job_name, block) in [
        ("pre-flight", preflight),
        ("build-native", build_native),
        ("build-wasm", build_wasm),
        ("feature-matrix-seed", feature_matrix_seed),
    ] {
        assert!(
            !block.contains("\n    needs:"),
            "{job_name} must start immediately without job-level needs"
        );
    }
    assert_feature_matrix_dynamic(feature_matrix_seed, feature_matrix);

    assert!(!preflight.contains("\n    outputs:"));
    assert!(!ci_yaml.contains("needs.detect-changes.outputs.native_matrix"));
    assert!(!build_native.contains("needs.detect-changes"));
    assert!(!build_wasm.contains("needs.detect-changes"));
    assert!(build_native.contains(
        "fromJSON((github.event_name == 'pull_request' || github.event_name == 'merge_group')"
    ));
    assert!(compile_papers.contains("\n    needs: detect-changes\n"));
    assert!(compile_papers.contains("needs.detect-changes.outputs.papers_changed == 'true'"));
    assert!(package.contains("\n    needs: detect-changes\n"));
    assert!(package.contains("needs.detect-changes.outputs.installer_changed == 'true'"));
    assert!(package.contains("IS_PRERELEASE: ${{ needs.detect-changes.outputs.is_prerelease }}"));
    assert!(package.contains("WIX_VERSION: ${{ needs.detect-changes.outputs.wix_version }}"));
    assert!(!ci_yaml.contains("needs.pre-flight.outputs."));
    assert!(deploy_pages.contains(
        "\n    needs: [pre-flight, build-native, build-wasm, compile-papers, feature-matrix]\n"
    ));
    assert!(publish_release.contains(
        "\n    needs: [pre-flight, build-native, build-wasm, package, compile-papers, feature-matrix, bindings]\n"
    ));
    assert!(publish_release.contains("cache-scope: preflight"));
    assert!(publish_release.contains("cache-profile: dev"));
}

pub(super) fn assert_detect_changes_invariants(ci_yaml: &str) {
    let detect_job = slice_job_block(ci_yaml, "detect-changes", Some("pre-flight"));
    for env_binding in ["EVENT_NAME:", "BASE_SHA:", "HEAD_SHA:"] {
        assert!(
            detect_job.contains(env_binding),
            "detect-changes must bind {env_binding} in env:"
        );
    }
    assert!(
        detect_job
            .contains("cargo run -p xtask -- ci-detect-changes --github-output \"$GITHUB_OUTPUT\""),
        "detect-changes must invoke xtask ci-detect-changes"
    );
    assert!(
        !ci_yaml.contains("No GUI or workspace manifest changes detected"),
        "stale package skip message must be updated"
    );
    assert!(ci_yaml.contains("MATRIX_TARGET: ${{ matrix.target }}"));
    assert!(ci_yaml.contains("bash scripts/ci/package_installer.sh"));
    assert_parallel_dag_invariants(ci_yaml);
}

pub(super) fn assert_workspace_members_parity(root_toml: &str) {
    let members = parse_workspace_members(root_toml);
    assert!(
        members.len() >= 20,
        "expected full root workspace member list, got {}",
        members.len()
    );
    let mut linked_count = 0usize;
    for member in &members {
        let probe = format!("{member}/Cargo.toml");
        let (_, installer) = evaluate_changed_paths(&[probe.as_str()]);
        if NON_INSTALLER_MEMBERS.contains(&member.as_str()) {
            assert!(
                !installer,
                "non-linked workspace member {member} should not set installer_changed"
            );
        } else {
            linked_count += 1;
            assert!(
                installer,
                "linked workspace member {member} must set installer_changed"
            );
        }
    }
    assert!(
        linked_count >= 17,
        "expected math_explorer_gui plus 16 linked crates, got {linked_count}"
    );
    assert_eq!(
        evaluate_changed_paths(&["crates/future_new_crate/src/lib.rs"]),
        (false, true),
        "new crates under crates/* must automatically trigger installer_changed"
    );
}

const EXPECTED_SCOPED_CASES: &[(&str, bool, bool)] = &[
    ("LICENSE", false, true),
    ("apps/math_explorer_gui/src/main.rs", false, true),
    ("apps/oxidize-cli/src/main.rs", false, true),
    ("crates/04_bindings/oxidizemath/src/lib.rs", false, true),
    ("crates/04_bindings/math_explorer/src/lib.rs", false, true),
    ("crates/04_bindings/egui_plot/src/lib.rs", false, true),
    ("crates/01_pure/oxidize_core/build.rs", false, true),
    (
        "crates/00_foundation/verified_engine_macros/src/embed_theory.rs",
        false,
        true,
    ),
    ("papers/cera_framework.tex", true, true),
    ("apps/xtask/Cargo.toml", true, false),
    ("apps/xtask/README.md", true, false),
    ("apps/xtask/src/main.rs", true, false),
    ("apps/xtask/src/papers/bundle.rs", true, false),
    ("traceability.toml", true, false),
    ("verification_trust.json", true, false),
    ("verification_whitelist.toml", true, false),
    ("proofs/OxidizeMath/IntervalSoundness.lean", true, true),
    ("Cargo.toml", true, true),
    ("Cargo.lock", true, true),
    ("rust-toolchain.toml", true, true),
    (".cargo/config.toml", true, true),
    (".github/actions/cargo-cache/action.yml", true, true),
    (".github/actions/ci-tool-cache/action.yml", false, true),
    (".github/actions/setup-rust-env/action.yml", true, true),
    (".github/actions/verify-sha256sums/action.yml", false, true),
    ("scripts/ci/package_installer.sh", true, true),
    ("scripts/ci/assemble_pages_site.sh", true, true),
    (".github/workflows/ci.yml", true, true),
    ("docs/README.md", false, false),
    ("docs/adr/0001-dynamic-workspace-discovery.md", false, false),
    ("AGENTS.md", false, false),
    ("CONTRIBUTING.md", false, false),
    ("apps/unified_verification/src/main.rs", false, false),
    ("crates/04_bindings/markdown_tests/build.rs", false, false),
];

pub(super) fn assert_scoped_triggers_and_skips() {
    for &(path, exp_papers, exp_installer) in EXPECTED_SCOPED_CASES {
        assert_eq!(
            evaluate_changed_paths(&[path]),
            (exp_papers, exp_installer),
            "unexpected (papers_changed, installer_changed) for {path}"
        );
    }
    assert_eq!(
        evaluate_changed_paths(&[
            "crates/03_domains/domain_physics/src/lib.rs",
            "apps/unified_verification/src/main.rs",
            "docs/README.md",
        ]),
        (false, true),
        "ignored trailing paths must not reset installer_changed once set"
    );
}

#[test]
fn test_agents_md_scoped_trigger_parity() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let agents_md = fs::read_to_string(ws_root.join("AGENTS.md"))
        .expect("failed to read AGENTS.md")
        .replace("\r\n", "\n");
    for expected_doc_token in [
        "crates/04_bindings/markdown_tests/*",
        "apps/unified_verification/*",
        "crates/*",
        "apps/*",
        "LICENSE",
        "papers/*",
        "apps/xtask/*",
        "traceability.toml",
        "verification_trust.json",
        "verification_whitelist.toml",
        "proofs/*",
        "rust-toolchain.toml",
        ".cargo/*",
        ".github/actions/cargo-cache/*",
        ".github/actions/ci-tool-cache/*",
        "direct merges to `main`",
    ] {
        assert!(
            agents_md.contains(expected_doc_token),
            "AGENTS.md missing scoped trigger note: {expected_doc_token}"
        );
    }
}
