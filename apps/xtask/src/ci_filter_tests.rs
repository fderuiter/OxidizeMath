use crate::ci_matrix::{ScopedChangeFlags, evaluate_changed_paths};
use crate::staged::parse_workspace_members;
use std::fs;
use std::path::Path;
use workspace_manifest::discover_gui_crates_std;

const BINDINGS_MEMBERS: &[&str] = &[
    "crates/04_bindings/oxidize_ffi",
    "crates/04_bindings/oxidize_py",
];
const NON_WASM_MEMBERS: &[&str] = &[
    "apps/benchmarks",
    "apps/xtask",
    "apps/unified_verification",
    "crates/04_bindings/markdown_tests",
    "crates/04_bindings/oxidize_ffi",
    "crates/04_bindings/oxidize_py",
];

pub(super) fn read_modular_ci_workflows(ws_root: &Path) -> String {
    [
        ".github/workflows/ci.yml",
        ".github/workflows/ci-preflight.yml",
        ".github/workflows/ci-native.yml",
        ".github/workflows/ci-wasm.yml",
        ".github/workflows/ci-artifacts.yml",
        ".github/workflows/ci-pages.yml",
        ".github/workflows/ci-release.yml",
    ]
    .iter()
    .map(|rel| {
        fs::read_to_string(ws_root.join(rel))
            .unwrap_or_else(|e| panic!("failed to read {rel}: {e}"))
            .replace("\r\n", "\n")
    })
    .collect::<Vec<_>>()
    .join("\n")
}

pub(super) fn assert_ci_static_and_dedup_parity(combined_ci_yaml: &str) {
    for required_cmd in [
        "cargo build -p unified_verification",
        "cargo run -p unified_verification -- batch-static",
        "cargo run -p unified_verification -- check-release-tag",
        "cargo run -p unified_verification --features scientific --bin unified_verification_scientific -- verify-pyramid",
        "cargo run -p unified_verification --features scientific --bin unified_verification_scientific -- check-certificate",
        "check-release-tag --require-tag --github-output \"$GITHUB_OUTPUT\"",
        "cargo run -p unified_verification --features scientific --bin unified_verification_scientific -- verify-suite --coverage-only",
        "cargo run -p xtask -- ci-detect-changes --github-output \"$GITHUB_OUTPUT\"",
        "uses: ./.github/actions/setup-lean",
        "uses: ./.github/actions/setup-rust-env",
        "uses: ./.github/actions/verify-sha256sums",
        "cargo run -p xtask -- generate-overview --check",
        "- name: Build (Native)\n        if: runner.os != 'Linux'",
    ] {
        assert!(
            combined_ci_yaml.contains(required_cmd),
            "modular CI workflows missing expected command: {required_cmd}"
        );
    }
    for forbidden in [
        "unified_verification --release",
        "name: Check Workspace (WASM)",
        "name: Check Workspace Tests (WASM)",
    ] {
        assert!(
            !combined_ci_yaml.contains(forbidden),
            "modular CI workflows must not retain redundant step or release flag: {forbidden}"
        );
    }
    let preflight_static = slice_job_block(
        combined_ci_yaml,
        "preflight-static",
        Some("preflight-scientific"),
    );
    assert!(
        !preflight_static.contains("--features scientific"),
        "preflight-static must not invoke --features scientific"
    );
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
    for required_seed_cmd in [
        "cargo build -p xtask",
        "cargo test -p oxidizemath --no-run --no-default-features --features runtime-metrics",
        "cargo test -p math_explorer --no-run --no-default-features --lib --benches",
        "cargo clippy --no-deps -p math_explorer_gui --lib --bins --tests --no-default-features -- -D warnings",
    ] {
        assert!(
            feature_matrix_seed.contains(required_seed_cmd),
            "feature-matrix-seed missing aligned seed command: {required_seed_cmd}"
        );
    }
    for forbidden_seed in ["--all-features", "cargo check -p math_explorer_gui"] {
        assert!(
            !feature_matrix_seed.contains(forbidden_seed),
            "feature-matrix-seed must not regress to: {forbidden_seed}"
        );
    }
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
    let package = slice_job_block(ci_yaml, "package", Some("bindings"));
    let bindings = slice_job_block(ci_yaml, "bindings", Some("ci-gate"));
    let ci_gate = slice_job_block(ci_yaml, "ci-gate", Some("deploy-pages"));
    let deploy_pages = slice_job_block(ci_yaml, "deploy-pages", Some("publish-release"));
    let publish_release = slice_job_block(ci_yaml, "publish-release", None);

    assert!(detect_changes.contains("timeout-minutes: 5"));
    for output_key in [
        "docs_only:",
        "rust_changed:",
        "wasm_changed:",
        "bindings_changed:",
        "installer_changed:",
        "papers_changed:",
        "feature_matrix:",
    ] {
        assert!(
            detect_changes.contains(output_key),
            "detect-changes missing output {output_key}"
        );
    }

    assert!(preflight.contains("uses: ./.github/workflows/ci-preflight.yml"));
    assert!(build_native.contains("uses: ./.github/workflows/ci-native.yml"));
    assert!(build_native.contains("needs.detect-changes.outputs.rust_changed == 'true'"));
    assert!(build_wasm.contains("uses: ./.github/workflows/ci-wasm.yml"));
    assert!(build_wasm.contains("needs.detect-changes.outputs.wasm_changed == 'true'"));
    assert!(compile_papers.contains("uses: ./.github/workflows/ci-artifacts.yml"));
    assert!(compile_papers.contains("needs.detect-changes.outputs.papers_changed == 'true'"));
    assert!(package.contains("uses: ./.github/workflows/ci-artifacts.yml"));
    assert!(package.contains("needs.detect-changes.outputs.rust_changed == 'true'"));
    assert!(package.contains("needs.detect-changes.outputs.installer_changed == 'true'"));
    assert!(package.contains("all_targets:"));
    assert!(bindings.contains("uses: ./.github/workflows/bindings.yml"));
    assert!(bindings.contains("needs.detect-changes.outputs.bindings_changed == 'true'"));
    assert!(ci_gate.contains("name: CI Gate"));
    assert!(ci_gate.contains("if: always()"));
    assert_feature_matrix_dynamic(feature_matrix_seed, feature_matrix);

    assert!(deploy_pages.contains("uses: ./.github/workflows/ci-pages.yml"));
    assert!(deploy_pages.contains(
        "\n    needs: [pre-flight, build-native, build-wasm, compile-papers, feature-matrix]\n"
    ));
    assert!(publish_release.contains("uses: ./.github/workflows/ci-release.yml"));
    assert!(publish_release.contains(
        "\n    needs: [pre-flight, build-native, build-wasm, package, compile-papers, feature-matrix, bindings]\n"
    ));
}

pub(super) fn assert_detect_changes_invariants(ci_yaml: &str, artifacts_yaml: &str) {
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
    assert!(artifacts_yaml.contains("MATRIX_TARGET: ${{ matrix.target }}"));
    assert!(artifacts_yaml.contains("bash scripts/ci/package_installer.sh"));
    assert!(artifacts_yaml.contains("inputs.all_targets == 'true'"));
    assert_parallel_dag_invariants(ci_yaml);
}

fn expected_installer_members(ws_root: &Path) -> Vec<String> {
    let gui_crates = discover_gui_crates_std(ws_root).expect("must discover GUI crates");
    assert!(
        gui_crates
            .iter()
            .any(|c| c.member_path == "apps/gui_framework"),
        "expected apps/gui_framework in discovered GUI crates"
    );
    let workbench_count = gui_crates
        .iter()
        .filter(|c| c.member_path.starts_with("apps/gui_workbench_"))
        .count();
    assert!(
        workbench_count >= 6,
        "expected all apps/gui_workbench_* crates, got {workbench_count}"
    );
    let mut installer_members: Vec<String> =
        gui_crates.iter().map(|c| c.member_path.clone()).collect();
    installer_members.push("apps/oxidize-cli".to_string());
    installer_members
}

pub(super) fn assert_workspace_members_parity(root_toml: &str) {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let installer_members = expected_installer_members(&ws_root);

    let members = parse_workspace_members(root_toml);
    assert!(
        members.len() >= 20,
        "expected full root workspace member list, got {}",
        members.len()
    );
    let mut wasm_count = 0usize;
    for member in &members {
        let probe = format!("{member}/Cargo.toml");
        let flags = evaluate_changed_paths(&[probe.as_str()]);
        assert!(
            !flags.docs_only && flags.rust_changed,
            "workspace member {member} must set rust_changed=true and docs_only=false"
        );
        assert_eq!(
            flags.installer_changed,
            installer_members.iter().any(|m| m == member),
            "unexpected installer_changed for workspace member {member}"
        );
        assert_eq!(
            flags.bindings_changed,
            BINDINGS_MEMBERS.contains(&member.as_str()),
            "unexpected bindings_changed for workspace member {member}"
        );
        if NON_WASM_MEMBERS.contains(&member.as_str()) {
            assert!(
                !flags.wasm_changed,
                "non-WASM workspace member {member} should not set wasm_changed"
            );
        } else {
            wasm_count += 1;
            assert!(
                flags.wasm_changed,
                "WASM-relevant workspace member {member} must set wasm_changed"
            );
        }
    }
    assert!(
        wasm_count >= 15,
        "expected math_explorer_gui plus linked WASM crates, got {wasm_count}"
    );
    let future = evaluate_changed_paths(&["crates/future_new_crate/src/lib.rs"]);
    assert!(
        future.rust_changed && future.wasm_changed && !future.installer_changed,
        "new crates under crates/* must trigger rust+wasm without triggering installer"
    );
}

// Tuple: (path, docs_only, rust_changed, wasm_changed, bindings_changed, installer_changed, papers_changed)
const EXPECTED_SCOPED_CASES: &[(&str, bool, bool, bool, bool, bool, bool)] = &[
    ("LICENSE", false, true, false, false, true, false),
    (
        "apps/math_explorer_gui/src/main.rs",
        false,
        true,
        true,
        false,
        true,
        false,
    ),
    (
        "apps/oxidize-cli/src/main.rs",
        false,
        true,
        true,
        false,
        true,
        false,
    ),
    (
        "crates/04_bindings/oxidize_ffi/src/lib.rs",
        false,
        true,
        false,
        true,
        false,
        false,
    ),
    (
        "crates/04_bindings/oxidize_py/src/lib.rs",
        false,
        true,
        false,
        true,
        false,
        false,
    ),
    (
        "crates/01_pure/oxidize_core/build.rs",
        false,
        true,
        true,
        false,
        false,
        false,
    ),
    (
        "papers/cera_framework.tex",
        false,
        false,
        false,
        false,
        false,
        true,
    ),
    (
        "apps/xtask/Cargo.toml",
        false,
        true,
        false,
        false,
        false,
        true,
    ),
    ("traceability.toml", false, true, true, false, false, true),
    ("Cargo.toml", false, true, true, true, true, true),
    ("Cargo.lock", false, true, true, true, true, true),
    ("rust-toolchain.toml", false, true, true, true, true, true),
    (".cargo/config.toml", false, true, true, true, true, true),
    (
        ".github/workflows/ci.yml",
        false,
        true,
        true,
        true,
        true,
        true,
    ),
    ("docs/README.md", true, false, false, false, false, false),
    (
        "docs/adr/0001-dynamic-workspace-discovery.md",
        true,
        false,
        false,
        false,
        false,
        false,
    ),
    ("AGENTS.md", true, false, false, false, false, false),
    ("CONTRIBUTING.md", true, false, false, false, false, false),
    (
        "apps/unified_verification/src/main.rs",
        false,
        true,
        false,
        false,
        false,
        true,
    ),
    (
        "crates/04_bindings/markdown_tests/build.rs",
        false,
        true,
        false,
        false,
        false,
        false,
    ),
    (
        ".github/actions/setup-wasm-web/action.yml",
        false,
        true,
        true,
        false,
        false,
        false,
    ),
];

pub(super) fn assert_scoped_triggers_and_skips() {
    for &(path, docs, rust, wasm, bindings, installer, papers) in EXPECTED_SCOPED_CASES {
        let expected = ScopedChangeFlags {
            docs_only: docs,
            rust_changed: rust,
            wasm_changed: wasm,
            bindings_changed: bindings,
            installer_changed: installer,
            papers_changed: papers,
        };
        assert_eq!(
            evaluate_changed_paths(&[path]),
            expected,
            "unexpected ScopedChangeFlags for {path}"
        );
    }
    let mixed = evaluate_changed_paths(&[
        "crates/03_domains/domain_physics/src/lib.rs",
        "apps/unified_verification/src/main.rs",
        "docs/README.md",
    ]);
    assert_eq!(
        mixed,
        ScopedChangeFlags {
            docs_only: false,
            rust_changed: true,
            wasm_changed: true,
            bindings_changed: false,
            installer_changed: false,
            papers_changed: true,
        },
        "mixed Rust + docs paths must keep docs_only=false and rust+wasm=true"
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
