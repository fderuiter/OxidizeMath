use crate::ci_matrix::{ScopedChangeFlags, evaluate_changed_paths};
use crate::staged::parse_workspace_members;
use std::collections::{BTreeSet, VecDeque};
use std::fs;
use std::path::Path;
use workspace_manifest::discover_gui_crates_std;

const BINDINGS_MEMBERS: &[&str] = &[
    "crates/04_bindings/oxidize_ffi",
    "crates/04_bindings/oxidize_py",
];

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
        wasm_count += 1;
        assert!(
            flags.wasm_changed,
            "workspace member {member} must set wasm_changed to match workspace-wide wasm32 Clippy"
        );
    }
    assert_eq!(
        wasm_count,
        members.len(),
        "expected all workspace members to trigger wasm_changed"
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
        true,
        true,
        false,
        false,
    ),
    (
        "crates/04_bindings/oxidize_py/src/lib.rs",
        false,
        true,
        true,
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
        true,
        false,
        false,
        true,
    ),
    (
        "apps/xtask/src/papers.rs",
        false,
        true,
        true,
        false,
        false,
        true,
    ),
    (
        "apps/xtask/src/overview.rs",
        false,
        true,
        true,
        false,
        false,
        false,
    ),
    (
        "apps/ci_verification/src/workflow_linter.rs",
        false,
        true,
        true,
        false,
        false,
        false,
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
        true,
        false,
        false,
        true,
    ),
    (
        "apps/unified_verification/src/report/certificate.rs",
        false,
        true,
        true,
        false,
        false,
        true,
    ),
    (
        "apps/unified_verification/src/doc_audit/static_gates.rs",
        false,
        true,
        true,
        false,
        false,
        false,
    ),
    (
        "crates/04_bindings/markdown_tests/build.rs",
        false,
        true,
        true,
        false,
        false,
        false,
    ),
    (
        ".github/actions/setup-playwright/action.yml",
        false,
        true,
        true,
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
    (
        ".github/actions/ci-binary-cache/action.yml",
        false,
        true,
        true,
        false,
        false,
        false,
    ),
    (
        ".github/actions/ci-binary-cache/checksums.sha256",
        false,
        true,
        true,
        false,
        false,
        false,
    ),
    ("biome.json", false, true, true, false, false, false),
    (
        "scripts/ci/lint_wasm_sdk_js.sh",
        false,
        true,
        true,
        false,
        false,
        true,
    ),
    (
        "scripts/ci/install_pinned_binary.sh",
        false,
        true,
        true,
        false,
        false,
        true,
    ),
    (
        "scripts/ci/install_brotli_cli.sh",
        false,
        true,
        true,
        false,
        false,
        true,
    ),
    (
        "scripts/ci/brotli_cli.py",
        false,
        true,
        true,
        false,
        false,
        true,
    ),
    (
        "scripts/ci/pip_install_locked.sh",
        false,
        true,
        true,
        true,
        false,
        true,
    ),
    (
        "scripts/ci/requirements-brotli.txt",
        false,
        true,
        true,
        false,
        false,
        true,
    ),
    (
        "scripts/ci/requirements-playwright.txt",
        false,
        true,
        true,
        false,
        false,
        true,
    ),
    (
        "scripts/ci/requirements-wheel.txt",
        false,
        true,
        false,
        true,
        false,
        true,
    ),
    (
        "scripts/ci/requirements-lint.txt",
        false,
        true,
        false,
        true,
        false,
        true,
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

const EXCLUDED_SHARED_CI_SCRIPTS: &[&str] = &["scripts/ci/prune_cargo_target.sh"];

fn collect_workflow_tooling_refs(ws_root: &Path, workflow_rel: &str) -> BTreeSet<String> {
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::from([workflow_rel.to_string()]);
    let mut refs = BTreeSet::new();
    while let Some(rel) = queue.pop_front() {
        if !visited.insert(rel.clone()) {
            continue;
        }
        let body = fs::read_to_string(ws_root.join(&rel))
            .unwrap_or_else(|e| panic!("failed to read {rel}: {e}"));
        for raw in body.split(|c: char| {
            c.is_whitespace() || matches!(c, '\'' | '"' | ',' | '(' | ')' | '{' | '}' | '[' | ']')
        }) {
            let token = raw.trim_end_matches(['.', ':', ';']);
            if token == "biome" || token == "biome.json" {
                refs.insert("biome.json".to_string());
                continue;
            }
            let norm = token.strip_prefix("./").unwrap_or(token);
            if norm.starts_with("scripts/ci/") && !EXCLUDED_SHARED_CI_SCRIPTS.contains(&norm) {
                refs.insert(norm.to_string());
            } else if let Some(rest) = norm.strip_prefix(".github/actions/") {
                let target = if rest.contains('/') {
                    norm.to_string()
                } else {
                    format!("{norm}/action.yml")
                };
                if target.ends_with("/action.yml") {
                    queue.push_back(target.clone());
                }
                refs.insert(target);
            }
        }
    }
    refs
}

#[test]
fn test_wasm_and_bindings_workflow_tooling_parity() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let wasm_refs = collect_workflow_tooling_refs(&ws_root, ".github/workflows/ci-wasm.yml");
    assert!(
        wasm_refs.contains(".github/actions/ci-binary-cache/checksums.sha256")
            && wasm_refs.contains("scripts/ci/pip_install_locked.sh")
            && wasm_refs.contains("biome.json"),
        "expected ci-wasm.yml tooling refs to include binary cache, pip installer, and biome.json"
    );
    for path in &wasm_refs {
        assert!(
            evaluate_changed_paths(&[path.as_str()]).wasm_changed,
            "ci-wasm.yml tooling path {path} must trigger wasm_changed"
        );
    }

    let bindings_refs = collect_workflow_tooling_refs(&ws_root, ".github/workflows/bindings.yml");
    assert!(
        bindings_refs.contains("scripts/ci/pip_install_locked.sh")
            && bindings_refs.contains("scripts/ci/requirements-wheel.txt")
            && bindings_refs.contains("scripts/ci/requirements-lint.txt"),
        "expected bindings.yml tooling refs to include pip installer and requirements files"
    );
    for path in &bindings_refs {
        assert!(
            evaluate_changed_paths(&[path.as_str()]).bindings_changed,
            "bindings.yml tooling path {path} must trigger bindings_changed"
        );
    }
}
