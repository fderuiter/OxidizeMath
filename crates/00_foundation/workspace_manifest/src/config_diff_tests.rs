use super::*;
use crate::metadata::{FacadeRole, OxidizeMetadata, TierKind};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(not(target_arch = "wasm32"))]
static GIT_TEST_NONCE: AtomicUsize = AtomicUsize::new(0);

fn sample_crates() -> Vec<WorkspaceCrate> {
    vec![
        WorkspaceCrate {
            dir: "crates/03_domains/domain_economics".to_string(),
            package_name: "domain_economics".to_string(),
            edition: "2024".to_string(),
            has_lib: true,
            has_bins: false,
            is_proc_macro: false,
            is_web: true,
            metadata: OxidizeMetadata {
                tier: Some(TierKind::Domains03),
                facade_role: FacadeRole::Domain,
                facade_module: Some("economics".to_string()),
                ..OxidizeMetadata::default()
            },
            normal_deps: Vec::new(),
            dev_deps: Vec::new(),
        },
        WorkspaceCrate {
            dir: "crates/02_engines/engine_opt".to_string(),
            package_name: "engine_opt".to_string(),
            edition: "2024".to_string(),
            has_lib: true,
            has_bins: false,
            is_proc_macro: false,
            is_web: true,
            metadata: OxidizeMetadata {
                tier: Some(TierKind::Engines02),
                facade_role: FacadeRole::Engine,
                ..OxidizeMetadata::default()
            },
            normal_deps: Vec::new(),
            dev_deps: Vec::new(),
        },
    ]
}

#[test]
fn whitelist_min_src_doctests_and_debt_edits_are_crate_scoped() {
    let crates = sample_crates();
    let head = "\
[doc_verification.min_src_doctests]
\"domain_economics\" = 8
\"engine_opt\" = 3

[verification_debt]
max_total_opt_outs = 10

[verify_suite]
min_total_assertion_density = 0.65
";
    let doctest_bump = "\
[doc_verification.min_src_doctests]
\"domain_economics\" = 9
\"engine_opt\" = 3

[verification_debt]
max_total_opt_outs = 10

[verify_suite]
min_total_assertion_density = 0.65
";
    assert_eq!(
        classify_whitelist_diff(head, doctest_bump, &crates),
        ConfigDiffScope::Scoped(BTreeSet::from(["domain_economics".to_string()]))
    );

    let debt_only = "\
[doc_verification.min_src_doctests]
\"domain_economics\" = 8
\"engine_opt\" = 3

[verification_debt]
max_total_opt_outs = 9

[verify_suite]
min_total_assertion_density = 0.65
";
    assert_eq!(
        classify_whitelist_diff(head, debt_only, &crates),
        ConfigDiffScope::Scoped(BTreeSet::new())
    );
}

const SAMPLE_RATCHET_HEAD: &str = "\
[verification_debt.crate_alloc_ok_caps]
\"domain_economics\" = 4

[missing_docs.files]
\"engine_opt:src/lib.rs\" = 2

[cohesion.impl_shard_caps]
\"domain_economics:Solver\" = 5

[cohesion.unguarded_path_caps]
\"crates/02_engines/engine_opt/src/lib.rs\" = 1

[doc_verification.approved_ignore_fences]
\"engine_opt:src/lib.rs\" = 1

[[index_guard.exemptions]]
file = \"crates/03_domains/domain_economics/src/lib.rs\"
function = \"transpose\"
reason = \"matrix transpose\"
";

#[test]
fn whitelist_ratchet_tables_resolve_exact_packages() {
    let crates = sample_crates();
    let head = SAMPLE_RATCHET_HEAD;
    assert_eq!(
        classify_whitelist_diff(head, &head.replace("= 4", "= 3"), &crates),
        ConfigDiffScope::Scoped(BTreeSet::from(["domain_economics".to_string()]))
    );
    assert_eq!(
        classify_whitelist_diff(head, &head.replace("= 2", "= 1"), &crates),
        ConfigDiffScope::Scoped(BTreeSet::from(["engine_opt".to_string()]))
    );
    assert_eq!(
        classify_whitelist_diff(head, &head.replace("= 5", "= 4"), &crates),
        ConfigDiffScope::Scoped(BTreeSet::from(["domain_economics".to_string()]))
    );
    assert_eq!(
        classify_whitelist_diff(
            head,
            &head.replace(
                "\"crates/02_engines/engine_opt/src/lib.rs\" = 1",
                "\"crates/02_engines/engine_opt/src/lib.rs\" = 2"
            ),
            &crates,
        ),
        ConfigDiffScope::Scoped(BTreeSet::from(["engine_opt".to_string()]))
    );
    assert_eq!(
        classify_whitelist_diff(
            head,
            &head.replace(
                "\"engine_opt:src/lib.rs\" = 1",
                "\"engine_opt:src/lib.rs\" = 2"
            ),
            &crates,
        ),
        ConfigDiffScope::Scoped(BTreeSet::from(["engine_opt".to_string()]))
    );
    let added_exemption = format!(
        "{head}\n[[index_guard.exemptions]]\nfile = \"crates/02_engines/engine_opt/src/solver.rs\"\nfunction = \"pack\"\nreason = \"column-major\"\n"
    );
    assert_eq!(
        classify_whitelist_diff(head, &added_exemption, &crates),
        ConfigDiffScope::Scoped(BTreeSet::from(["engine_opt".to_string()]))
    );
}

#[test]
fn whitelist_ratchet_tables_fail_closed_on_unknown_entries() {
    let crates = sample_crates();
    let head = SAMPLE_RATCHET_HEAD;
    for bad in [
        format!("{head}\n[verification_debt.crate_alloc_ok_caps]\n\"ghost_pkg\" = 1\n"),
        format!("{head}\n[missing_docs.files]\n\"ghost_pkg:src/lib.rs\" = 1\n"),
        format!("{head}\n[cohesion.impl_shard_caps]\n\"ghost_pkg:Foo\" = 1\n"),
        format!("{head}\n[cohesion.unguarded_path_caps]\n\"crates/unknown/src/lib.rs\" = 1\n"),
        format!("{head}\n[doc_verification.approved_ignore_fences]\n\"docs/guide.md\" = 1\n"),
        format!(
            "{head}\n[[index_guard.exemptions]]\nfile = \"crates/unknown/src/lib.rs\"\nfunction = \"f\"\n"
        ),
        format!("{head}\n[[index_guard.exemptions]]\nfunction = \"missing_file\"\n"),
    ] {
        assert_eq!(
            classify_whitelist_diff(head, &bad, &crates),
            ConfigDiffScope::FullWorkspace,
            "expected FullWorkspace for:\n{bad}"
        );
    }
}

#[test]
fn whitelist_global_policy_and_unknown_sections_fail_closed() {
    let crates = sample_crates();
    let head = "\
[verify_suite]
min_total_assertion_density = 0.65

[security]
max_cvss = 4.0

[entropy_guard]
scan_paths = [\"crates\"]
";
    assert_eq!(
        classify_whitelist_diff(head, &head.replace("0.65", "0.70"), &crates),
        ConfigDiffScope::FullWorkspace
    );
    assert_eq!(
        classify_whitelist_diff(head, &head.replace("4.0", "5.0"), &crates),
        ConfigDiffScope::FullWorkspace
    );
    assert_eq!(
        classify_whitelist_diff(
            head,
            &head.replace("\"crates\"", "\"crates\", \"apps\""),
            &crates,
        ),
        ConfigDiffScope::FullWorkspace
    );
    assert_eq!(
        classify_whitelist_diff(
            head,
            &format!("{head}\n[unknown_policy]\nfoo = 1\n"),
            &crates
        ),
        ConfigDiffScope::FullWorkspace
    );
    assert_eq!(
        classify_whitelist_diff(
            head,
            &format!("{head}\n[doc_verification.min_src_doctests]\n\"nonexistent_pkg\" = 1\n"),
            &crates,
        ),
        ConfigDiffScope::FullWorkspace
    );
    assert_eq!(
        classify_whitelist_diff(head, head, &crates),
        ConfigDiffScope::Noop
    );
}

#[test]
fn traceability_additive_links_and_modules_scope_to_owning_crate() {
    let crates = sample_crates();
    let head = "\
[links]
engine_opt = \"spec:engine_opt_v1\"

[semver_lock]
certified_baseline_version = \"0.5.0\"

[modules]
engine_opt = \"Validated\"
";
    let additive = "\
[links]
economics = \"spec:domain_economics_v1\"
engine_opt = \"spec:engine_opt_v1\"

[semver_lock]
certified_baseline_version = \"0.5.0\"

[modules]
economics = \"Validated\"
engine_opt = \"Validated\"
";
    assert_eq!(
        classify_traceability_diff(head, additive, &crates),
        ConfigDiffScope::Scoped(BTreeSet::from(["domain_economics".to_string()]))
    );
}

#[test]
fn traceability_modifications_removals_semver_lock_and_unknown_keys_escalate() {
    let crates = sample_crates();
    let head = "\
[links]
engine_opt = \"spec:engine_opt_v1\"

[semver_lock]
certified_baseline_version = \"0.5.0\"

[modules]
engine_opt = \"Validated\"
";
    assert_eq!(
        classify_traceability_diff(head, &head.replace("0.5.0", "0.6.0"), &crates),
        ConfigDiffScope::FullWorkspace
    );
    assert_eq!(
        classify_traceability_diff(head, &head.replace("Validated", "Certified"), &crates),
        ConfigDiffScope::FullWorkspace
    );
    assert_eq!(
        classify_traceability_diff(
            head,
            &head.replace("engine_opt = \"spec:engine_opt_v1\"\n", ""),
            &crates,
        ),
        ConfigDiffScope::FullWorkspace
    );
    assert_eq!(
        classify_traceability_diff(
            head,
            &format!("{head}unknown_orphan_module = \"Validated\"\n"),
            &crates,
        ),
        ConfigDiffScope::FullWorkspace
    );
    assert_eq!(
        classify_traceability_diff(
            head,
            &format!("{head}\n[extra_section]\nfoo = \"bar\"\n"),
            &crates,
        ),
        ConfigDiffScope::FullWorkspace
    );
    assert_eq!(
        classify_traceability_diff(head, head, &crates),
        ConfigDiffScope::Noop
    );
}

#[test]
fn staged_config_diff_fails_closed_on_injected_git_failure() {
    let crates = sample_crates();
    let staged_wl = "[verification_debt]\nmax_total_opt_outs = 1\n";

    let head_failed = classify_staged_config_diff_with(
        "verification_whitelist.toml",
        &crates,
        |_| None,
        |_| Some(staged_wl.to_string()),
    );
    let staged_failed = classify_staged_config_diff_with(
        "verification_whitelist.toml",
        &crates,
        |_| Some(staged_wl.to_string()),
        |_| None,
    );
    let unknown_scope = classify_staged_config_diff_with(
        "Cargo.toml",
        &crates,
        |_| Some(String::new()),
        |_| Some(String::new()),
    );
    let missing_traceability =
        classify_staged_config_diff_with("traceability.toml", &crates, |_| None, |_| None);

    assert_eq!(head_failed, ConfigDiffScope::FullWorkspace);
    assert_eq!(staged_failed, ConfigDiffScope::FullWorkspace);
    assert_eq!(unknown_scope, ConfigDiffScope::FullWorkspace);
    assert_eq!(missing_traceability, ConfigDiffScope::FullWorkspace);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn staged_config_diff_fails_closed_when_git_show_fails() {
    let id = GIT_TEST_NONCE.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "workspace_manifest_no_git_{}_{}",
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("verification_whitelist.toml"),
        "[verification_debt]\nmax_total_opt_outs = 1\n",
    )
    .unwrap();

    let crates = sample_crates();
    let scope = classify_staged_config_diff(&dir, &dir, "verification_whitelist.toml", &crates);
    let unknown_scope = classify_staged_config_diff(&dir, &dir, "Cargo.toml", &crates);
    let missing_scope = classify_staged_config_diff(&dir, &dir, "traceability.toml", &crates);
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(scope, ConfigDiffScope::FullWorkspace);
    assert_eq!(unknown_scope, ConfigDiffScope::FullWorkspace);
    assert_eq!(missing_scope, ConfigDiffScope::FullWorkspace);
}
