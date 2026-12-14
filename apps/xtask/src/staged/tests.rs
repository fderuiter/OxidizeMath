use super::*;
use crate::gates::{HOST_CLIPPY_ARGS, WASM_CLIPPY_ARGS};
use std::fs;
use std::path::Path;

#[allow(clippy::too_many_arguments)]
fn make_crate(
    dir: &str,
    pkg: &str,
    edition: &str,
    has_lib: bool,
    has_bins: bool,
    is_web: bool,
    normal_deps: &[&str],
    dev_deps: &[&str],
) -> WorkspaceCrate {
    WorkspaceCrate {
        dir: dir.to_string(),
        package_name: pkg.to_string(),
        edition: edition.to_string(),
        has_lib,
        has_bins,
        is_web,
        is_proc_macro: false,
        normal_deps: normal_deps.iter().map(|s| (*s).to_string()).collect(),
        dev_deps: dev_deps.iter().map(|s| (*s).to_string()).collect(),
        metadata: workspace_manifest::OxidizeMetadata::default(),
    }
}

fn with_gui_role(mut krate: WorkspaceCrate, role: workspace_manifest::GuiRole) -> WorkspaceCrate {
    krate.metadata.gui_role = role;
    krate
}

pub(super) fn sample_crates() -> Vec<WorkspaceCrate> {
    use workspace_manifest::GuiRole;
    vec![
        make_crate(
            "crates/00_foundation/scientific_metadata",
            "scientific_metadata",
            "2024",
            true,
            false,
            true,
            &[],
            &[],
        ),
        make_crate(
            "crates/03_domains/domain_physics",
            "domain_physics",
            "2024",
            true,
            false,
            true,
            &["scientific_metadata"],
            &[],
        ),
        make_crate(
            "crates/04_bindings/egui_plot",
            "egui_plot",
            "2024",
            true,
            false,
            true,
            &[],
            &[],
        ),
        with_gui_role(
            make_crate(
                "apps/math_explorer_gui",
                "math_explorer_gui",
                "2021",
                false,
                true,
                true,
                &["domain_physics", "egui_plot"],
                &[],
            ),
            GuiRole::Shell,
        ),
        make_crate(
            "crates/04_bindings/markdown_tests",
            "markdown_tests",
            "2021",
            true,
            false,
            false,
            &[],
            &["domain_physics"],
        ),
        make_crate("apps/xtask", "xtask", "2024", false, true, false, &[], &[]),
    ]
}

#[test]
fn test_host_only_leaf_crate_skips_wasm_workflows_and_markdown() {
    let crates = sample_crates();
    let staged = vec!["apps/xtask/src/main.rs".to_string()];
    let plan = build_staged_plan(&staged, &staged, &crates);

    assert!(!plan.full_workspace);
    assert_eq!(
        plan.rustfmt_by_edition.get("2024"),
        Some(&vec!["apps/xtask/src/main.rs".to_string()])
    );
    assert!(!plan.run_workflows);
    assert!(!plan.scan_all_markdown);
    assert!(plan.markdown_files.is_empty());
    assert_eq!(plan.host_clippy_packages, vec!["xtask"]);
    assert!(plan.wasm_clippy_args.is_none());
}

#[test]
fn test_pre_commit_scopes_to_direct_crates_while_pre_push_expands_reverse_dependents() {
    let crates = sample_crates();
    let staged = vec!["crates/00_foundation/scientific_metadata/src/lib.rs".to_string()];

    // Pre-commit: only direct crate, no wasm32 Clippy unless GUI or wasm32 sources touched
    let pre_commit_plan = build_staged_plan(&staged, &staged, &crates);
    assert_eq!(
        pre_commit_plan.host_clippy_packages,
        vec!["scientific_metadata"]
    );
    assert!(
        pre_commit_plan.wasm_clippy_args.is_none(),
        "Portable library edits without wasm32 sources should defer wasm32 Clippy to pre-push"
    );

    // Pre-push: expands reverse dependents across host and wasm32 + runs full traceability
    let pre_push_plan = push::build_push_plan(&staged, &crates);
    assert_eq!(
        pre_push_plan.host_clippy_packages,
        vec![
            "scientific_metadata",
            "domain_physics",
            "math_explorer_gui",
            "markdown_tests",
        ]
    );
    let wasm = pre_push_plan
        .wasm_clippy_args
        .expect("pre-push must run wasm32 clippy across affected web crates");
    assert!(wasm.contains(&"scientific_metadata".to_string()));
    assert!(wasm.contains(&"domain_physics".to_string()));
    assert!(wasm.contains(&"math_explorer_gui".to_string()));
    assert!(!wasm.contains(&"markdown_tests".to_string()));
    assert!(wasm.contains(&"--lib".to_string()));
    assert!(wasm.contains(&"--bins".to_string()));
    assert!(wasm.contains(&"--tests".to_string()));
    assert!(pre_push_plan.run_full_traceability);
    assert_eq!(pre_push_plan.doctest_packages, vec!["scientific_metadata"]);
    assert_eq!(
        pre_push_plan.doctest_args,
        Some(vec![
            "test".to_string(),
            "--doc".to_string(),
            "-p".to_string(),
            "scientific_metadata".to_string(),
            "--all-features".to_string(),
        ])
    );

    // Binary-only apps/ edits must skip scoped library doctests
    let app_only = vec!["apps/xtask/src/main.rs".to_string()];
    let app_push = push::build_push_plan(&app_only, &crates);
    assert!(app_push.doctest_packages.is_empty());
    assert!(app_push.doctest_args.is_none());
}

#[test]
fn test_web_leaf_and_wasm32_source_target_flags() {
    let crates = sample_crates();

    let gui_only = vec!["apps/math_explorer_gui/src/main.rs".to_string()];
    let gui_plan = build_staged_plan(&gui_only, &gui_only, &crates);
    assert_eq!(
        gui_plan.rustfmt_by_edition.get("2021"),
        Some(&vec!["apps/math_explorer_gui/src/main.rs".to_string()])
    );
    assert_eq!(gui_plan.host_clippy_packages, vec!["math_explorer_gui"]);
    let gui_wasm = gui_plan
        .wasm_clippy_args
        .expect("gui should run wasm clippy in pre-commit");
    assert!(!gui_wasm.iter().any(|a| a == "--lib"));
    assert!(gui_wasm.iter().any(|a| a == "--bins"));
    assert!(gui_wasm.iter().any(|a| a == "--tests"));

    // Editing a wasm32-specific source path or content in a web library runs wasm32 Clippy on that direct crate
    let wasm_path_staged = vec!["crates/03_domains/domain_physics/src/wasm_bridge.rs".to_string()];
    let wasm_path_plan = build_staged_plan(&wasm_path_staged, &wasm_path_staged, &crates);
    assert_eq!(wasm_path_plan.host_clippy_packages, vec!["domain_physics"]);
    let lib_wasm = wasm_path_plan
        .wasm_clippy_args
        .expect("wasm32 source edit in web crate should run wasm32 clippy");
    assert!(lib_wasm.iter().any(|a| a == "--lib"));
    assert!(!lib_wasm.iter().any(|a| a == "--bins"));

    let tmp_dir = std::env::temp_dir().join(format!("xtask_wasm_src_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(tmp_dir.join("crates/03_domains/domain_physics/src")).unwrap();
    fs::write(
        tmp_dir.join("crates/03_domains/domain_physics/src/quantum.rs"),
        "#[cfg(target_arch = \"wasm32\")]\npub fn web_entry() {}\n",
    )
    .unwrap();
    let cfg_staged = vec!["crates/03_domains/domain_physics/src/quantum.rs".to_string()];
    let cfg_plan = build_staged_plan_in_dir(&cfg_staged, &cfg_staged, &crates, Some(&tmp_dir));
    assert!(cfg_plan.wasm_clippy_args.is_some());
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_plain_rs_edit_in_gui_framework_or_workbench_triggers_wasm_clippy() {
    use workspace_manifest::GuiRole;
    let mut crates = sample_crates();
    crates.push(with_gui_role(
        make_crate(
            "apps/gui_framework",
            "gui_framework",
            "2021",
            true,
            false,
            true,
            &[],
            &[],
        ),
        GuiRole::Framework,
    ));
    crates.push(with_gui_role(
        make_crate(
            "apps/gui_workbench_physics",
            "gui_workbench_physics",
            "2021",
            true,
            false,
            true,
            &["gui_framework"],
            &[],
        ),
        GuiRole::Workbench,
    ));
    for (staged_path, expected_pkg) in [
        ("apps/gui_framework/src/tabs/mod.rs", "gui_framework"),
        (
            "apps/gui_workbench_physics/src/tabs/physics/mod.rs",
            "gui_workbench_physics",
        ),
    ] {
        let staged = vec![staged_path.to_string()];
        let plan = build_staged_plan(&staged, &staged, &crates);
        assert_eq!(plan.host_clippy_packages, vec![expected_pkg]);
        let wasm = plan.wasm_clippy_args.unwrap_or_else(|| {
            panic!("{staged_path} must populate wasm_clippy_args without wasm32 keyword")
        });
        assert!(wasm.contains(&expected_pkg.to_string()));
        assert!(wasm.contains(&"--lib".to_string()));
        assert!(wasm.contains(&"--tests".to_string()));
    }
}

#[test]
fn test_parse_pre_push_stdin_lines() {
    let raw = "refs/heads/feat abc123 refs/heads/feat def456\nrefs/heads/del 0000000000000000000000000000000000000000 refs/heads/del 111111\n";
    let parsed = push::parse_pre_push_stdin(raw);
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].local_oid, "abc123");
    assert_eq!(parsed[0].remote_oid, "def456");
}

#[test]
fn test_workflow_triggers_and_deleted_file_markdown_escalation() {
    let crates = sample_crates();
    let staged = vec![
        ".github/workflows/ci.yml".to_string(),
        "README.md".to_string(),
        "crates/03_domains/domain_physics/README.md".to_string(),
    ];
    let plan = build_staged_plan(&staged, &staged, &crates);

    assert!(plan.rustfmt_by_edition.is_empty());
    assert!(plan.run_workflows);
    assert!(!plan.scan_all_markdown);
    assert_eq!(
        plan.markdown_files,
        vec![
            PathBuf::from("README.md"),
            PathBuf::from("crates/03_domains/domain_physics/README.md"),
        ]
    );
    assert!(plan.host_clippy_packages.is_empty());
    assert!(plan.host_clippy_args.is_none());
    assert!(plan.wasm_clippy_args.is_none());

    let deleted_staged = vec!["docs/removed_guide.md".to_string(), "README.md".to_string()];
    let existing = vec!["README.md".to_string()];
    let del_plan = build_staged_plan(&deleted_staged, &existing, &crates);
    assert!(
        del_plan.scan_all_markdown,
        "Deleted or renamed files must escalate to full-repository markdown link scanning"
    );
}

#[test]
fn test_root_config_edits_escalate_to_full_workspace_checks() {
    let crates = sample_crates();
    for root_cfg in [
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        ".clippy.toml",
        ".rustfmt.toml",
        ".cargo/config.toml",
        "verification_whitelist.toml",
        "verification_trust.json",
    ] {
        let staged = vec![root_cfg.to_string()];
        let plan = build_staged_plan(&staged, &staged, &crates);
        assert!(plan.full_workspace, "{root_cfg} must escalate workspace");
        assert!(plan.run_workflows, "{root_cfg} must run workflow checks");
        assert!(plan.scan_all_markdown, "{root_cfg} must scan all markdown");
        assert_eq!(plan.host_clippy_packages.len(), crates.len());
        assert_eq!(
            plan.host_clippy_args.as_deref(),
            Some(
                HOST_CLIPPY_ARGS
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect::<Vec<_>>()
                    .as_slice()
            )
        );
        assert_eq!(
            plan.wasm_clippy_args.as_deref(),
            Some(
                WASM_CLIPPY_ARGS
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect::<Vec<_>>()
                    .as_slice()
            )
        );
    }
}

#[test]
fn test_load_real_workspace_discovers_all_web_and_host_crates() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root_toml = std::fs::read_to_string(ws_root.join("Cargo.toml")).unwrap();
    let expected_count = crate::staged::parse_workspace_members(&root_toml).len();
    let crates = load_workspace_crates(&ws_root);
    assert_eq!(crates.len(), expected_count);

    let closure = workspace_manifest::compute_web_package_set(&crates);
    let mut expected_web: Vec<&str> = crates
        .iter()
        .filter(|c| closure.contains(&c.package_name) && c.metadata.wasm_target != Some(false))
        .map(|c| c.package_name.as_str())
        .collect();
    expected_web.sort_unstable();

    let mut web_names: Vec<&str> = crates
        .iter()
        .filter(|c| c.is_web)
        .map(|c| c.package_name.as_str())
        .collect();
    web_names.sort_unstable();
    assert_eq!(web_names, expected_web);
    assert!(web_names.contains(&"math_explorer_gui"));
    assert!(web_names.contains(&"oxidize_wasm"));

    for krate in &crates {
        if matches!(
            krate.metadata.facade_role,
            workspace_manifest::FacadeRole::Domain
                | workspace_manifest::FacadeRole::Engine
                | workspace_manifest::FacadeRole::Facade
        ) && krate.metadata.wasm_target != Some(false)
        {
            assert!(
                krate.is_web,
                "Expected facade-participating crate `{}` to be web-reachable",
                krate.package_name
            );
        }
        if krate.metadata.facade_role == workspace_manifest::FacadeRole::CompatFacade {
            assert_eq!(krate.metadata.wasm_target, Some(true));
        }
        if krate.metadata.wasm_target == Some(false) || krate.is_proc_macro {
            assert!(
                !krate.is_web,
                "Host-only / proc-macro crate `{}` must not be marked is_web",
                krate.package_name
            );
        }
    }
}

#[test]
fn test_scoped_config_edits_expand_only_affected_crate_and_reverse_dependents() {
    let crates = sample_crates();
    let wl_head = "[doc_verification.min_src_doctests]\n\"domain_physics\" = 54\n[verify_suite]\nmin_total_assertion_density = 0.65\n[security]\nmax_cvss = 4.0\n[entropy_guard]\nscan_paths = [\"crates\"]\n";
    let tr_head = "[links]\n[semver_lock]\ncertified_baseline_version = \"0.5.0\"\n[modules]\n";
    let tr_add = "[links]\nphysics = \"spec:domain_physics_v1\"\n[semver_lock]\ncertified_baseline_version = \"0.5.0\"\n[modules]\nphysics = \"Validated\"\n";

    let wl_scope =
        workspace_manifest::classify_whitelist_diff(wl_head, &wl_head.replace("54", "55"), &crates);
    let tr_scope = workspace_manifest::classify_traceability_diff(tr_head, tr_add, &crates);
    for (file, scope) in [
        ("verification_whitelist.toml", wl_scope),
        ("traceability.toml", tr_scope),
    ] {
        let workspace_manifest::ConfigDiffScope::Scoped(pkgs) = scope else {
            panic!("Expected Scoped for {file}");
        };
        let staged = vec![file.to_string()];
        let plan =
            build_staged_plan_with_config_scope(&staged, &staged, &crates, None, false, &pkgs);
        assert!(!plan.full_workspace);
        for expected in ["domain_physics", "math_explorer_gui", "markdown_tests"] {
            assert!(plan.host_clippy_packages.iter().any(|p| p == expected));
        }
        for excluded in ["xtask", "egui_plot"] {
            assert!(!plan.host_clippy_packages.iter().any(|p| p == excluded));
        }
    }

    for global_wl in [
        wl_head.replace("0.65", "0.70"),
        wl_head.replace("4.0", "5.0"),
        wl_head.replace("\"crates\"", "\"crates\", \"apps\""),
    ] {
        assert!(
            workspace_manifest::classify_whitelist_diff(wl_head, &global_wl, &crates)
                .is_full_workspace()
        );
    }
    assert!(
        workspace_manifest::classify_traceability_diff(
            tr_head,
            &tr_head.replace("0.5.0", "0.6.0"),
            &crates,
        )
        .is_full_workspace()
    );
}

#[test]
fn test_load_real_workspace_scientific_metadata_reverse_dependents() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let crates = load_workspace_crates(&ws_root);
    let meta_staged = vec!["crates/00_foundation/scientific_metadata/src/lib.rs".to_string()];
    let meta_commit = build_staged_plan(&meta_staged, &meta_staged, &crates);
    assert_eq!(
        meta_commit.host_clippy_packages,
        vec!["scientific_metadata"]
    );

    let meta_push = push::build_push_plan(&meta_staged, &crates);
    for dep in [
        "verified_engine",
        "oxidizemath",
        "math_explorer",
        "math_explorer_gui",
    ] {
        assert!(meta_push.host_clippy_packages.iter().any(|p| p == dep));
    }
}

#[test]
fn test_per_crate_verification_debt_scopes_to_crate_and_reverse_dependents() {
    let crates = sample_crates();
    let staged = vec!["crates/03_domains/domain_physics/verification_debt.toml".to_string()];
    let (full, scoped) =
        classify_staged_root_configs(Path::new("."), Path::new("."), &staged, &crates);
    assert!(!full);
    assert!(scoped.contains("domain_physics"));
    let plan = build_staged_plan_with_config_scope(&staged, &staged, &crates, None, full, &scoped);
    assert!(!plan.full_workspace);
    for expected in ["domain_physics", "math_explorer_gui", "markdown_tests"] {
        assert!(plan.host_clippy_packages.iter().any(|p| p == expected));
    }
    assert!(!plan.host_clippy_packages.iter().any(|p| p == "xtask"));
}
