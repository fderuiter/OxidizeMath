use super::*;
use std::collections::BTreeSet;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;

const GOLDEN_MANIFEST: &str = r#"
[package]
name = "domain_demo"
edition = "2024"

[package.metadata.oxidize]
tier = "03_domains"
release_role = "release"
facade_role = "domain"
facade_module = "demo"
traceability = true
math_contract = true
maturity = "Certified"
wasm_target = true
theory_verified = true
security_required = true

[dependencies]
oxidize_core = { path = "../../01_pure/oxidize_core" }
"#;

#[cfg(not(target_arch = "wasm32"))]
fn unique_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("workspace_manifest_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn parses_extended_oxidize_metadata_fields() {
    let meta = parse_oxidize_metadata_std(GOLDEN_MANIFEST);
    assert_eq!(meta.tier, Some(TierKind::Domains03));
    assert_eq!(meta.release_role, Some(ReleaseRole::Release));
    assert_eq!(meta.facade_role, FacadeRole::Domain);
    assert_eq!(meta.facade_module.as_deref(), Some("demo"));
    assert_eq!(meta.traceability, Some(true));
    assert_eq!(meta.math_contract, Some(true));
    assert_eq!(meta.maturity, Some(MaturityLevel::Certified));
    assert_eq!(meta.wasm_target, Some(true));
    assert_eq!(meta.theory_verified, Some(true));
    assert_eq!(meta.security_required, Some(true));
}

#[test]
fn root_escalation_includes_traceability_and_proofs() {
    for path in [
        "Cargo.toml",
        "Cargo.lock",
        "traceability.toml",
        "verification_whitelist.toml",
        "verification_trust.json",
        "rust-toolchain.toml",
        ".cargo/config.toml",
        "proofs/OxidizeMath/IntervalSoundness.lean",
    ] {
        assert!(
            is_root_escalation_path(path),
            "expected root escalation for {path}"
        );
    }
    assert!(!is_root_escalation_path(
        "crates/03_domains/domain_ai/src/lib.rs"
    ));
    assert!(!is_root_escalation_path("docs/README.md"));
}

#[test]
fn builds_wasm_cargo_test_invocations_for_lib_and_bin_specs() {
    let specs = vec![
        WasmCrateSpec {
            member_path: "crates/lib_ok".into(),
            package_name: "lib_ok".into(),
            target_kind: WasmTestTargetKind::Lib,
        },
        WasmCrateSpec {
            member_path: "apps/bin_ok".into(),
            package_name: "bin_ok".into(),
            target_kind: WasmTestTargetKind::Bin,
        },
    ];
    let invocations = build_wasm_cargo_test_invocations(&specs);
    assert_eq!(invocations.len(), 2);
    assert_eq!(
        invocations[0],
        vec![
            "test",
            "--target",
            "wasm32-unknown-unknown",
            "-p",
            "lib_ok",
            "--lib",
            "--all-features",
        ]
    );
    assert_eq!(
        invocations[1],
        vec![
            "test",
            "--target",
            "wasm32-unknown-unknown",
            "-p",
            "bin_ok",
            "--bins",
            "--all-features",
        ]
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn discovers_wasm_crates_from_metadata_and_excludes_host_only() {
    let root = unique_temp_dir("wasm_meta");
    fs::write(
        root.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/lib_ok\", \"apps/host_tool\"]\n[workspace.package]\nversion = \"0.4.0\"\n",
    )
    .unwrap();
    fs::create_dir_all(root.join("crates/lib_ok/src")).unwrap();
    fs::write(
        root.join("crates/lib_ok/Cargo.toml"),
        "[package]\nname = \"lib_ok\"\n[package.metadata.oxidize]\nwasm_target = true\n",
    )
    .unwrap();
    fs::write(root.join("crates/lib_ok/src/lib.rs"), "pub fn f() {}\n").unwrap();

    fs::create_dir_all(root.join("apps/host_tool/src")).unwrap();
    fs::write(
        root.join("apps/host_tool/Cargo.toml"),
        "[package]\nname = \"host_tool\"\n[package.metadata.oxidize]\nwasm_target = false\n",
    )
    .unwrap();
    fs::write(root.join("apps/host_tool/src/main.rs"), "fn main() {}\n").unwrap();

    let specs = discover_wasm_crates(&root).expect("discover wasm crates");
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].package_name, "lib_ok");
    assert_eq!(specs[0].target_kind, WasmTestTargetKind::Lib);
    let invocations = build_wasm_cargo_test_invocations(&specs);
    assert_eq!(invocations.len(), 1);
    assert!(invocations[0].contains(&"lib_ok".to_string()));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn parses_deps_and_computes_reverse_dependents() {
    let known = BTreeSet::from(["alpha".to_string(), "beta".to_string(), "gamma".to_string()]);
    let (normal, dev) = parse_workspace_deps(
        "[dependencies]\nalpha = { path = \"../alpha\" }\n[dev-dependencies]\ngamma = { path = \"../gamma\" }\n",
        "beta",
        &known,
    );
    assert_eq!(normal, vec!["alpha".to_string()]);
    assert_eq!(dev, vec!["gamma".to_string()]);

    let crates = vec![
        WorkspaceCrate {
            dir: "crates/alpha".into(),
            package_name: "alpha".into(),
            edition: "2024".into(),
            has_lib: true,
            has_bins: false,
            is_proc_macro: false,
            is_web: true,
            metadata: OxidizeMetadata::default(),
            normal_deps: vec![],
            dev_deps: vec![],
        },
        WorkspaceCrate {
            dir: "crates/beta".into(),
            package_name: "beta".into(),
            edition: "2024".into(),
            has_lib: true,
            has_bins: false,
            is_proc_macro: false,
            is_web: true,
            metadata: OxidizeMetadata::default(),
            normal_deps: vec!["alpha".into()],
            dev_deps: vec![],
        },
        WorkspaceCrate {
            dir: "crates/gamma".into(),
            package_name: "gamma".into(),
            edition: "2024".into(),
            has_lib: true,
            has_bins: false,
            is_proc_macro: false,
            is_web: false,
            metadata: OxidizeMetadata::default(),
            normal_deps: vec![],
            dev_deps: vec!["beta".into()],
        },
    ];
    let rev = expand_reverse_dependents(&[&crates[0]], &crates);
    let names: Vec<&str> = rev.iter().map(|c| c.package_name.as_str()).collect();
    assert_eq!(names, vec!["alpha", "beta", "gamma"]);
    let closure = compute_dep_closure(&crates, &["beta"], false);
    assert!(closure.contains("alpha") && closure.contains("beta") && !closure.contains("gamma"));
}

#[test]
fn validates_toml_bracket_balance_and_version_parsing() {
    assert!(validate_toml_bracket_balance("[workspace]\nmembers = [\"a\"]\n").is_ok());
    assert!(validate_toml_bracket_balance("[workspace]\nmembers = [\"a\"\n").is_err());
    assert_eq!(
        parse_workspace_version_std("[workspace.package]\nversion = \"0.4.0\"\n").as_deref(),
        Some("0.4.0")
    );
}

#[test]
fn parses_gui_role_and_multiline_feature_keys() {
    let manifest = r#"
[package]
name = "gui_demo"

[package.metadata.oxidize]
tier = "apps"
gui_role = "workbench"

[features]
default = [
    "climate",
]
climate = ["oxidizemath/climate"] # inline comment
"pure_math" = [
    "gui_framework/pure_math",
]
"#;
    let meta = parse_oxidize_metadata_std(manifest);
    assert_eq!(meta.gui_role, GuiRole::Workbench);
    assert!(meta.gui_role.is_gui());
    assert!(!GuiRole::None.is_gui());
    assert_eq!(GuiRole::Shell.as_str(), "shell");
    assert_eq!(GuiRole::Framework.as_str(), "framework");
    assert_eq!(GuiRole::parse_str("invalid"), None);

    let keys = parse_feature_keys_std(manifest);
    assert_eq!(keys, vec!["default", "climate", "pure_math"]);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn discovers_all_eight_workspace_gui_crates_with_accurate_features() {
    let ws_root = find_workspace_root(std::path::Path::new(env!("CARGO_MANIFEST_DIR")))
        .expect("locate workspace root");
    let gui_crates = discover_gui_crates_std(&ws_root).expect("discover gui crates");
    assert_eq!(gui_crates.len(), 8, "expected 8 GUI crates: {gui_crates:?}");

    let shell = find_gui_crate_by_role_std(&ws_root, GuiRole::Shell)
        .expect("find shell")
        .expect("math_explorer_gui shell");
    assert_eq!(shell.package_name, "math_explorer_gui");
    assert!(shell.has_lib && shell.has_bins);
    assert!(shell.declares_feature("physics"));
    assert!(shell.declares_feature("climate"));

    let framework = find_gui_crate_by_role_std(&ws_root, GuiRole::Framework)
        .expect("find framework")
        .expect("gui_framework");
    assert_eq!(framework.package_name, "gui_framework");
    assert!(framework.has_lib && !framework.has_bins);
    assert!(!framework.declares_feature("physics"));
    assert!(!framework.declares_feature("climate"));
    assert!(framework.declares_feature("test-support"));

    let climate = gui_crates
        .iter()
        .find(|c| c.package_name == "gui_workbench_climate")
        .expect("gui_workbench_climate");
    assert_eq!(climate.role, GuiRole::Workbench);
    assert_eq!(climate.features, vec!["climate", "pure_math"]);
    assert!(!climate.declares_feature("physics"));
    assert_eq!(
        climate.matching_features(&["physics".to_string(), "climate".to_string()]),
        vec!["climate"]
    );

    let physics = gui_crates
        .iter()
        .find(|c| c.package_name == "gui_workbench_physics")
        .expect("gui_workbench_physics");
    assert_eq!(physics.role, GuiRole::Workbench);
    assert!(physics.declares_feature("physics"));
    assert!(physics.declares_feature("climate"));
}

fn make_security_pkg(
    tier: Option<TierKind>,
    role: FacadeRole,
    maturity: Option<MaturityLevel>,
    security_required: Option<bool>,
) -> WorkspacePackageMeta {
    WorkspacePackageMeta {
        member_path: "crates/test".into(),
        package_name: "test_pkg".into(),
        metadata: OxidizeMetadata {
            tier,
            facade_role: role,
            maturity,
            security_required,
            ..OxidizeMetadata::default()
        },
        is_vendored_patch: false,
    }
}

#[test]
fn security_required_defaults_on_for_engine_and_domain_roles() {
    let engine_default = make_security_pkg(
        Some(TierKind::Engines02),
        FacadeRole::Engine,
        Some(MaturityLevel::Validated),
        None,
    );
    assert!(engine_default.is_security_required());
    assert!(engine_default.is_security_mandatory());

    let domain_default = make_security_pkg(
        Some(TierKind::Domains03),
        FacadeRole::Domain,
        Some(MaturityLevel::Certified),
        None,
    );
    assert!(domain_default.is_security_required());
    assert!(domain_default.is_security_mandatory());

    let foundation_default = make_security_pkg(
        Some(TierKind::Foundation00),
        FacadeRole::Foundation,
        Some(MaturityLevel::Certified),
        None,
    );
    assert!(!foundation_default.is_security_required());
    assert!(!foundation_default.is_security_mandatory());

    let foundation_opt_in = make_security_pkg(
        Some(TierKind::Foundation00),
        FacadeRole::Foundation,
        Some(MaturityLevel::Certified),
        Some(true),
    );
    assert!(foundation_opt_in.is_security_required());
    assert!(!foundation_opt_in.is_security_mandatory());
}

#[test]
fn security_mandatory_distinguishes_experimental_and_self_exempt_crates() {
    let experimental_engine = make_security_pkg(
        Some(TierKind::Engines02),
        FacadeRole::Engine,
        Some(MaturityLevel::Experimental),
        Some(false),
    );
    assert!(!experimental_engine.is_security_required());
    assert!(!experimental_engine.is_security_mandatory());

    let self_exempt = make_security_pkg(
        Some(TierKind::Domains03),
        FacadeRole::Domain,
        Some(MaturityLevel::Validated),
        Some(false),
    );
    assert!(!self_exempt.is_security_required());
    assert!(self_exempt.is_security_mandatory());

    let pure_domain = make_security_pkg(
        Some(TierKind::Pure01),
        FacadeRole::Domain,
        Some(MaturityLevel::Validated),
        None,
    );
    assert!(pure_domain.is_security_required());
    assert!(pure_domain.is_security_mandatory());
}
