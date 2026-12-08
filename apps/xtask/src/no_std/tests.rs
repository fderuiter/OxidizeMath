//! Unit tests for dynamic `#![no_std]` crate discovery, feature-leg graph rules,
//! unification-safe batching, CLI flags, and CI parity.

use super::discover::{
    BARE_METAL_TARGET, LeakPolicy, declares_no_std_attribute, discover_no_std_crates,
    feature_legs_for_crate,
};
use super::graph::{
    FeatureFingerprint, audit_normal_graph, find_feature_leaks, parse_feature_fingerprint,
    plan_unification_safe_batches, run_cargo_tree,
};
use super::parse_check_no_std_args;
use super::probe::parse_rmeta_artifacts;
use std::env;
use std::fs;
use std::path::Path;

fn workspace_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn discovers_all_workspace_no_std_crates_and_feature_capabilities() {
    let ws_root = workspace_root();
    let crates = discover_no_std_crates(&ws_root).expect("discover workspace #![no_std] crates");
    let names: std::collections::BTreeSet<&str> =
        crates.iter().map(|c| c.package_name.as_str()).collect();
    assert!(!names.is_empty(), "Expected at least one #![no_std] crate");

    let ws_crates = workspace_manifest::load_workspace_crates(&ws_root);
    let mut expected_no_std = std::collections::BTreeSet::new();
    for ws_crate in &ws_crates {
        let lib_rs = ws_root.join(&ws_crate.dir).join("src/lib.rs");
        let is_no_std_lib = !ws_crate.is_proc_macro
            && fs::read_to_string(&lib_rs)
                .map(|src| declares_no_std_attribute(&src))
                .unwrap_or(false);
        if is_no_std_lib {
            expected_no_std.insert(ws_crate.package_name.as_str());
        } else {
            assert!(
                !names.contains(ws_crate.package_name.as_str()),
                "Did not expect std/proc-macro/bin crate `{}` in #![no_std] set",
                ws_crate.package_name
            );
        }
        if ws_crate.metadata.facade_role == workspace_manifest::FacadeRole::Engine {
            assert!(
                names.contains(ws_crate.package_name.as_str()),
                "Expected engine crate `{}` to be discovered as #![no_std]",
                ws_crate.package_name
            );
        }
    }
    assert_eq!(names, expected_no_std);

    let rng = crates
        .iter()
        .find(|c| c.package_name == "math_rng")
        .unwrap();
    assert!(rng.has_alloc && rng.has_serde && rng.has_std && !rng.default_has_std);
    assert!(rng.default_is_empty && !rng.has_bins);

    let mc = crates
        .iter()
        .find(|c| c.package_name == "math_commons")
        .unwrap();
    assert!(mc.has_alloc && mc.has_serde && mc.has_std && mc.default_has_std);
    assert!(!mc.default_is_empty);

    let ve = crates
        .iter()
        .find(|c| c.package_name == "verified_engine")
        .unwrap();
    assert!(!ve.has_alloc && !ve.has_serde && ve.has_std && ve.default_has_std);
}

#[test]
fn dynamically_enrolls_new_no_std_crates_in_synthetic_workspace() {
    let temp = env::temp_dir().join(format!("xtask_no_std_synth_{}", std::process::id()));
    let _ = fs::remove_dir_all(&temp);

    fs::create_dir_all(temp.join("crates/00_foundation/new_kernel/src")).unwrap();
    fs::create_dir_all(temp.join("crates/01_pure/pure_std/src")).unwrap();
    fs::create_dir_all(temp.join("crates/00_foundation/macro_helper/src")).unwrap();

    fs::write(
        temp.join("Cargo.toml"),
        "[workspace]\nmembers = [\n  \"crates/00_foundation/new_kernel\",\n  \"crates/01_pure/pure_std\",\n  \"crates/00_foundation/macro_helper\",\n]\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/00_foundation/new_kernel/Cargo.toml"),
        "[package]\nname = \"new_kernel\"\nversion = \"0.1.0\"\n\n[features]\ndefault = []\nserde = [\n  \"dep:serde\",\n]\nstd = [\"serde?/std\"]\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/00_foundation/new_kernel/src/lib.rs"),
        "//! New bare-metal kernel.\n#![cfg_attr(not(feature = \"std\"), no_std)]\npub fn step(x: f64) -> f64 { x }\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/01_pure/pure_std/Cargo.toml"),
        "[package]\nname = \"pure_std\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/01_pure/pure_std/src/lib.rs"),
        "//! Mentions #![no_std] in a doc comment only.\npub fn host_only() {}\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/00_foundation/macro_helper/Cargo.toml"),
        "[package]\nname = \"macro_helper\"\nversion = \"0.1.0\"\n[lib]\nproc-macro = true\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/00_foundation/macro_helper/src/lib.rs"),
        "#![no_std]\n",
    )
    .unwrap();

    let discovered = discover_no_std_crates(&temp).expect("discover synthetic workspace");
    let _ = fs::remove_dir_all(&temp);

    assert_eq!(discovered.len(), 1);
    assert_eq!(discovered[0].package_name, "new_kernel");
    assert!(!discovered[0].has_alloc && discovered[0].has_serde && discovered[0].has_std);
    assert!(!discovered[0].default_has_std && discovered[0].default_is_empty);

    let legs = feature_legs_for_crate(&discovered[0]);
    let labels: Vec<&str> = legs.iter().map(|l| l.label).collect();
    assert_eq!(labels, vec!["default", "no-default-features", "serde"]);
    assert!(legs[0].bare_metal_compatible && legs[0].skip_duplicate_build);
    assert_eq!(legs[0].audit_policy, Some(LeakPolicy::ForbidStdAndAlloc));
    assert!(legs[1].bare_metal_compatible && !legs[1].skip_duplicate_build);
    assert!(legs[2].bare_metal_compatible && !legs[2].skip_duplicate_build);
}

#[test]
fn detects_std_and_alloc_feature_leaks_in_cargo_tree_output() {
    let clean = "\
math_rng v0.4.0 (/ws/crates/00_foundation/math_rng) [serde]
serde v1.0.229 [derive,serde_derive]
serde_core v1.0.229 [result]
serde_derive v1.0.229 (proc-macro) [default,std]
rand_chacha v0.3.1 [] (*)
";
    assert!(find_feature_leaks(clean, LeakPolicy::ForbidStdAndAlloc).is_empty());

    let leaky = "\
math_commons v0.4.0 (/ws/crates/01_pure/math_commons) [alloc,serde]
serde v1.0.229 [alloc,derive,std] (*)
";
    let strict_leaks = find_feature_leaks(leaky, LeakPolicy::ForbidStdAndAlloc);
    assert_eq!(strict_leaks.len(), 3);
    assert!(
        strict_leaks
            .iter()
            .any(|l| l.contains("math_commons") && l.contains("`alloc`"))
    );
    assert!(
        strict_leaks
            .iter()
            .any(|l| l.contains("serde v1.0.229") && l.contains("`std`"))
    );

    let alloc_leg_leaks = find_feature_leaks(leaky, LeakPolicy::ForbidStdOnly);
    assert_eq!(alloc_leg_leaks.len(), 1);
    assert!(alloc_leg_leaks[0].contains("serde v1.0.229") && alloc_leg_leaks[0].contains("`std`"));
}

#[test]
fn verifies_graph_rules_for_all_discovered_non_std_workspace_legs() {
    let ws_root = workspace_root();
    let crates = discover_no_std_crates(&ws_root).expect("discover workspace #![no_std] crates");
    let mut non_std_leg_count = 0usize;

    for spec in &crates {
        for leg in feature_legs_for_crate(spec) {
            if leg.is_std_default {
                assert!(!leg.bare_metal_compatible);
                assert_eq!(leg.audit_policy, None);
                continue;
            }
            non_std_leg_count += 1;
            assert!(leg.bare_metal_compatible);
            let expected_policy = match leg.label {
                "alloc" | "alloc,serde" => LeakPolicy::ForbidStdOnly,
                _ => LeakPolicy::ForbidStdAndAlloc,
            };
            assert_eq!(leg.audit_policy, Some(expected_policy));
            audit_normal_graph(
                &ws_root,
                &spec.package_name,
                leg.label,
                &leg.cargo_args,
                leg.audit_policy,
            )
            .unwrap_or_else(|e| panic!("Expected clean non-std leg: {e}"));
        }
    }
    let min_expected_legs = crates.len().saturating_mul(2);
    assert!(
        non_std_leg_count >= min_expected_legs,
        "Expected at least {min_expected_legs} audited non-std crate-legs, got {non_std_leg_count}"
    );
}

#[test]
fn batching_planner_isolates_math_commons_and_verified_engine_dev_features() {
    let ws_root = workspace_root();
    let crates = discover_no_std_crates(&ws_root).expect("discover workspace #![no_std] crates");
    let dev_entries: Vec<(String, FeatureFingerprint)> = crates
        .iter()
        .map(|c| {
            let stdout = run_cargo_tree(
                &ws_root,
                &c.package_name,
                "normal,dev",
                &["--no-default-features"],
            )
            .expect("cargo tree normal,dev");
            (c.package_name.clone(), parse_feature_fingerprint(&stdout))
        })
        .collect();

    let batches = plan_unification_safe_batches(&dev_entries);
    let batch_of = |pkg: &str| {
        batches
            .iter()
            .position(|b| b.iter().any(|p| p == pkg))
            .unwrap_or_else(|| panic!("Missing `{pkg}` from planned batches: {batches:?}"))
    };

    let mc_batch = batch_of("math_commons");
    assert_eq!(
        batches[mc_batch],
        vec!["math_commons".to_string()],
        "math_commons must be isolated in its own cargo test batch"
    );

    let ve_batch = batch_of("verified_engine");
    for std_dev_dep_crate in [
        "math_diagnostics",
        "math_memory",
        "math_rng",
        "math_scalars",
        "engine_linalg",
    ] {
        assert_ne!(
            batch_of(std_dev_dep_crate),
            ve_batch,
            "`{std_dev_dep_crate}` enables default std on verified_engine in dev-deps and must not share a test batch with verified_engine"
        );
    }
}

#[test]
fn parses_check_no_std_cli_flags_and_rmeta_json() {
    let opts = parse_check_no_std_args(&[
        "-p".to_string(),
        "math_rng".to_string(),
        "--skip-std-default-docs".to_string(),
        "--package".to_string(),
        "verified_engine".to_string(),
    ])
    .expect("parse valid flags");
    assert_eq!(opts.package_filters, vec!["math_rng", "verified_engine"]);
    assert!(opts.skip_std_default_docs);
    assert!(parse_check_no_std_args(&["--bogus".to_string()]).is_err());

    let sample_json = concat!(
        "{\"reason\":\"compiler-artifact\",\"target\":{\"kind\":[\"lib\"],\"name\":\"my-crate\"},",
        "\"filenames\":[\"C:\\\\target\\\\thumbv7em-none-eabihf\\\\debug\\\\deps\\\\libmy_crate-1.rmeta\"]}\n",
        "{\"reason\":\"compiler-artifact\",\"target\":{\"kind\":[\"custom-build\"],\"name\":\"build-script\"},",
        "\"filenames\":[\"/tmp/build_script\"]}\n"
    );
    let artifacts = parse_rmeta_artifacts(sample_json);
    assert_eq!(
        artifacts.get("my_crate").and_then(|p| p.to_str()),
        Some("C:\\target\\thumbv7em-none-eabihf\\debug\\deps\\libmy_crate-1.rmeta")
    );
    assert!(!artifacts.contains_key("build_script"));
}

#[test]
fn toolchain_gates_and_ci_preflight_include_bare_metal_no_std_gate() {
    let ws_root = workspace_root();
    let toolchain =
        fs::read_to_string(ws_root.join("rust-toolchain.toml")).expect("read rust-toolchain.toml");
    assert!(
        toolchain.contains(BARE_METAL_TARGET),
        "rust-toolchain.toml must include {BARE_METAL_TARGET}"
    );

    let gates_rs =
        fs::read_to_string(ws_root.join("apps/xtask/src/gates.rs")).expect("read gates.rs");
    assert!(
        gates_rs.contains("check_no_std(&[\"--skip-std-default-docs\""),
        "gates.rs must pass --skip-std-default-docs to check_no_std after workspace docs"
    );

    let ci_yaml = fs::read_to_string(ws_root.join(".github/workflows/ci.yml"))
        .expect("read .github/workflows/ci.yml")
        .replace("\r\n", "\n");
    let preflight_start = ci_yaml.find("  pre-flight:\n").expect("pre-flight job");
    let build_start = ci_yaml
        .find("  build-and-test:\n")
        .expect("build-and-test job");
    let preflight_block = &ci_yaml[preflight_start..build_start];
    assert!(
        preflight_block.contains("targets: thumbv7em-none-eabihf"),
        "pre-flight Rust setup must install thumbv7em-none-eabihf"
    );
    assert!(
        preflight_block.contains("cargo run -p xtask -- check-no-std --skip-std-default-docs"),
        "pre-flight job must invoke `cargo run -p xtask -- check-no-std --skip-std-default-docs`"
    );
}
