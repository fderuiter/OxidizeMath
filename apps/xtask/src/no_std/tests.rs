//! Unit tests for dynamic `#![no_std]` crate discovery, feature-leg graph rules,
//! unification-safe batching, CLI flags, and CI parity.

use super::discover::{
    BARE_METAL_TARGET, LeakPolicy, declares_no_std_attribute, discover_no_std_crates,
    feature_legs_for_crate,
};
use super::graph::{
    FeatureFingerprint, audit_normal_graph, default_parallelism, find_feature_leaks,
    parse_feature_fingerprint, plan_unification_safe_batches, run_bounded_parallel, run_cargo_tree,
};
use super::probe::parse_rmeta_artifacts;
use super::runner::{
    DocScope, audit_all_leg_groups, collect_leg_groups, plan_leg_execution, should_run_docs_for_leg,
};
use super::{CheckNoStdOptions, parse_check_no_std_args};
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
        if matches!(
            ws_crate.metadata.facade_role,
            workspace_manifest::FacadeRole::Engine
                | workspace_manifest::FacadeRole::Facade
                | workspace_manifest::FacadeRole::CompatFacade
        ) {
            assert!(
                names.contains(ws_crate.package_name.as_str()),
                "Expected {:?} crate `{}` to be discovered as #![no_std]",
                ws_crate.metadata.facade_role,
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
fn discovers_facade_and_compat_facade_no_std_capabilities() {
    let ws_root = workspace_root();
    let crates = discover_no_std_crates(&ws_root).expect("discover workspace #![no_std] crates");
    for facade_pkg in ["oxidizemath", "math_explorer"] {
        let facade = crates
            .iter()
            .find(|c| c.package_name == facade_pkg)
            .unwrap_or_else(|| panic!("Expected facade `{facade_pkg}` to be discovered"));
        assert!(
            facade.has_alloc
                && facade.has_serde
                && facade.has_std
                && !facade.default_has_std
                && facade.default_is_empty
                && !facade.has_bins,
            "Unexpected #![no_std] capabilities for `{facade_pkg}`: {facade:?}"
        );
    }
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
    assert_eq!(opts.effective_doc_scope(), DocScope::NoDefaultBoundaryOnly);

    let minimal = parse_check_no_std_args(&["--minimal-docs".to_string()])
        .expect("parse --minimal-docs flag");
    assert!(!minimal.skip_std_default_docs);
    assert_eq!(
        minimal.effective_doc_scope(),
        DocScope::NoDefaultBoundaryOnly
    );

    let full = parse_check_no_std_args(&[]).expect("parse empty flags");
    assert_eq!(full, CheckNoStdOptions::default());
    assert_eq!(full.effective_doc_scope(), DocScope::AllLegs);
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

    let preflight_yaml = fs::read_to_string(ws_root.join(".github/workflows/ci-preflight.yml"))
        .expect("read .github/workflows/ci-preflight.yml")
        .replace("\r\n", "\n");
    let nostd_start = preflight_yaml
        .find("  preflight-nostd:\n")
        .expect("preflight-nostd job");
    let nostd_block = &preflight_yaml[nostd_start..];
    assert!(
        nostd_block.contains("targets: thumbv7em-none-eabihf"),
        "preflight-nostd Rust setup must install thumbv7em-none-eabihf"
    );
    assert!(
        nostd_block.contains("cargo run -p xtask -- check-no-std --skip-std-default-docs"),
        "preflight-nostd job must invoke `cargo run -p xtask -- check-no-std --skip-std-default-docs`"
    );
}

#[test]
fn minimal_doc_mode_scopes_docs_and_doctests_to_no_default_features_only() {
    let ws_root = workspace_root();
    let crates = discover_no_std_crates(&ws_root).expect("discover workspace #![no_std] crates");
    let selected: Vec<&_> = crates.iter().collect();
    let groups = collect_leg_groups(&selected);
    let labels: std::collections::BTreeSet<&str> = groups.iter().map(|g| g.label).collect();
    assert_eq!(
        labels,
        std::collections::BTreeSet::from([
            "default",
            "no-default-features",
            "alloc",
            "serde",
            "alloc,serde",
        ])
    );

    for group in &groups {
        let synthetic_audit = super::runner::LegGroupAudit {
            normal_entries: group
                .crates
                .iter()
                .map(|c| (c.package_name.clone(), FeatureFingerprint::new()))
                .collect(),
            dev_entries: group
                .crates
                .iter()
                .map(|c| (c.package_name.clone(), FeatureFingerprint::new()))
                .collect(),
        };

        let minimal_plan =
            plan_leg_execution(group, &synthetic_audit, DocScope::NoDefaultBoundaryOnly);
        let is_boundary = group.label == "no-default-features";
        assert_eq!(minimal_plan.run_docs, is_boundary);
        assert_eq!(minimal_plan.run_doctests, is_boundary);
        assert_eq!(
            should_run_docs_for_leg(group.label, DocScope::NoDefaultBoundaryOnly),
            is_boundary
        );
        assert!(
            !minimal_plan.test_batches.is_empty(),
            "leg `{}` must still run --lib --tests under minimal doc mode",
            group.label
        );
        assert_eq!(minimal_plan.run_bare_metal, group.bare_metal_compatible);

        let full_plan = plan_leg_execution(group, &synthetic_audit, DocScope::AllLegs);
        assert!(full_plan.run_docs && full_plan.run_doctests);
    }
}

#[test]
fn parallel_graph_auditing_matches_sequential_fingerprints_and_batches() {
    let inputs: Vec<usize> = (0..12).collect();
    let squared = run_bounded_parallel(&inputs, 4, |&n| Ok(n * n)).expect("parallel map");
    let expected: Vec<usize> = inputs.iter().map(|&n| n * n).collect();
    assert_eq!(squared, expected);

    let first_err = run_bounded_parallel(&inputs, 4, |&n| {
        if n == 3 || n == 7 {
            Err(format!("err-{n}"))
        } else {
            Ok(n)
        }
    })
    .expect_err("deterministic first error");
    assert_eq!(first_err, "err-3");

    let ws_root = workspace_root();
    let crates = discover_no_std_crates(&ws_root).expect("discover workspace #![no_std] crates");
    let selected: Vec<&_> = crates.iter().collect();
    let mut groups = collect_leg_groups(&selected);
    groups.retain(|g| matches!(g.label, "default" | "no-default-features"));

    let sequential =
        audit_all_leg_groups(&ws_root, &selected, &groups, 1).expect("sequential audit");
    let parallel = audit_all_leg_groups(&ws_root, &selected, &groups, default_parallelism().max(2))
        .expect("parallel audit");
    assert_eq!(parallel, sequential);

    for (par, seq) in parallel.iter().zip(&sequential) {
        assert_eq!(
            plan_unification_safe_batches(&par.normal_entries),
            plan_unification_safe_batches(&seq.normal_entries)
        );
        assert_eq!(
            plan_unification_safe_batches(&par.dev_entries),
            plan_unification_safe_batches(&seq.dev_entries)
        );
    }
}

#[test]
fn math_rng_std_forwards_rand_chacha_and_ppv_lite86_without_leaking() {
    let ws_root = workspace_root();
    let check = |pkg: &str, args: &[&str], checks: &[(&str, bool)]| {
        let out = run_cargo_tree(&ws_root, pkg, "normal", args).expect("cargo tree");
        let fp = parse_feature_fingerprint(&out);
        for &(dep, expect_std) in checks {
            let prefix = format!("{dep} ");
            let hits: Vec<_> = fp.iter().filter(|(k, _)| k.starts_with(&prefix)).collect();
            assert!(!hits.is_empty(), "{pkg} {args:?}: missing `{dep}`");
            let has_std = hits.iter().any(|(_, f)| f.contains("std"));
            assert_eq!(has_std, expect_std, "{pkg} {args:?}: `{dep}/std` mismatch");
        }
    };

    check(
        "math_rng",
        &["--no-default-features", "--features", "std"],
        &[("rand_chacha", true), ("ppv-lite86", true)],
    );
    for args in [
        &["--no-default-features"][..],
        &["--no-default-features", "--features", "alloc"][..],
        &["--no-default-features", "--features", "serde"][..],
        &["--no-default-features", "--features", "alloc,serde"][..],
    ] {
        check(
            "math_rng",
            args,
            &[("rand_chacha", false), ("ppv-lite86", false)],
        );
    }
    check(
        "oxidize_wasm",
        &[],
        &[("math_rng", false), ("rand_chacha", false)],
    );
}
