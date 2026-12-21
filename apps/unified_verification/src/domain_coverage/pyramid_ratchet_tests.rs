#[cfg(all(not(target_arch = "wasm32"), feature = "scientific"))]
use super::pyramid_ratchet::check_pyramid_coverage_in_dir;
use super::pyramid_ratchet::{audit_pyramid_coverage, format_pyramid_coverage_matrix};
use crate::doc_audit::manifest_model::WorkspaceManifestModel;
use crate::utils::test_utils::TempTestDir;
use crate::whitelist::{
    PyramidCoverageConfig, ROOT_ONLY_WHITELIST_CANDIDATES, WHITELIST_FILE_NAME,
    load_whitelist_strict,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

fn write_pkg(root: &Path, dir: &str, name: &str, tier: &str, role: &str, rel: &str, deps: &str) {
    let crate_dir = root.join(dir);
    fs::create_dir_all(crate_dir.join("src")).unwrap();
    let manifest = format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.oxidize]\ntier = \"{tier}\"\nrelease_role = \"{rel}\"\nfacade_role = \"{role}\"\n\n[dependencies]\n{deps}\n"
    );
    fs::write(crate_dir.join("Cargo.toml"), manifest).unwrap();
    fs::write(crate_dir.join("src/lib.rs"), "").unwrap();
}

fn write_ws(root: &Path, members: &[&str]) {
    let list: Vec<String> = members.iter().map(|m| format!("    \"{m}\",")).collect();
    fs::write(
        root.join("Cargo.toml"),
        format!("[workspace]\nmembers = [\n{}\n]\n", list.join("\n")),
    )
    .unwrap();
}

fn seed_synthetic_ws(tmp: &Path, extra_unlisted: bool) {
    let mut specs = vec![
        (
            "crates/01_pure/pure_math",
            "pure_math",
            "01_pure",
            "domain",
            "release",
            "",
        ),
        (
            "crates/01_pure/oxidize_core",
            "oxidize_core",
            "01_pure",
            "none",
            "internal",
            "",
        ),
        (
            "crates/02_engines/engine_linalg",
            "engine_linalg",
            "02_engines",
            "engine",
            "release",
            "",
        ),
        (
            "crates/03_domains/domain_alpha",
            "domain_alpha",
            "03_domains",
            "domain",
            "release",
            "",
        ),
        (
            "crates/04_bindings/scientific_verification",
            "scientific_verification",
            "04_bindings",
            "none",
            "internal",
            "pure_math = { path = \"../../01_pure/pure_math\" }\ndomain_alpha = { path = \"../../03_domains/domain_alpha\" }",
        ),
    ];
    if extra_unlisted {
        specs.push((
            "crates/02_engines/engine_unlisted",
            "engine_unlisted",
            "02_engines",
            "engine",
            "release",
            "",
        ));
    }
    let members: Vec<&str> = specs.iter().map(|s| s.0).collect();
    write_ws(tmp, &members);
    for (dir, name, tier, role, rel, deps) in specs {
        write_pkg(tmp, dir, name, tier, role, rel, deps);
    }
}

fn synthetic_cfg() -> PyramidCoverageConfig {
    let mut crates = BTreeMap::new();
    crates.insert(
        "domain_alpha".to_string(),
        vec!["Tier1_Convergence".to_string()],
    );
    crates.insert("engine_linalg".to_string(), vec![]);
    crates.insert(
        "pure_math".to_string(),
        vec!["Tier1_Convergence".to_string(), "Tier3_Golden".to_string()],
    );
    PyramidCoverageConfig {
        min_covered_cells: 3,
        crates,
    }
}

fn synthetic_live() -> BTreeMap<String, BTreeMap<String, usize>> {
    let mut m = BTreeMap::new();
    m.insert(
        "Tier1_Convergence".to_string(),
        BTreeMap::from([
            ("domain_alpha".to_string(), 2),
            ("pure_math".to_string(), 5),
        ]),
    );
    m.insert(
        "Tier3_Golden".to_string(),
        BTreeMap::from([("pure_math".to_string(), 10)]),
    );
    m
}

#[test]
fn test_pyramid_coverage_passes_baseline_and_fails_on_dropped_tier_or_unlisted_crate() {
    let tmp = TempTestDir::new("pyramid_ratchet_baseline");
    seed_synthetic_ws(&tmp, false);
    let model = WorkspaceManifestModel::load(&tmp).unwrap();
    assert_eq!(
        model
            .math_pkgs()
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>(),
        vec!["domain_alpha", "engine_linalg", "pure_math"]
    );

    let cfg = synthetic_cfg();
    let live = synthetic_live();
    let ok_audit = audit_pyramid_coverage(&model, &cfg, &live);
    assert!(
        ok_audit.violations.is_empty(),
        "Got: {:?}",
        ok_audit.violations
    );
    assert_eq!(ok_audit.covered_cells, 3);
    assert_eq!(ok_audit.total_cells, 18);

    // Dropping a covered tier fails closed
    let mut dropped = live.clone();
    dropped.remove("Tier3_Golden");
    let drop_audit = audit_pyramid_coverage(&model, &cfg, &dropped);
    assert!(
        drop_audit
            .violations
            .iter()
            .any(|v| v.contains("pure_math") && v.contains("Tier3_Golden"))
    );

    // Adding an unlisted math crate fails closed
    let tmp_unlisted = TempTestDir::new("pyramid_ratchet_unlisted");
    seed_synthetic_ws(&tmp_unlisted, true);
    let unlisted_model = WorkspaceManifestModel::load(&tmp_unlisted).unwrap();
    let unlisted_audit = audit_pyramid_coverage(&unlisted_model, &cfg, &live);
    assert!(
        unlisted_audit
            .violations
            .iter()
            .any(|v| v.contains("engine_unlisted") && v.contains("missing"))
    );
}

#[test]
fn test_pyramid_coverage_fails_on_unlinked_covered_crate_and_prompts_on_new_tier() {
    let tmp = TempTestDir::new("pyramid_ratchet_unlinked");
    seed_synthetic_ws(&tmp, false);
    let model = WorkspaceManifestModel::load(&tmp).unwrap();

    let mut cfg = synthetic_cfg();
    cfg.crates.insert(
        "engine_linalg".to_string(),
        vec!["Tier1_Convergence".to_string()],
    );
    let mut live = synthetic_live();
    live.get_mut("Tier1_Convergence")
        .unwrap()
        .insert("engine_linalg".to_string(), 1);
    let audit = audit_pyramid_coverage(&model, &cfg, &live);
    assert!(
        audit
            .violations
            .iter()
            .any(|v| v.contains("engine_linalg") && v.contains("not linked"))
    );

    // Live passing a new tier beyond floor emits a ratchet prompt
    let base_cfg = synthetic_cfg();
    let mut improved = synthetic_live();
    improved.insert(
        "Tier2_Property".to_string(),
        BTreeMap::from([("domain_alpha".to_string(), 1)]),
    );
    let prompt_audit = audit_pyramid_coverage(&model, &base_cfg, &improved);
    assert!(prompt_audit.violations.is_empty());
    assert!(
        prompt_audit
            .ratchet_prompts
            .iter()
            .any(|p| p.contains("domain_alpha") && p.contains("Tier2_Property"))
    );
}

#[test]
fn test_live_workspace_pyramid_coverage_whitelist_matches_all_math_crates() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = WorkspaceManifestModel::load(&ws_root).unwrap();
    let wl = load_whitelist_strict(
        Some(&ws_root.join(WHITELIST_FILE_NAME)),
        ROOT_ONLY_WHITELIST_CANDIDATES,
    )
    .unwrap();
    let cfg = wl.pyramid_coverage.expect("[pyramid_coverage] must exist");
    let math_names: BTreeSet<String> = model
        .math_pkgs()
        .into_iter()
        .map(|p| p.name.clone())
        .collect();
    let cfg_names: BTreeSet<String> = cfg.crates.keys().cloned().collect();
    assert_eq!(math_names, cfg_names);
    assert_eq!(math_names.len(), 25);

    let mut simulated = BTreeMap::new();
    for (krate, tiers) in &cfg.crates {
        for tier in tiers {
            simulated
                .entry(tier.clone())
                .or_insert_with(BTreeMap::new)
                .insert(krate.clone(), 1);
        }
    }
    let audit = audit_pyramid_coverage(&model, &cfg, &simulated);
    assert!(audit.violations.is_empty(), "Got: {:?}", audit.violations);
    let matrix = format_pyramid_coverage_matrix(&model, &simulated);
    assert!(matrix.contains("pure_math"));
    assert!(matrix.contains("35/150 (23.33%)"));
}

#[cfg(all(not(target_arch = "wasm32"), feature = "scientific"))]
#[test]
fn test_live_tiers_1_through_5_and_tier6_bindings_pass_workspace_ratchet() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut live = BTreeMap::new();
    for report in [
        scientific_verification::pyramid::run_tier1().expect("Tier 1"),
        scientific_verification::pyramid::run_tier2().expect("Tier 2"),
        scientific_verification::pyramid::run_tier3().expect("Tier 3"),
        scientific_verification::pyramid::run_tier4().expect("Tier 4"),
        scientific_verification::pyramid::run_tier5().expect("Tier 5"),
    ] {
        live.insert(report.tier_name.to_string(), report.crate_checks);
    }
    // Tier 6 live `lake build` requires Lean 4; verify bindings count from verification_trust.json
    let trust = crate::report::trust::load_trust_manifest(
        &ws_root.join(crate::report::trust::TRUST_FILE_NAME),
    )
    .expect("trust manifest");
    assert_eq!(trust.lean4_proof_bindings.len(), 6);
    let t6_crates = BTreeMap::from([
        ("domain_epidemiology".to_string(), 1),
        ("domain_finance".to_string(), 1),
        ("domain_medicine".to_string(), 1),
        ("domain_quantum".to_string(), 1),
        ("math_commons".to_string(), 1),
        ("pure_math".to_string(), 1),
    ]);
    live.insert("Tier6_Formal".to_string(), t6_crates);
    assert!(
        check_pyramid_coverage_in_dir(&ws_root, &live),
        "Live Tiers 1-5 + Tier 6 workspace attribution must pass [pyramid_coverage] ratchet"
    );
}
