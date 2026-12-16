use super::*;
use oxidize_traceability::traceability::MaturityRegistry;
use std::env;
use std::sync::atomic::{AtomicUsize, Ordering};

static SEMVER_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_semver_ws(label: &str) -> PathBuf {
    let id = SEMVER_COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = env::temp_dir().join(format!(
        "oxidize_semver_lock_{}_{}_{}",
        label,
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_ws_file(root: &Path, rel: &str, content: &str) {
    let path = root.join(rel);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, content).unwrap();
}

fn sample_maturity_and_baseline() -> (MaturityRegistry, BTreeMap<String, Vec<ApiItem>>) {
    let registry_toml = r#"
[links]
cera_framework = "cera_framework.tex"
climate = "graph_parameters_rust.tex"
math_commons = "essay.tex"

[semver_lock]
certified_baseline_version = "0.4.0"

[crates]
domain_climate = "Experimental"
math_commons = "Certified"

[modules]
cera_framework = "Experimental"
climate = "Experimental"
math_commons = "Certified"
"#;
    let reg = MaturityRegistry::parse_toml_str(registry_toml);
    let mut baseline = BTreeMap::new();
    baseline.insert(
        "crates/domain_climate/src/climate/cera.rs".to_string(),
        vec![ApiItem {
            signature: "pub fn prototype_v1 (_ : f64) -> f64".to_string(),
            deprecation_expires: None,
        }],
    );
    baseline.insert(
        "crates/math_commons/src/fit/mod.rs".to_string(),
        vec![ApiItem {
            signature: "pub fn fit_model (_ : f64) -> f64".to_string(),
            deprecation_expires: None,
        }],
    );
    (reg, baseline)
}

#[test]
fn experimental_fluid_evolution_passes_api_drift() {
    let (reg, baseline) = sample_maturity_and_baseline();
    let mut exp_evolved = baseline.clone();
    exp_evolved.insert(
        "crates/domain_climate/src/climate/cera.rs".to_string(),
        vec![
            ApiItem {
                signature: "pub fn prototype_v2 (_ : f64 , _ : usize) -> f64".to_string(),
                deprecation_expires: None,
            },
            ApiItem {
                signature: "pub struct CeraConfig".to_string(),
                deprecation_expires: None,
            },
        ],
    );
    exp_evolved.insert(
        "crates/domain_climate/src/climate/new_probe.rs".to_string(),
        vec![ApiItem {
            signature: "pub fn probe () -> f64".to_string(),
            deprecation_expires: None,
        }],
    );
    let (passed_exp, exp_msgs) =
        collect_api_drift_messages_with_registry(&exp_evolved, &baseline, Some(&reg), "2026-11-23");
    assert!(
        passed_exp,
        "Experimental API evolution must pass check-api-drift, got: {exp_msgs:?}"
    );
    assert!(
        exp_msgs
            .iter()
            .any(|m| m.contains("Experimental API evolution permitted"))
    );
}

#[test]
fn certified_breaking_removal_fails_semver_lock() {
    let (reg, baseline) = sample_maturity_and_baseline();
    let mut cert_broken = baseline.clone();
    cert_broken.insert(
        "crates/math_commons/src/fit/mod.rs".to_string(),
        vec![ApiItem {
            signature: "pub fn fit_model (_ : f32) -> f32".to_string(),
            deprecation_expires: None,
        }],
    );
    let (passed_cert, cert_msgs) =
        collect_api_drift_messages_with_registry(&cert_broken, &baseline, Some(&reg), "2026-11-23");
    assert!(!passed_cert);
    assert!(
        cert_msgs
            .iter()
            .any(|m| m.contains("SemVer Lock Violation [Certified]")),
        "Expected SemVer Lock Violation on Certified removal, got: {cert_msgs:?}"
    );
}

#[test]
fn regenerate_baseline_rejects_certified_breaking_change_without_semver_bump() {
    let ws = temp_semver_ws("regen_lock");
    write_ws_file(
        &ws,
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/math_commons\"]\n\n[workspace.package]\nversion = \"0.4.0\"\n",
    );
    write_ws_file(
        &ws,
        "traceability.toml",
        "[links]\nmath_commons = \"essay.tex\"\n\n[semver_lock]\ncertified_baseline_version = \"0.4.0\"\n\n[crates]\nmath_commons = \"Certified\"\n\n[modules]\nmath_commons = \"Certified\"\n",
    );
    write_ws_file(
        &ws,
        "crates/math_commons/src/lib.rs",
        "pub fn stable_solver(x: f64) -> f64 { x }\n",
    );
    assert!(regenerate_baseline_in_dir(&ws, false).is_ok());

    // Additive signature on Certified module succeeds without SemVer bump.
    write_ws_file(
        &ws,
        "crates/math_commons/src/lib.rs",
        "pub fn stable_solver(x: f64) -> f64 { x }\npub fn extra_helper() -> usize { 1 }\n",
    );
    assert!(regenerate_baseline_in_dir(&ws, false).is_ok());

    // Breaking signature change on Certified module fails while version stays 0.4.0!
    write_ws_file(
        &ws,
        "crates/math_commons/src/lib.rs",
        "pub fn stable_solver(x: f32) -> f32 { x }\n",
    );
    let err = regenerate_baseline_in_dir(&ws, false)
        .expect_err("Certified breaking removal must fail without SemVer bump");
    assert!(
        err.iter()
            .any(|e| e.contains("SemVer Lock Violation [Certified]"))
    );

    // Bumping [workspace.package].version to 0.5.0 unlocks regenerate-baseline and syncs traceability.toml.
    write_ws_file(
        &ws,
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/math_commons\"]\n\n[workspace.package]\nversion = \"0.5.0\"\n",
    );
    assert!(regenerate_baseline_in_dir(&ws, false).is_ok());
    let synced_toml = fs::read_to_string(ws.join("traceability.toml")).unwrap();
    assert!(synced_toml.contains("certified_baseline_version = \"0.5.0\""));

    let _ = fs::remove_dir_all(&ws);
}

fn api_entry(signature: &str) -> Vec<ApiItem> {
    vec![ApiItem {
        signature: signature.to_string(),
        deprecation_expires: None,
    }]
}

#[test]
fn certified_semver_lock_skips_apps_tier_entries_even_with_certified_module_names() {
    let reg = MaturityRegistry::parse_toml_str(
        "[links]\nclinical_trials = \"c.tex\"\nquantum = \"q.tex\"\nepidemiology = \"e.tex\"\nmath_commons = \"m.tex\"\n\
         [semver_lock]\ncertified_baseline_version = \"0.4.0\"\n[crates]\nmath_commons = \"Certified\"\n\
         [modules]\nclinical_trials = \"Certified\"\nquantum = \"Certified\"\nepidemiology = \"Certified\"\nmath_commons = \"Certified\"\n",
    );
    let apps_crates = std::collections::BTreeSet::from([
        "gui_workbench_applied".to_string(),
        "gui_workbench_physics".to_string(),
        "gui_workbench_biology".to_string(),
    ]);
    let baseline = BTreeMap::from([
        (
            "gui_workbench_applied:src/tabs/clinical_trials/mod.rs".to_string(),
            api_entry("pub fn render_trial ()"),
        ),
        (
            "gui_workbench_physics:src/tabs/quantum/mod.rs".to_string(),
            api_entry("pub fn render_qubit ()"),
        ),
        (
            "apps/gui_workbench_biology/src/tabs/epidemiology/mod.rs".to_string(),
            api_entry("pub fn render_sir ()"),
        ),
        (
            "math_commons:src/lib.rs".to_string(),
            api_entry("pub fn stable_api ()"),
        ),
    ]);
    let mut current = BTreeMap::from([(
        "math_commons:src/lib.rs".to_string(),
        api_entry("pub fn stable_api ()"),
    )]);

    let breaking = semver_lock::collect_certified_breaking_removals(
        &current,
        &baseline,
        &reg,
        &apps_crates,
        "2026-12-11",
    );
    assert!(
        breaking.is_empty(),
        "Apps-tier removals must not trigger Certified SemVer lock: {breaking:?}"
    );

    current.clear();
    let lib_breaking = semver_lock::collect_certified_breaking_removals(
        &current,
        &baseline,
        &reg,
        &apps_crates,
        "2026-12-11",
    );
    assert_eq!(lib_breaking.len(), 1);
    assert!(lib_breaking[0].contains("math_commons:src/lib.rs"));
}

#[test]
fn regenerate_baseline_prunes_apps_shard_with_certified_module_without_semver_bump() {
    let ws = temp_semver_ws("prune_apps_certified");
    write_ws_file(
        &ws,
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/01_pure/math_commons\", \"apps/gui_workbench_applied\", \"apps/unified_verification\"]\n\n[workspace.package]\nversion = \"0.4.0\"\n",
    );
    write_ws_file(
        &ws,
        "traceability.toml",
        "[links]\nclinical_trials = \"clinical.tex\"\nmath_commons = \"essay.tex\"\n\n[semver_lock]\ncertified_baseline_version = \"0.4.0\"\n\n[crates]\nmath_commons = \"Certified\"\n\n[modules]\nclinical_trials = \"Certified\"\nmath_commons = \"Certified\"\n",
    );
    for (dir, name, tier) in [
        ("crates/01_pure/math_commons", "math_commons", "01_pure"),
        (
            "apps/gui_workbench_applied",
            "gui_workbench_applied",
            "apps",
        ),
        ("apps/unified_verification", "unified_verification", "apps"),
    ] {
        write_ws_file(
            &ws,
            &format!("{dir}/Cargo.toml"),
            &format!(
                "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[package.metadata.oxidize]\ntier = \"{tier}\"\n"
            ),
        );
    }
    write_ws_file(
        &ws,
        "crates/01_pure/math_commons/src/lib.rs",
        "pub fn stable_solver(x: f64) -> f64 { x }\n",
    );
    write_ws_file(
        &ws,
        "apps/gui_workbench_applied/src/lib.rs",
        "pub mod tabs;\n",
    );
    write_ws_file(
        &ws,
        "apps/gui_workbench_applied/src/tabs/clinical_trials.rs",
        "pub fn ui_helper() {}\n",
    );
    write_ws_file(
        &ws,
        "apps/unified_verification/src/lib.rs",
        "pub fn tool() {}\n",
    );
    write_ws_file(
        &ws,
        "apps/unified_verification/api_baseline/gui_workbench_applied.json",
        "{\n  \"gui_workbench_applied:src/tabs/clinical_trials.rs\": [{\"signature\": \"pub fn ui_helper ()\"}]\n}\n",
    );

    assert!(regenerate_baseline_in_dir(&ws, false).is_ok());
    let shards_dir = resolve_baseline_shards_dir(&ws);
    assert!(shards_dir.join("math_commons/lib.json").is_file());
    assert!(!shards_dir.join("gui_workbench_applied.json").exists());
    assert!(!shards_dir.join("gui_workbench_applied").exists());

    let _ = fs::remove_dir_all(&ws);
}
