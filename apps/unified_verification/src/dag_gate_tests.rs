use super::*;
use crate::utils::test_utils::TempTestDir;
use std::fs;
use std::path::Path;

fn write_crate(root: &Path, dir: &str, name: &str, tier: &str, extra_toml: &str) {
    let crate_dir = root.join(dir);
    fs::create_dir_all(crate_dir.join("src")).unwrap();
    let manifest = format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.oxidize]\ntier = \"{tier}\"\n\n{extra_toml}\n"
    );
    fs::write(crate_dir.join("Cargo.toml"), manifest).unwrap();
    fs::write(crate_dir.join("src/lib.rs"), "").unwrap();
}

fn write_root_workspace(root: &Path, members: &[&str]) {
    let quoted: Vec<String> = members.iter().map(|m| format!("    \"{m}\",")).collect();
    let ws = format!("[workspace]\nmembers = [\n{}\n]\n", quoted.join("\n"));
    fs::write(root.join("Cargo.toml"), ws).unwrap();
}

#[test]
fn test_live_workspace_satisfies_strict_five_tier_dag_and_feature_closures() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let violations = collect_dag_violations(&ws_root);
    assert!(
        violations.is_empty(),
        "Live workspace must have zero DAG or feature-closure violations, got:\n{}",
        violations.join("\n")
    );
}

#[test]
fn test_rejects_sideways_peer_domain_edge_with_remediation_hint() {
    let tmp = TempTestDir::new("dag_gate_peer_domain");
    write_root_workspace(
        &tmp,
        &[
            "crates/03_domains/domain_applied",
            "crates/03_domains/domain_physics",
        ],
    );
    write_crate(
        &tmp,
        "crates/03_domains/domain_applied",
        "domain_applied",
        "03_domains",
        "[dependencies]",
    );
    write_crate(
        &tmp,
        "crates/03_domains/domain_physics",
        "domain_physics",
        "03_domains",
        "[dependencies]\ndomain_applied = { path = \"../domain_applied\" }",
    );

    let violations = collect_dag_violations(&tmp);
    assert_eq!(violations.len(), 1);
    assert!(violations[0].contains("sideways peer-domain edge"));
    assert!(violations[0].contains("source tier `03_domains`"));
    assert!(violations[0].contains("target tier `03_domains`"));
    assert!(violations[0].contains("Remediation:"));
}

#[test]
fn test_rejects_upward_pure_to_engine_edge_and_runtime_to_tooling_edge() {
    let tmp = TempTestDir::new("dag_gate_upward_and_tooling");
    write_root_workspace(
        &tmp,
        &[
            "crates/01_pure/pure_math",
            "crates/02_engines/engine_linalg",
            "apps/xtask",
        ],
    );
    write_crate(
        &tmp,
        "apps/xtask",
        "xtask",
        "apps",
        "[dependencies]\npure_math = { path = \"../../crates/01_pure/pure_math\" }",
    );
    write_crate(
        &tmp,
        "crates/02_engines/engine_linalg",
        "engine_linalg",
        "02_engines",
        "[dev-dependencies]\nxtask = { path = \"../../../apps/xtask\" }",
    );
    write_crate(
        &tmp,
        "crates/01_pure/pure_math",
        "pure_math",
        "01_pure",
        "[dependencies]\nengine_linalg = { path = \"../../02_engines/engine_linalg\" }",
    );

    let violations = collect_dag_violations(&tmp);
    assert_eq!(
        violations.len(),
        3,
        "Expected upward + tooling + dev-cycle violations: {violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("source tier `01_pure`")
                && v.contains("target tier `02_engines`")
                && v.contains("Remediation:"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("target tier `developer_tooling`") && v.contains("Remediation:"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("Workspace dependency cycle detected:")
                && v.contains("Remediation:"))
    );
}

#[test]
fn test_rejects_cross_domain_feature_chaining_and_unclassified_crate() {
    let tmp = TempTestDir::new("dag_gate_feature_chain");
    write_root_workspace(
        &tmp,
        &[
            "crates/03_domains/domain_ai",
            "crates/03_domains/domain_climate",
            "crates/04_bindings/math_explorer",
            "mystery_crate",
        ],
    );
    write_crate(
        &tmp,
        "crates/03_domains/domain_ai",
        "domain_ai",
        "03_domains",
        "[dependencies]",
    );
    write_crate(
        &tmp,
        "crates/03_domains/domain_climate",
        "domain_climate",
        "03_domains",
        "[dependencies]",
    );
    write_crate(
        &tmp,
        "crates/04_bindings/math_explorer",
        "math_explorer",
        "04_bindings",
        "[features]\nai = [\"dep:domain_ai\"]\nclimate = [\"ai\", \"dep:domain_climate\"]\n\n[dependencies]\ndomain_ai = { path = \"../../03_domains/domain_ai\", optional = true }\ndomain_climate = { path = \"../../03_domains/domain_climate\", optional = true }",
    );
    fs::create_dir_all(tmp.join("mystery_crate/src")).unwrap();
    fs::write(
        tmp.join("mystery_crate/Cargo.toml"),
        "[package]\nname = \"mystery_crate\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(tmp.join("mystery_crate/src/lib.rs"), "").unwrap();

    let violations = collect_dag_violations(&tmp);
    assert_eq!(violations.len(), 2, "Got: {violations:?}");
    assert!(violations.iter().any(|v| {
        v.contains("--no-default-features --features climate")
            && v.contains("domain_ai, domain_climate")
            && v.contains("Remediation:")
    }));
    assert!(violations.iter().any(|v| v.contains("mystery_crate")
        && v.contains("no recognized or matching tier classification")));
}

#[test]
fn test_rejects_intra_tier_pure01_upward_edges_and_tier_mismatch() {
    let tmp = TempTestDir::new("dag_gate_pure01_intra_tier");
    let specs = [
        (
            "crates/01_pure/diagnostics",
            "diagnostics",
            "01_pure",
            "[dependencies]\npure_math = { path = \"../pure_math\" }",
        ),
        (
            "crates/01_pure/federated_registry",
            "federated_registry",
            "01_pure",
            "[build-dependencies]\nmath_commons = { path = \"../math_commons\" }",
        ),
        (
            "crates/01_pure/oxidize_core",
            "oxidize_core",
            "01_pure",
            "[dependencies]\nmath_commons = { path = \"../math_commons\" }",
        ),
        (
            "crates/01_pure/math_commons",
            "math_commons",
            "01_pure",
            "[dev-dependencies]\npure_math = { path = \"../pure_math\" }",
        ),
        (
            "crates/01_pure/pure_math",
            "pure_math",
            "01_pure",
            "[dependencies]",
        ),
        (
            "crates/02_engines/misplaced",
            "misplaced",
            "01_pure",
            "[dependencies]",
        ),
    ];
    let members: Vec<&str> = specs.iter().map(|s| s.0).collect();
    write_root_workspace(&tmp, &members);
    for (dir, name, tier, deps) in specs {
        write_crate(&tmp, dir, name, tier, deps);
    }

    let violations = collect_dag_violations(&tmp);
    assert_eq!(violations.len(), 5, "Got: {violations:?}");
    for expected in [
        "`diagnostics` -> `pure_math`",
        "`federated_registry` -> `math_commons`",
        "`oxidize_core` -> `math_commons`",
        "`math_commons` -> `pure_math`",
        "no recognized or matching tier",
    ] {
        assert!(
            violations.iter().any(|v| v.contains(expected)),
            "Missing `{expected}` in {violations:?}"
        );
    }
}

#[test]
fn test_rejects_vendored_bounds_and_dev_or_build_dependency_cycles() {
    let tmp = TempTestDir::new("dag_gate_vendored_and_dev_cycle");
    write_root_workspace(
        &tmp,
        &[
            "crates/00_foundation/alpha",
            "crates/00_foundation/beta",
            "crates/03_domains/custom_sim",
            "crates/04_bindings/egui_plot",
        ],
    );
    write_crate(
        &tmp,
        "crates/00_foundation/alpha",
        "alpha",
        "00_foundation",
        "[dependencies]\nbeta = { path = \"../beta\" }",
    );
    write_crate(
        &tmp,
        "crates/00_foundation/beta",
        "beta",
        "00_foundation",
        "[dev-dependencies]\nalpha = { path = \"../alpha\" }",
    );
    write_crate(
        &tmp,
        "crates/03_domains/custom_sim",
        "custom_sim",
        "03_domains",
        "[dependencies]\negui_plot = { path = \"../../04_bindings/egui_plot\" }",
    );
    write_crate(
        &tmp,
        "crates/04_bindings/egui_plot",
        "egui_plot",
        "04_bindings",
        "release_role = \"vendored\"\n\n[build-dependencies]\ncustom_sim = { path = \"../../03_domains/custom_sim\" }",
    );

    let violations = collect_dag_violations(&tmp);
    assert!(
        violations
            .iter()
            .any(|v| v.contains("cycle detected") && v.contains("alpha") && v.contains("beta")),
        "Must detect normal+dev cycle: {violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("vendored crate `egui_plot`") && v.contains("`custom_sim`")),
        "Must reject vendored -> 03_domains: {violations:?}"
    );
    assert!(
        violations.iter().any(
            |v| v.contains("crate `custom_sim`") && v.contains("vendored UI crate `egui_plot`")
        ),
        "Must reject 03_domains -> vendored: {violations:?}"
    );
}

#[test]
fn test_enforces_feature_parity_between_primary_and_compat_facade() {
    let tmp = TempTestDir::new("dag_gate_facade_feature_parity");
    write_root_workspace(
        &tmp,
        &[
            "crates/04_bindings/oxidizemath",
            "crates/04_bindings/math_explorer",
        ],
    );
    write_crate(
        &tmp,
        "crates/04_bindings/oxidizemath",
        "oxidizemath",
        "04_bindings",
        "facade_role = \"facade\"\n\n[features]\ndefault = []\nruntime-metrics = []\nserde = []",
    );
    write_crate(
        &tmp,
        "crates/04_bindings/math_explorer",
        "math_explorer",
        "04_bindings",
        "facade_role = \"compat_facade\"\n\n[dependencies]\noxidizemath = { path = \"../oxidizemath\", default-features = false }\n\n[features]\ndefault = []\nserde = []",
    );

    let violations = collect_dag_violations(&tmp);
    assert!(
        violations
            .iter()
            .any(|v| v.contains("missing feature `runtime-metrics`")),
        "Must detect missing runtime-metrics on math_explorer: {violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("does not forward `oxidizemath/serde`")),
        "Must detect unforwarded serde feature: {violations:?}"
    );

    write_crate(
        &tmp,
        "crates/04_bindings/math_explorer",
        "math_explorer",
        "04_bindings",
        "facade_role = \"compat_facade\"\n\n[dependencies]\noxidizemath = { path = \"../oxidizemath\", default-features = false }\n\n[features]\ndefault = []\nruntime-metrics = [\"oxidizemath/runtime-metrics\"]\nserde = [\"oxidizemath/serde\"]",
    );
    let fixed = collect_dag_violations(&tmp);
    assert!(
        fixed.is_empty(),
        "Expected zero violations after matching facade features, got: {fixed:?}"
    );
}

#[test]
fn test_rejects_new_direct_nalgebra_rustfft_and_statrs_in_domains_and_apps() {
    let tmp = TempTestDir::new("dag_gate_dep_policy");
    write_root_workspace(
        &tmp,
        &[
            "crates/03_domains/domain_finance",
            "crates/03_domains/domain_medicine",
            "apps/oxidize-cli",
        ],
    );
    write_crate(
        &tmp,
        "crates/03_domains/domain_finance",
        "domain_finance",
        "03_domains",
        "[dependencies]\nnalgebra = \"0.34\"\nrustfft = \"6.2\"",
    );
    write_crate(
        &tmp,
        "crates/03_domains/domain_medicine",
        "domain_medicine",
        "03_domains",
        "[dependencies]\nstatrs = \"0.18\"",
    );
    write_crate(
        &tmp,
        "apps/oxidize-cli",
        "oxidize-cli",
        "apps",
        "[dev-dependencies]\nnalgebra = \"0.34\"",
    );

    let violations = collect_dag_violations(&tmp);
    assert_eq!(violations.len(), 4, "Got: {violations:?}");
    assert!(violations.iter().any(|v| {
        v.contains("domain_finance") && v.contains("new direct `nalgebra` dependency")
    }));
    assert!(
        violations
            .iter()
            .any(|v| v.contains("domain_finance") && v.contains("directly on `rustfft`"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("domain_medicine") && v.contains("directly on `statrs`"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("oxidize-cli") && v.contains("new direct `nalgebra` dependency"))
    );
}
