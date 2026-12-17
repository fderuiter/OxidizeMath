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
fn test_fails_closed_when_oxidize_cli_drops_domain_feature() {
    let tmp = TempTestDir::new("dag_gate_missing_cli_feature");
    write_root_workspace(
        &tmp,
        &[
            "crates/03_domains/domain_actuarial",
            "crates/03_domains/domain_physics",
            "apps/oxidize-cli",
        ],
    );
    write_crate(
        &tmp,
        "crates/03_domains/domain_actuarial",
        "domain_actuarial",
        "03_domains",
        "facade_module = \"actuarial\"\n\n[dependencies]",
    );
    write_crate(
        &tmp,
        "crates/03_domains/domain_physics",
        "domain_physics",
        "03_domains",
        "facade_module = \"physics\"\n\n[dependencies]",
    );
    write_crate(
        &tmp,
        "apps/oxidize-cli",
        "oxidize-cli",
        "apps",
        "[features]\nphysics = [\"dep:domain_physics\"]\n\n[dependencies]\ndomain_physics = { path = \"../../crates/03_domains/domain_physics\", optional = true }",
    );

    let violations = collect_dag_violations(&tmp);
    assert_eq!(violations.len(), 1, "Got: {violations:?}");
    assert!(violations[0].contains("oxidize-cli"));
    assert!(violations[0].contains("missing candidate domain feature `actuarial`"));
    assert!(violations[0].contains("Remediation:"));
}

#[test]
fn test_rejects_banned_external_deps_in_pure01_and_bindings04() {
    let tmp = TempTestDir::new("dag_gate_pure_bindings_dep_policy");
    write_root_workspace(
        &tmp,
        &[
            "crates/01_pure/math_commons",
            "crates/01_pure/oxidize_core",
            "crates/04_bindings/oxidize_wasm",
            "crates/04_bindings/math_explorer",
        ],
    );
    write_crate(
        &tmp,
        "crates/01_pure/math_commons",
        "math_commons",
        "01_pure",
        "[dependencies]\nnalgebra = \"0.34\"\nrustfft = \"6.2\"",
    );
    write_crate(
        &tmp,
        "crates/01_pure/oxidize_core",
        "oxidize_core",
        "01_pure",
        "[dev-dependencies]\nstatrs = \"0.18\"",
    );
    write_crate(
        &tmp,
        "crates/04_bindings/oxidize_wasm",
        "oxidize_wasm",
        "04_bindings",
        "[dependencies]\nnalgebra = \"0.34\"\nstatrs = \"0.18\"",
    );
    write_crate(
        &tmp,
        "crates/04_bindings/math_explorer",
        "math_explorer",
        "04_bindings",
        "[build-dependencies]\nrustfft = \"6.2\"",
    );

    let violations = collect_dag_violations(&tmp);
    assert_eq!(violations.len(), 6, "Got: {violations:?}");
    for (crate_name, dep_name) in [
        ("math_commons", "nalgebra"),
        ("math_commons", "rustfft"),
        ("oxidize_core", "statrs"),
        ("oxidize_wasm", "nalgebra"),
        ("oxidize_wasm", "statrs"),
        ("math_explorer", "rustfft"),
    ] {
        assert!(
            violations
                .iter()
                .any(|v| v.contains(crate_name) && v.contains(&format!("directly on `{dep_name}`"))),
            "Missing violation for `{crate_name}` -> `{dep_name}` in {violations:?}"
        );
    }
}

#[test]
fn test_legacy_nalgebra_allowlist_still_bans_rustfft_and_statrs() {
    let tmp = TempTestDir::new("dag_gate_legacy_nalgebra_allowlist");
    write_root_workspace(
        &tmp,
        &[
            "crates/01_pure/pure_math",
            "crates/04_bindings/oxidizemath",
            "crates/04_bindings/markdown_tests",
            "crates/04_bindings/scientific_verification",
        ],
    );
    write_crate(
        &tmp,
        "crates/01_pure/pure_math",
        "pure_math",
        "01_pure",
        "[dependencies]\nnalgebra = \"0.34\"\nrustfft = \"6.2\"",
    );
    write_crate(
        &tmp,
        "crates/04_bindings/oxidizemath",
        "oxidizemath",
        "04_bindings",
        "[dependencies]\nnalgebra = \"0.34\"",
    );
    write_crate(
        &tmp,
        "crates/04_bindings/markdown_tests",
        "markdown_tests",
        "04_bindings",
        "[dependencies]\nnalgebra = \"0.34\"",
    );
    write_crate(
        &tmp,
        "crates/04_bindings/scientific_verification",
        "scientific_verification",
        "04_bindings",
        "[dependencies]\nnalgebra = \"0.34\"\nstatrs = \"0.18\"",
    );

    let violations = collect_dag_violations(&tmp);
    assert_eq!(violations.len(), 3, "Got: {violations:?}");
    assert!(
        violations
            .iter()
            .any(|v| v.contains("pure_math") && v.contains("directly on `rustfft`"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("scientific_verification") && v.contains("directly on `nalgebra`"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("scientific_verification") && v.contains("directly on `statrs`"))
    );
}

#[test]
fn test_rejects_rand_and_num_complex_in_domains_and_apps() {
    let tmp = TempTestDir::new("dag_gate_bans_rand_and_num_complex");
    write_root_workspace(
        &tmp,
        &[
            "crates/00_foundation/math_scalars",
            "crates/03_domains/domain_ai",
            "apps/gui_workbench_ai",
        ],
    );
    write_crate(
        &tmp,
        "crates/00_foundation/math_scalars",
        "math_scalars",
        "00_foundation",
        "[dependencies]\nnum-complex = \"0.4\"",
    );
    write_crate(
        &tmp,
        "crates/03_domains/domain_ai",
        "domain_ai",
        "03_domains",
        "[dependencies]\nrand = \"0.8\"\nnum-complex = \"0.4\"",
    );
    write_crate(
        &tmp,
        "apps/gui_workbench_ai",
        "gui_workbench_ai",
        "apps",
        "[dev-dependencies]\nrand = \"0.8\"\nnum-complex = \"0.4\"",
    );

    let violations = collect_dag_violations(&tmp);
    assert_eq!(violations.len(), 4, "Got: {violations:?}");
    for (crate_name, dep_name) in [
        ("domain_ai", "rand"),
        ("domain_ai", "num-complex"),
        ("gui_workbench_ai", "rand"),
        ("gui_workbench_ai", "num-complex"),
    ] {
        assert!(
            violations
                .iter()
                .any(|v| v.contains(crate_name) && v.contains(&format!("directly on `{dep_name}`"))),
            "Missing violation for `{crate_name}` -> `{dep_name}` in {violations:?}"
        );
    }
}

#[test]
fn test_rejects_transitive_nalgebra_feature_in_domains_and_apps() {
    let tmp = TempTestDir::new("dag_gate_bans_transitive_nalgebra_feature");
    write_root_workspace(
        &tmp,
        &[
            "crates/03_domains/domain_physics",
            "apps/gui_workbench_physics",
        ],
    );
    write_crate(
        &tmp,
        "crates/03_domains/domain_physics",
        "domain_physics",
        "03_domains",
        "[features]\nextra = [\"engine_linalg/nalgebra\"]\n\n[dependencies]\nengine_linalg = { path = \"../../02_engines/engine_linalg\", features = [\"nalgebra\"] }",
    );
    write_crate(
        &tmp,
        "apps/gui_workbench_physics",
        "gui_workbench_physics",
        "apps",
        "[dependencies]\noxidizemath = { path = \"../../crates/04_bindings/oxidizemath\", features = [\"physics\", \"nalgebra\"] }",
    );

    let violations = collect_dag_violations(&tmp);
    assert_eq!(violations.len(), 3, "Got: {violations:?}");
    assert!(
        violations
            .iter()
            .any(|v| v.contains("domain_physics") && v.contains("dependency `engine_linalg`"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("domain_physics") && v.contains("engine_linalg/nalgebra"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("gui_workbench_physics") && v.contains("dependency `oxidizemath`"))
    );
}

#[test]
fn test_rejects_rand_distr_in_pure_and_domain_crates() {
    let tmp = TempTestDir::new("dag_gate_bans_rand_distr");
    write_root_workspace(
        &tmp,
        &[
            "crates/01_pure/pure_math",
            "crates/03_domains/domain_finance",
        ],
    );
    write_crate(
        &tmp,
        "crates/01_pure/pure_math",
        "pure_math",
        "01_pure",
        "[dependencies]\nrand_distr = \"0.4\"",
    );
    write_crate(
        &tmp,
        "crates/03_domains/domain_finance",
        "domain_finance",
        "03_domains",
        "[dependencies]\nrand_distr = \"0.4\"",
    );

    let violations = collect_dag_violations(&tmp);
    assert_eq!(violations.len(), 2, "Got: {violations:?}");
    for crate_name in ["pure_math", "domain_finance"] {
        assert!(
            violations
                .iter()
                .any(|v| v.contains(crate_name) && v.contains("directly on `rand_distr`")),
            "Missing rand_distr violation for `{crate_name}` in {violations:?}"
        );
    }
}

#[test]
fn test_rejects_banned_external_deps_in_foundation00_and_non_allowlisted_engines02() {
    let tmp = TempTestDir::new("dag_gate_foundation_engines_dep_policy");
    write_root_workspace(
        &tmp,
        &[
            "crates/00_foundation/math_scalars",
            "crates/02_engines/engine_opt",
            "crates/02_engines/engine_linalg",
            "crates/02_engines/engine_diffeq",
        ],
    );
    write_crate(
        &tmp,
        "crates/00_foundation/math_scalars",
        "math_scalars",
        "00_foundation",
        "[dependencies]\nnalgebra = \"0.34\"\nrand_distr = \"0.4\"",
    );
    write_crate(
        &tmp,
        "crates/02_engines/engine_opt",
        "engine_opt",
        "02_engines",
        "[dependencies]\nnalgebra = \"0.34\"\nrustfft = \"6.2\"\nstatrs = \"0.18\"",
    );
    write_crate(
        &tmp,
        "crates/02_engines/engine_linalg",
        "engine_linalg",
        "02_engines",
        "[dependencies]\nnalgebra = \"0.34\"\nrustfft = \"6.2\"",
    );
    write_crate(
        &tmp,
        "crates/02_engines/engine_diffeq",
        "engine_diffeq",
        "02_engines",
        "[dependencies]\nnalgebra = \"0.34\"\nstatrs = \"0.18\"",
    );

    let violations = collect_dag_violations(&tmp);
    assert_eq!(violations.len(), 7, "Got: {violations:?}");
    for (crate_name, dep_name) in [
        ("math_scalars", "nalgebra"),
        ("math_scalars", "rand_distr"),
        ("engine_opt", "nalgebra"),
        ("engine_opt", "rustfft"),
        ("engine_opt", "statrs"),
        ("engine_linalg", "rustfft"),
        ("engine_diffeq", "statrs"),
    ] {
        assert!(
            violations
                .iter()
                .any(|v| v.contains(crate_name) && v.contains(&format!("directly on `{dep_name}`"))),
            "Missing violation for `{crate_name}` -> `{dep_name}` in {violations:?}"
        );
    }
}

#[test]
fn test_rejects_empty_non_pure_math_domain_feature_closure() {
    let tmp = TempTestDir::new("dag_gate_empty_domain_feature");
    write_root_workspace(
        &tmp,
        &[
            "crates/01_pure/pure_math",
            "crates/03_domains/domain_physics",
            "crates/04_bindings/oxidizemath",
        ],
    );
    write_crate(
        &tmp,
        "crates/01_pure/pure_math",
        "pure_math",
        "01_pure",
        "facade_module = \"pure_math\"\n\n[dependencies]",
    );
    write_crate(
        &tmp,
        "crates/03_domains/domain_physics",
        "domain_physics",
        "03_domains",
        "facade_module = \"physics\"\n\n[dependencies]",
    );
    write_crate(
        &tmp,
        "crates/04_bindings/oxidizemath",
        "oxidizemath",
        "04_bindings",
        "[features]\npure_math = [\"dep:pure_math\"]\nphysics = []\n\n[dependencies]\npure_math = { path = \"../../01_pure/pure_math\", optional = true }",
    );

    let violations = collect_dag_violations(&tmp);
    assert_eq!(violations.len(), 1, "Got: {violations:?}");
    assert!(violations[0].contains("[DAG]"));
    assert!(violations[0].contains("--no-default-features --features physics"));
    assert!(violations[0].contains("activates 0 `03_domains` crates"));
    assert!(violations[0].contains("Remediation:"));
}

#[test]
fn test_pure_math_ranked_strictly_above_engines_and_below_domains() {
    let tmp = TempTestDir::new("dag_gate_pure_math_above_engines");
    write_root_workspace(
        &tmp,
        &[
            "crates/01_pure/math_commons",
            "crates/01_pure/pure_math",
            "crates/02_engines/engine_linalg",
            "crates/02_engines/engine_opt",
            "crates/03_domains/domain_physics",
        ],
    );
    write_crate(
        &tmp,
        "crates/01_pure/math_commons",
        "math_commons",
        "01_pure",
        "[dependencies]",
    );
    write_crate(
        &tmp,
        "crates/02_engines/engine_linalg",
        "engine_linalg",
        "02_engines",
        "[dependencies]\nmath_commons = { path = \"../../01_pure/math_commons\" }",
    );
    write_crate(
        &tmp,
        "crates/02_engines/engine_opt",
        "engine_opt",
        "02_engines",
        "[dependencies]\npure_math = { path = \"../../01_pure/pure_math\" }",
    );
    write_crate(
        &tmp,
        "crates/01_pure/pure_math",
        "pure_math",
        "01_pure",
        "[dependencies]\nengine_linalg = { path = \"../../02_engines/engine_linalg\" }\ndomain_physics = { path = \"../../03_domains/domain_physics\" }",
    );
    write_crate(
        &tmp,
        "crates/03_domains/domain_physics",
        "domain_physics",
        "03_domains",
        "[dependencies]",
    );

    let violations = collect_dag_violations(&tmp);
    assert_eq!(violations.len(), 2, "Got: {violations:?}");
    assert!(violations.iter().any(|v| v.contains("`engine_opt`")
        && v.contains("source tier `02_engines`")
        && v.contains("target tier `01_pure (pure_math)`")));
    assert!(violations.iter().any(|v| v.contains("`pure_math`")
        && v.contains("source tier `01_pure (pure_math)`")
        && v.contains("target tier `03_domains`")));
}
