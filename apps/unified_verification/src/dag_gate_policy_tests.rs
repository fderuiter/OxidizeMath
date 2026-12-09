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
        "[features]\nphysics = []\n\n[dependencies]",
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
    assert_eq!(violations.len(), 2, "Got: {violations:?}");
    assert!(
        violations
            .iter()
            .any(|v| v.contains("pure_math") && v.contains("directly on `rustfft`"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("scientific_verification") && v.contains("directly on `statrs`"))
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

