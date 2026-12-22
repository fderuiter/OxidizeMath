use super::*;
use crate::utils::test_utils::TempTestDir;
use std::fs;
use std::path::Path;

fn write_member(root: &Path, rel: &str, toml_body: &str) {
    let dir = root.join(rel);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("Cargo.toml"), toml_body).unwrap();
}

#[test]
fn test_check_profiles_rejects_unprefixed_peer_tier3_and_intra_pure01_upward_edges() {
    let temp_dir = TempTestDir::new("profile_unprefixed_tier3_and_pure01");

    let members = [
        "crates/01_pure/oxidize_core",
        "crates/01_pure/math_commons",
        "crates/03_domains/astro_sim",
        "crates/03_domains/fluid_sim",
    ];
    fs::write(
        temp_dir.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/01_pure/oxidize_core\", \"crates/01_pure/math_commons\", \"crates/03_domains/astro_sim\", \"crates/03_domains/fluid_sim\"]\n[workspace.package]\nversion = \"0.4.0\"\n[profile.release]\noverflow-checks = true\n",
    )
    .unwrap();
    write_member(
        &temp_dir,
        "crates/01_pure/oxidize_core",
        "[package]\nname = \"oxidize_core\"\nversion = \"0.1.0\"\n[package.metadata.oxidize]\ntier = \"01_pure\"\nrelease_role = \"internal\"\n[dependencies]\nmath_commons = { path = \"../math_commons\" }\n[lints]\nworkspace = true\n",
    );
    write_member(
        &temp_dir,
        "crates/01_pure/math_commons",
        "[package]\nname = \"math_commons\"\nversion.workspace = true\n[package.metadata.oxidize]\ntier = \"01_pure\"\nrelease_role = \"release\"\n[lints]\nworkspace = true\n",
    );
    write_member(
        &temp_dir,
        "crates/03_domains/astro_sim",
        "[package]\nname = \"astro_sim\"\nversion.workspace = true\n[package.metadata.oxidize]\ntier = \"03_domains\"\nrelease_role = \"release\"\n[lints]\nworkspace = true\n",
    );
    write_member(
        &temp_dir,
        "crates/03_domains/fluid_sim",
        "[package]\nname = \"fluid_sim\"\nversion.workspace = true\n[package.metadata.oxidize]\ntier = \"03_domains\"\nrelease_role = \"release\"\n[dependencies]\nastro_sim = { path = \"../astro_sim\" }\n[lints]\nworkspace = true\n",
    );

    let model = WorkspaceManifestModel::load(&temp_dir).unwrap();
    let violations = model.audit_tier_dependencies();
    assert!(
        violations
            .iter()
            .any(|v| v.contains("`oxidize_core` cannot depend upward on `math_commons`")),
        "Expected intra-01_pure violation: {violations:?}"
    );
    assert!(
        violations.iter().any(|v| v.contains(
            "Tier 3 crate `fluid_sim` cannot depend on sibling Tier 3 crate `astro_sim`"
        )),
        "Expected unprefixed Tier 3 violation: {violations:?}"
    );
    assert!(!check_profiles_in_dir(&temp_dir, &members, false));
}

#[test]
fn test_check_profiles_rejects_vendored_bounds_and_dev_build_cycles() {
    let temp_dir = TempTestDir::new("profile_vendored_and_dev_cycles");

    let members = [
        "crates/00_foundation/k_a",
        "crates/00_foundation/k_b",
        "crates/03_domains/domain_physics",
        "crates/04_bindings/egui_plot",
    ];
    fs::write(
        temp_dir.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/00_foundation/k_a\", \"crates/00_foundation/k_b\", \"crates/03_domains/domain_physics\", \"crates/04_bindings/egui_plot\"]\n[workspace.package]\nversion = \"0.4.0\"\n[patch.crates-io]\negui_plot = { path = \"crates/04_bindings/egui_plot\" }\n[profile.release]\noverflow-checks = true\n",
    )
    .unwrap();
    write_member(
        &temp_dir,
        "crates/00_foundation/k_a",
        "[package]\nname = \"k_a\"\nversion = \"0.1.0\"\n[package.metadata.oxidize]\ntier = \"00_foundation\"\nrelease_role = \"internal\"\n[dependencies]\nk_b = { path = \"../k_b\" }\n[lints]\nworkspace = true\n",
    );
    write_member(
        &temp_dir,
        "crates/00_foundation/k_b",
        "[package]\nname = \"k_b\"\nversion = \"0.1.0\"\n[package.metadata.oxidize]\ntier = \"00_foundation\"\nrelease_role = \"internal\"\n[build-dependencies]\nk_a = { path = \"../k_a\" }\n[lints]\nworkspace = true\n",
    );
    write_member(
        &temp_dir,
        "crates/03_domains/domain_physics",
        "[package]\nname = \"domain_physics\"\nversion.workspace = true\n[package.metadata.oxidize]\ntier = \"03_domains\"\nrelease_role = \"release\"\n[dependencies]\negui_plot = { path = \"../../04_bindings/egui_plot\" }\n[lints]\nworkspace = true\n",
    );
    write_member(
        &temp_dir,
        "crates/04_bindings/egui_plot",
        "[package]\nname = \"egui_plot\"\nversion = \"0.34.1\"\n[package.metadata.oxidize]\ntier = \"04_bindings\"\nrelease_role = \"vendored\"\n[dev-dependencies]\ndomain_physics = { path = \"../../03_domains/domain_physics\" }\n[lints.rust]\nmissing_docs = \"warn\"\n[lints.clippy]\ntoo_many_lines = \"deny\"\ncognitive_complexity = \"deny\"\n",
    );

    let model = WorkspaceManifestModel::load(&temp_dir).unwrap();
    let violations = model.audit_tier_dependencies();
    assert!(
        violations
            .iter()
            .any(|v| v.contains("vendored crate `egui_plot` cannot depend on `domain_physics`")),
        "Expected vendored upward violation: {violations:?}"
    );
    assert!(
        violations.iter().any(|v| v
            .contains("`domain_physics` (03_domains) cannot depend on vendored crate `egui_plot`")),
        "Expected vendored inbound violation: {violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("cycle detected") && v.contains("k_a") && v.contains("k_b")),
        "Expected normal+build cycle violation: {violations:?}"
    );
    assert!(!check_profiles_in_dir(&temp_dir, &members, false));
}

#[test]
fn test_check_profiles_rejects_mandatory_security_self_exemption() {
    let temp_dir = TempTestDir::new("profile_mandatory_security_exemption");
    let members = [
        "crates/02_engines/engine_exempt",
        "crates/03_domains/domain_exp",
    ];
    fs::write(
        temp_dir.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/02_engines/engine_exempt\", \"crates/03_domains/domain_exp\"]\n[workspace.package]\nversion = \"0.4.0\"\n[profile.release]\noverflow-checks = true\n",
    )
    .unwrap();
    write_member(
        &temp_dir,
        "crates/02_engines/engine_exempt",
        "[package]\nname = \"engine_exempt\"\nversion.workspace = true\n[package.metadata.oxidize]\ntier = \"02_engines\"\nrelease_role = \"release\"\nfacade_role = \"engine\"\nmaturity = \"Validated\"\nsecurity_required = false\n[lints]\nworkspace = true\n",
    );
    write_member(
        &temp_dir,
        "crates/03_domains/domain_exp",
        "[package]\nname = \"domain_exp\"\nversion.workspace = true\n[package.metadata.oxidize]\ntier = \"03_domains\"\nrelease_role = \"release\"\nfacade_role = \"domain\"\nmaturity = \"Experimental\"\nsecurity_required = false\n[lints]\nworkspace = true\n",
    );

    let model = WorkspaceManifestModel::load(&temp_dir).unwrap();
    let violations = model.audit_tier_dependencies();
    assert!(
        violations
            .iter()
            .any(|v| v.contains("engine_exempt") && v.contains("security_required")),
        "Expected mandatory security_required violation for engine_exempt: {violations:?}"
    );
    assert!(
        !violations.iter().any(|v| v.contains("domain_exp")),
        "Experimental crate should remain optional: {violations:?}"
    );
    assert!(!check_profiles_in_dir(&temp_dir, &members, false));
}
