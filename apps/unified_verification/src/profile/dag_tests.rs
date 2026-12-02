use super::*;
use crate::utils::test_utils::TempTestDir;
use std::env;
use std::fs;
use std::path::PathBuf;

struct CurrentDirGuard(PathBuf);

impl Drop for CurrentDirGuard {
    fn drop(&mut self) {
        let _ = env::set_current_dir(&self.0);
    }
}

fn write_member(dir: &str, toml_body: &str) {
    fs::create_dir_all(dir).unwrap();
    fs::write(format!("{dir}/Cargo.toml"), toml_body).unwrap();
}

#[test]
fn test_check_profiles_rejects_unprefixed_peer_tier3_and_intra_pure01_upward_edges() {
    let _lock = crate::DIR_LOCK.lock().unwrap();
    let temp_dir = TempTestDir::new("profile_unprefixed_tier3_and_pure01");
    let _cwd_guard = CurrentDirGuard(env::current_dir().unwrap());
    env::set_current_dir(&*temp_dir).unwrap();

    let members = [
        "crates/01_pure/oxidize_core",
        "crates/01_pure/math_commons",
        "crates/03_domains/astro_sim",
        "crates/03_domains/fluid_sim",
    ];
    fs::write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/01_pure/oxidize_core\", \"crates/01_pure/math_commons\", \"crates/03_domains/astro_sim\", \"crates/03_domains/fluid_sim\"]\n[workspace.package]\nversion = \"0.4.0\"\n[profile.release]\noverflow-checks = true\n",
    )
    .unwrap();
    write_member(
        "crates/01_pure/oxidize_core",
        "[package]\nname = \"oxidize_core\"\nversion = \"0.1.0\"\n[package.metadata.oxidize]\ntier = \"01_pure\"\nrelease_role = \"internal\"\n[dependencies]\nmath_commons = { path = \"../math_commons\" }\n[lints]\nworkspace = true\n",
    );
    write_member(
        "crates/01_pure/math_commons",
        "[package]\nname = \"math_commons\"\nversion.workspace = true\n[package.metadata.oxidize]\ntier = \"01_pure\"\nrelease_role = \"release\"\n[lints]\nworkspace = true\n",
    );
    write_member(
        "crates/03_domains/astro_sim",
        "[package]\nname = \"astro_sim\"\nversion.workspace = true\n[package.metadata.oxidize]\ntier = \"03_domains\"\nrelease_role = \"release\"\n[lints]\nworkspace = true\n",
    );
    write_member(
        "crates/03_domains/fluid_sim",
        "[package]\nname = \"fluid_sim\"\nversion.workspace = true\n[package.metadata.oxidize]\ntier = \"03_domains\"\nrelease_role = \"release\"\n[dependencies]\nastro_sim = { path = \"../astro_sim\" }\n[lints]\nworkspace = true\n",
    );

    let model = WorkspaceManifestModel::load(Path::new(".")).unwrap();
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
    assert!(!check_profiles(&members, false));
}

#[test]
fn test_check_profiles_rejects_vendored_bounds_and_dev_build_cycles() {
    let _lock = crate::DIR_LOCK.lock().unwrap();
    let temp_dir = TempTestDir::new("profile_vendored_and_dev_cycles");
    let _cwd_guard = CurrentDirGuard(env::current_dir().unwrap());
    env::set_current_dir(&*temp_dir).unwrap();

    let members = [
        "crates/00_foundation/k_a",
        "crates/00_foundation/k_b",
        "crates/03_domains/domain_physics",
        "crates/04_bindings/egui_plot",
    ];
    fs::write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/00_foundation/k_a\", \"crates/00_foundation/k_b\", \"crates/03_domains/domain_physics\", \"crates/04_bindings/egui_plot\"]\n[workspace.package]\nversion = \"0.4.0\"\n[patch.crates-io]\negui_plot = { path = \"crates/04_bindings/egui_plot\" }\n[profile.release]\noverflow-checks = true\n",
    )
    .unwrap();
    write_member(
        "crates/00_foundation/k_a",
        "[package]\nname = \"k_a\"\nversion = \"0.1.0\"\n[package.metadata.oxidize]\ntier = \"00_foundation\"\nrelease_role = \"internal\"\n[dependencies]\nk_b = { path = \"../k_b\" }\n[lints]\nworkspace = true\n",
    );
    write_member(
        "crates/00_foundation/k_b",
        "[package]\nname = \"k_b\"\nversion = \"0.1.0\"\n[package.metadata.oxidize]\ntier = \"00_foundation\"\nrelease_role = \"internal\"\n[build-dependencies]\nk_a = { path = \"../k_a\" }\n[lints]\nworkspace = true\n",
    );
    write_member(
        "crates/03_domains/domain_physics",
        "[package]\nname = \"domain_physics\"\nversion.workspace = true\n[package.metadata.oxidize]\ntier = \"03_domains\"\nrelease_role = \"release\"\n[dependencies]\negui_plot = { path = \"../../04_bindings/egui_plot\" }\n[lints]\nworkspace = true\n",
    );
    write_member(
        "crates/04_bindings/egui_plot",
        "[package]\nname = \"egui_plot\"\nversion = \"0.34.1\"\n[package.metadata.oxidize]\ntier = \"04_bindings\"\nrelease_role = \"vendored\"\n[dev-dependencies]\ndomain_physics = { path = \"../../03_domains/domain_physics\" }\n[lints.rust]\nmissing_docs = \"warn\"\n[lints.clippy]\ntoo_many_lines = \"deny\"\ncognitive_complexity = \"deny\"\n",
    );

    let model = WorkspaceManifestModel::load(Path::new(".")).unwrap();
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
    assert!(!check_profiles(&members, false));
}
