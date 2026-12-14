use super::*;
use crate::utils::test_utils::TempTestDir;
use std::fs;

fn seed_agpl_license(dir: &Path) {
    fs::write(
        dir.join("LICENSE"),
        "GNU AFFERO GENERAL PUBLIC LICENSE\nVersion 3, 19 November 2007\n",
    )
    .unwrap();
}

#[test]
fn test_check_profiles_rejects_inline_external_version_and_missing_license() {
    let temp_dir = TempTestDir::new("unified_verification_manifest_policy");

    fs::write(
        temp_dir.join("Cargo.toml"),
        concat!(
            "[workspace]\nmembers = [\"member1\"]\n",
            "[workspace.package]\nversion = \"0.5.0\"\nlicense = \"AGPL-3.0-or-later\"\n",
            "[workspace.dependencies]\nserde = { version = \"1.0\", features = [\"derive\"] }\n",
            "[profile.release]\noverflow-checks = true\n"
        ),
    )
    .unwrap();
    seed_agpl_license(&temp_dir);
    fs::create_dir_all(temp_dir.join("member1")).unwrap();

    // Missing [package].license must fail closed.
    fs::write(
        temp_dir.join("member1/Cargo.toml"),
        "[package]\nname = \"member1\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n",
    )
    .unwrap();
    assert!(
        !check_profiles_in_dir(&temp_dir, &["member1"], false),
        "check_profiles must fail closed when [package].license is missing"
    );

    // Inline external version must fail closed.
    fs::write(
        temp_dir.join("member1/Cargo.toml"),
        concat!(
            "[package]\nname = \"member1\"\nversion = \"0.1.0\"\nlicense.workspace = true\n",
            "[dependencies]\nserde = \"1.0\"\n",
            "[lints]\nworkspace = true\n"
        ),
    )
    .unwrap();
    assert!(
        !check_profiles_in_dir(&temp_dir, &["member1"], false),
        "check_profiles must fail closed on inline external versions"
    );

    // Redundant feature already enabled in root [workspace.dependencies] must fail closed.
    fs::write(
        temp_dir.join("member1/Cargo.toml"),
        concat!(
            "[package]\nname = \"member1\"\nversion = \"0.1.0\"\nlicense.workspace = true\n",
            "[dependencies]\nserde = { workspace = true, features = [\"derive\"] }\n",
            "[lints]\nworkspace = true\n"
        ),
    )
    .unwrap();
    assert!(
        !check_profiles_in_dir(&temp_dir, &["member1"], false),
        "check_profiles must fail closed on redundant workspace dependency features"
    );

    // Properly inherited license and external dependency pass.
    fs::write(
        temp_dir.join("member1/Cargo.toml"),
        concat!(
            "[package]\nname = \"member1\"\nversion = \"0.1.0\"\nlicense.workspace = true\n",
            "[dependencies]\nserde = { workspace = true }\n",
            "[lints]\nworkspace = true\n"
        ),
    )
    .unwrap();
    assert!(check_profiles_in_dir(&temp_dir, &["member1"], false));
}

fn seed_discovery_workspace(temp_dir: &TempTestDir) {
    fs::write(
        temp_dir.join("Cargo.toml"),
        concat!(
            "[workspace]\nmembers = [\"core_internal\", \"release_crate\"]\n",
            "[workspace.package]\nversion = \"0.5.0\"\nlicense = \"AGPL-3.0-or-later\"\n",
            "repository = \"https://github.com/fderuiter/OxidizeMath\"\n",
            "homepage = \"https://fderuiter.github.io/OxidizeMath/\"\n",
            "documentation = \"https://fderuiter.github.io/OxidizeMath/\"\n",
            "keywords = [\"mathematics\"]\ncategories = [\"mathematics\"]\n",
            "[profile.release]\noverflow-checks = true\n"
        ),
    )
    .unwrap();
    seed_agpl_license(temp_dir);
    fs::create_dir_all(temp_dir.join("core_internal")).unwrap();
    fs::create_dir_all(temp_dir.join("release_crate")).unwrap();
    fs::write(
        temp_dir.join("core_internal/Cargo.toml"),
        concat!(
            "[package]\nname = \"core_internal\"\nversion = \"0.1.0\"\nlicense.workspace = true\n",
            "[package.metadata.oxidize]\nrelease_role = \"internal\"\n",
            "[lints]\nworkspace = true\n"
        ),
    )
    .unwrap();
}

#[test]
fn test_discovery_metadata_and_path_dep_versions_enforced() {
    let temp_dir = TempTestDir::new("unified_verification_discovery_and_path_deps");
    seed_discovery_workspace(&temp_dir);
    let members = ["core_internal", "release_crate"];

    // Missing discovery metadata on release crate must fail.
    fs::write(
        temp_dir.join("release_crate/Cargo.toml"),
        concat!(
            "[package]\nname = \"release_crate\"\nversion.workspace = true\nlicense.workspace = true\n",
            "[package.metadata.oxidize]\nrelease_role = \"release\"\n",
            "[dependencies]\ncore_internal = { version = \"0.1.0\", path = \"../core_internal\" }\n",
            "[lints]\nworkspace = true\n"
        ),
    )
    .unwrap();
    assert!(!check_profiles_in_dir(&temp_dir, &members, false));

    let complete_pkg = concat!(
        "[package]\nname = \"release_crate\"\nversion.workspace = true\nlicense.workspace = true\n",
        "description = \"Test release crate\"\nreadme = \"README.md\"\n",
        "repository.workspace = true\nhomepage.workspace = true\ndocumentation.workspace = true\n",
        "keywords.workspace = true\ncategories.workspace = true\n",
        "[package.metadata.oxidize]\nrelease_role = \"release\"\n",
    );

    // Unversioned or mismatched path dependency must fail.
    for bad_dep in [
        "{ path = \"../core_internal\" }",
        "{ version = \"0.5.0\", path = \"../core_internal\" }",
    ] {
        fs::write(
            temp_dir.join("release_crate/Cargo.toml"),
            format!("{complete_pkg}[dependencies]\ncore_internal = {bad_dep}\n[lints]\nworkspace = true\n"),
        )
        .unwrap();
        assert!(!check_profiles_in_dir(&temp_dir, &members, false));
    }

    // Complete metadata + matching path dep version passes (dev-dep path without version is allowed).
    fs::write(
        temp_dir.join("release_crate/Cargo.toml"),
        format!("{complete_pkg}[dependencies]\ncore_internal = {{ version = \"0.1.0\", path = \"../core_internal\" }}\n[dev-dependencies]\ncore_internal = {{ path = \"../core_internal\" }}\n[lints]\nworkspace = true\n"),
    )
    .unwrap();
    assert!(check_profiles_in_dir(&temp_dir, &members, false));
}

#[test]
fn test_polyglot_version_sync_enforced() {
    let temp_dir = TempTestDir::new("unified_verification_polyglot_version_sync");
    fs::write(
        temp_dir.join("Cargo.toml"),
        concat!(
            "[workspace]\nmembers = [\"member1\"]\n",
            "[workspace.package]\nversion = \"0.5.0\"\nlicense = \"AGPL-3.0-or-later\"\n",
            "[profile.release]\noverflow-checks = true\n"
        ),
    )
    .unwrap();
    fs::create_dir_all(temp_dir.join("member1")).unwrap();
    fs::write(
        temp_dir.join("member1/Cargo.toml"),
        "[package]\nname = \"member1\"\nversion = \"0.1.0\"\nlicense.workspace = true\n[lints]\nworkspace = true\n",
    )
    .unwrap();

    seed_agpl_license(&temp_dir);
    fs::create_dir_all(temp_dir.join("crates/04_bindings/oxidize_wasm")).unwrap();
    fs::create_dir_all(temp_dir.join("crates/04_bindings/oxidize_py")).unwrap();
    fs::create_dir_all(temp_dir.join("bindings/julia/OxidizeMath.jl")).unwrap();
    fs::create_dir_all(temp_dir.join("bindings/r/oxidizemath")).unwrap();

    fs::write(
        temp_dir.join("crates/04_bindings/oxidize_wasm/package.json"),
        "{\"name\": \"@oxidizemath/wasm\", \"version\": \"0.5.0\"}\n",
    )
    .unwrap();
    fs::write(
        temp_dir.join("crates/04_bindings/oxidize_py/pyproject.toml"),
        "[project]\nname = \"oxidize-py\"\nversion = \"0.5.0\"\n",
    )
    .unwrap();
    fs::write(
        temp_dir.join("bindings/julia/OxidizeMath.jl/Project.toml"),
        "name = \"OxidizeMath\"\nversion = \"0.5.0\"\n",
    )
    .unwrap();
    fs::write(
        temp_dir.join("bindings/r/oxidizemath/DESCRIPTION"),
        "Package: oxidizemath\nVersion: 0.5.0\n",
    )
    .unwrap();

    assert!(check_profiles_in_dir(&temp_dir, &["member1"], false));

    // Drifted package.json version must fail.
    fs::write(
        temp_dir.join("crates/04_bindings/oxidize_wasm/package.json"),
        "{\"name\": \"@oxidizemath/wasm\", \"version\": \"0.4.0\"}\n",
    )
    .unwrap();
    assert!(!check_profiles_in_dir(&temp_dir, &["member1"], false));
}

#[test]
fn test_member_license_files_and_include_paths_fail_closed() {
    let temp_dir = TempTestDir::new("unified_verification_license_files");
    fs::write(
        temp_dir.join("Cargo.toml"),
        "[workspace]\nmembers = [\"member1\"]\n[workspace.package]\nversion = \"0.5.0\"\nlicense = \"AGPL-3.0-or-later\"\n[profile.release]\noverflow-checks = true\n",
    )
    .unwrap();
    fs::create_dir_all(temp_dir.join("member1")).unwrap();
    let member_toml = temp_dir.join("member1/Cargo.toml");
    fs::write(
        &member_toml,
        "[package]\nname = \"member1\"\nversion = \"0.1.0\"\nlicense.workspace = true\n[lints]\nworkspace = true\n",
    )
    .unwrap();

    // Missing root LICENSE for AGPL-3.0-or-later must fail closed.
    assert!(!check_profiles_in_dir(&temp_dir, &["member1"], false));

    // Adding AGPL root LICENSE makes inherited license pass.
    seed_agpl_license(&temp_dir);
    assert!(check_profiles_in_dir(&temp_dir, &["member1"], false));

    // Declaring MIT OR Apache-2.0 without matching license text files must fail closed.
    fs::write(
        &member_toml,
        "[package]\nname = \"member1\"\nversion = \"0.1.0\"\nlicense = \"MIT OR Apache-2.0\"\n[lints]\nworkspace = true\n",
    )
    .unwrap();
    assert!(!check_profiles_in_dir(&temp_dir, &["member1"], false));

    // Broken package.include license path must fail closed; existing local path passes.
    fs::write(
        &member_toml,
        "[package]\nname = \"member1\"\nversion = \"0.1.0\"\nlicense.workspace = true\ninclude = [\"../../../LICENSE-MIT\", \"Cargo.toml\"]\n[lints]\nworkspace = true\n",
    )
    .unwrap();
    assert!(!check_profiles_in_dir(&temp_dir, &["member1"], false));

    fs::write(temp_dir.join("member1/LICENSE-MIT"), "MIT License\n").unwrap();
    fs::write(
        &member_toml,
        "[package]\nname = \"member1\"\nversion = \"0.1.0\"\nlicense.workspace = true\ninclude = [\"LICENSE-MIT\", \"Cargo.toml\"]\n[lints]\nworkspace = true\n",
    )
    .unwrap();
    assert!(check_profiles_in_dir(&temp_dir, &["member1"], false));
}
