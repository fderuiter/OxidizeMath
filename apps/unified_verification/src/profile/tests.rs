use super::*;
use crate::utils::test_utils::{CurrentDirGuard, TempTestDir};
use std::env;
use std::fs;

#[test]
fn test_member_shadowing_failure() {
    let _lock = crate::DIR_LOCK.lock().unwrap();
    let temp_dir = TempTestDir::new("unified_verification_profile_shadow");
    let _cwd_guard = CurrentDirGuard(env::current_dir().unwrap());
    env::set_current_dir(&*temp_dir).unwrap();

    fs::write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"member1\"]\n[profile.release]\noverflow-checks = true\n",
    )
    .unwrap();

    fs::create_dir_all("member1").unwrap();
    fs::write(
        "member1/Cargo.toml",
        "[package]\nname = \"member1\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n\n[profile.release]\noverflow-checks = false\n",
    )
    .unwrap();

    let passed = check_profiles(&["member1"], false);
    assert!(
        !passed,
        "Linting should fail when member crate shadows [profile.release]"
    );
}

#[test]
fn test_member_lints_inheritance_enforced() {
    let _lock = crate::DIR_LOCK.lock().unwrap();
    let temp_dir = TempTestDir::new("unified_verification_profile_lints");
    let _cwd_guard = CurrentDirGuard(env::current_dir().unwrap());
    env::set_current_dir(&*temp_dir).unwrap();

    fs::write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"member1\", \"egui_plot\"]\n[profile.release]\noverflow-checks = true\n",
    )
    .unwrap();

    fs::create_dir_all("member1").unwrap();
    fs::write(
        "member1/Cargo.toml",
        "[package]\nname = \"member1\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    assert!(
        !check_profiles(&["member1"], false),
        "check_profiles must reject member Cargo.toml missing [lints] workspace = true"
    );

    fs::write(
        "member1/Cargo.toml",
        "[package]\nname = \"member1\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n",
    )
    .unwrap();
    assert!(check_profiles(&["member1"], false));

    fs::create_dir_all("egui_plot").unwrap();
    fs::write(
        "egui_plot/Cargo.toml",
        "[package]\nname = \"egui_plot\"\nversion = \"0.34.0\"\n\n[lints.rust]\nmissing_docs = \"warn\"\n[lints.clippy]\ntoo_many_lines = \"deny\"\n",
    )
    .unwrap();
    assert!(check_profiles(&["member1", "egui_plot"], false));
}

#[test]
fn test_check_profiles_subdir_and_missing_manifest_fail_closed() {
    let _lock = crate::DIR_LOCK.lock().unwrap();
    let temp_dir = TempTestDir::new("unified_verification_profile_subdir");
    let _cwd_guard = CurrentDirGuard(env::current_dir().unwrap());

    fs::write(
        temp_dir.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/m1\", \"crates/m2\"]\n[profile.release]\noverflow-checks = true\n",
    )
    .unwrap();
    fs::create_dir_all(temp_dir.join("crates/m1")).unwrap();
    fs::create_dir_all(temp_dir.join("crates/m2")).unwrap();
    fs::write(
        temp_dir.join("crates/m1/Cargo.toml"),
        "[package]\nname = \"m1\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n",
    )
    .unwrap();
    fs::write(
        temp_dir.join("crates/m2/Cargo.toml"),
        "[package]\nname = \"m2\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();

    env::set_current_dir(&*temp_dir).unwrap();
    assert!(!check_profiles(&["crates/m1", "crates/m2"], false));
    assert!(!check_profiles(&["crates/m1", "crates/missing"], false));

    env::set_current_dir(temp_dir.join("crates/m1")).unwrap();
    assert!(!check_profiles(&["crates/m1", "crates/m2"], false));
    assert!(!check_profiles(&["crates/m1", "crates/missing"], false));

    fs::write(
        temp_dir.join("crates/m2/Cargo.toml"),
        "[package]\nname = \"m2\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n",
    )
    .unwrap();
    assert!(check_profiles(&["crates/m1", "crates/m2"], false));
}

#[test]
fn test_auto_fix_invalidates_cached_root_and_member_manifests() {
    let _lock = crate::DIR_LOCK.lock().unwrap();
    let temp_dir = TempTestDir::new("unified_verification_profile_autofix");
    let _cwd_guard = CurrentDirGuard(env::current_dir().unwrap());
    env::set_current_dir(&*temp_dir).unwrap();

    fs::write("Cargo.toml", "[workspace]\nmembers = [\"crates/m1\"]\n").unwrap();
    fs::create_dir_all("crates/m1").unwrap();
    fs::write(
        "crates/m1/Cargo.toml",
        "[package]\nname = \"m1\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n\n[profile.release]\noverflow-checks = false\n",
    )
    .unwrap();

    let mut cache = ManifestCache::new();
    assert!(cache.get_or_load(Path::new("Cargo.toml")).is_ok());
    assert!(cache.get_or_load(Path::new("crates/m1/Cargo.toml")).is_ok());

    assert!(check_profiles_with_cache(&["crates/m1"], true, &mut cache));
    assert!(!cache.contains(Path::new("Cargo.toml")));
    assert!(!cache.contains(Path::new("crates/m1/Cargo.toml")));
    assert!(check_profiles_with_cache(&["crates/m1"], false, &mut cache));
}

fn write_synthetic_root(ver_line: &str) {
    fs::write(
        "Cargo.toml",
        format!(
            "[workspace]\nmembers = [\"math_explorer\", \"math_explorer_gui\", \"crates/pure_math\", \"crates/oxidize_core\", \"egui_plot\"]\n{ver_line}\n[patch.crates-io]\negui_plot = {{ path = \"egui_plot\" }}\n[profile.release]\noverflow-checks = true\n"
        ),
    )
    .unwrap();
}

fn write_synthetic_readme(badge_ver: &str, dep_ver: &str) {
    fs::write(
        "README.md",
        format!(
            "# Math Explorer\n![Version](https://img.shields.io/badge/version-{badge_ver}-blue.svg)\n```toml\n[dependencies]\nmath_explorer = {{ version = \"{dep_ver}\", features = [\"physics\"] }}\n```\n"
        ),
    )
    .unwrap();
}

fn seed_synthetic_version_workspace() {
    for dir in [
        "math_explorer",
        "math_explorer_gui",
        "crates/pure_math",
        "crates/oxidize_core",
        "egui_plot",
    ] {
        fs::create_dir_all(dir).unwrap();
    }
    write_synthetic_root("[workspace.package]\nversion = \"0.4.0\"");
    write_synthetic_readme("0.4.0", "0.4.0");
    fs::write(
        "math_explorer/Cargo.toml",
        "[package]\nname = \"math_explorer\"\nversion.workspace = true\n\n[package.metadata.oxidize]\nrelease_role = \"release\"\n\n[lints]\nworkspace = true\n",
    )
    .unwrap();
    fs::write(
        "math_explorer_gui/Cargo.toml",
        "[package]\nname = \"math_explorer_gui\"\nversion.workspace = true\n\n[package.metadata.oxidize]\nrelease_role = \"release\"\n\n[package.metadata.packager]\nproduct-name = \"Math Explorer\"\n\n[lints]\nworkspace = true\n",
    )
    .unwrap();
    fs::write(
        "crates/pure_math/Cargo.toml",
        "[package]\nname = \"pure_math\"\nversion.workspace = true\n\n[package.metadata.oxidize]\nrelease_role = \"release\"\n\n[lints]\nworkspace = true\n",
    )
    .unwrap();
    fs::write(
        "crates/oxidize_core/Cargo.toml",
        "[package]\nname = \"oxidize_core\"\nversion = \"0.1.0\"\n\n[package.metadata.oxidize]\nrelease_role = \"internal\"\n\n[lints]\nworkspace = true\n",
    )
    .unwrap();
    fs::write(
        "egui_plot/Cargo.toml",
        "[package]\nname = \"egui_plot\"\nversion = \"0.34.1\"\n\n[lints.rust]\nmissing_docs = \"warn\"\n[lints.clippy]\ntoo_many_lines = \"deny\"\n",
    )
    .unwrap();
}

#[test]
fn test_workspace_version_inheritance_packager_override_and_readme_sync() {
    let _lock = crate::DIR_LOCK.lock().unwrap();
    let temp_dir = TempTestDir::new("unified_verification_profile_versions");
    let _cwd_guard = CurrentDirGuard(env::current_dir().unwrap());
    env::set_current_dir(&*temp_dir).unwrap();
    seed_synthetic_version_workspace();

    let members = [
        "math_explorer",
        "math_explorer_gui",
        "crates/pure_math",
        "crates/oxidize_core",
        "egui_plot",
    ];
    assert!(check_profiles(&members, false));

    // Hardcoded release crate version must fail
    fs::write(
        "crates/pure_math/Cargo.toml",
        "[package]\nname = \"pure_math\"\nversion = \"0.4.0\"\n\n[lints]\nworkspace = true\n",
    )
    .unwrap();
    assert!(!check_profiles(&members, false));
    fs::write(
        "crates/pure_math/Cargo.toml",
        "[package]\nname = \"pure_math\"\nversion.workspace = true\n\n[lints]\nworkspace = true\n",
    )
    .unwrap();

    // Duplicate [package.metadata.packager].version must fail
    fs::write(
        "math_explorer_gui/Cargo.toml",
        "[package]\nname = \"math_explorer_gui\"\nversion.workspace = true\n\n[package.metadata.packager]\nversion = \"0.4.0\"\n\n[lints]\nworkspace = true\n",
    )
    .unwrap();
    assert!(!check_profiles(&members, false));
    fs::write(
        "math_explorer_gui/Cargo.toml",
        "[package]\nname = \"math_explorer_gui\"\nversion.workspace = true\n\n[package.metadata.packager]\nproduct-name = \"Math Explorer\"\n\n[lints]\nworkspace = true\n",
    )
    .unwrap();

    // README badge or dependency version drift, missing root version, or WiX bounds violations must fail
    for (badge, dep) in [("0.3.0", "0.4.0"), ("0.4.0", "0.3.0")] {
        write_synthetic_readme(badge, dep);
        assert!(!check_profiles(&members, false));
    }
    write_synthetic_readme("0.4.0", "0.4.0");
    for bad_root in [
        "",
        "[workspace.package]\nversion = \"0.4.0+build.1\"",
        "[workspace.package]\nversion = \"256.0.0\"",
    ] {
        write_synthetic_root(bad_root);
        assert!(!check_profiles(&members, false));
    }

    // Pre-release workspace version with shields.io '--' hyphen escaping must pass
    write_synthetic_root("[workspace.package]\nversion = \"0.5.0-rc.1\"");
    write_synthetic_readme("0.5.0--rc.1", "0.5.0-rc.1");
    assert!(check_profiles(&members, false));
}

#[test]
fn test_member_dev_and_test_shadowing_rejected_and_autofixed() {
    let _lock = crate::DIR_LOCK.lock().unwrap();
    let temp_dir = TempTestDir::new("unified_verification_profile_dev_test");
    let _cwd_guard = CurrentDirGuard(env::current_dir().unwrap());
    env::set_current_dir(&*temp_dir).unwrap();

    fs::write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/m_dev\", \"crates/m_test\"]\n[profile.release]\noverflow-checks = true\n",
    )
    .unwrap();
    fs::create_dir_all("crates/m_dev").unwrap();
    fs::create_dir_all("crates/m_test").unwrap();

    fs::write(
        "crates/m_dev/Cargo.toml",
        "[package]\nname = \"m_dev\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n\n[profile.dev]\nopt-level = 1\n\n[profile.dev.package.\"*\"]\nopt-level = 3\n",
    )
    .unwrap();
    fs::write(
        "crates/m_test/Cargo.toml",
        "[package]\nname = \"m_test\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n\n[profile.test]\nopt-level = 1\n",
    )
    .unwrap();

    assert!(
        !check_profiles(&["crates/m_dev"], false),
        "check_profiles must reject member [profile.dev] override"
    );
    assert!(
        !check_profiles(&["crates/m_test"], false),
        "check_profiles must reject member [profile.test] override"
    );

    let mut cache = ManifestCache::new();
    assert!(check_profiles_with_cache(
        &["crates/m_dev", "crates/m_test"],
        true,
        &mut cache
    ));
    assert!(check_profiles_with_cache(
        &["crates/m_dev", "crates/m_test"],
        false,
        &mut cache
    ));
}

#[test]
fn test_workspace_root_dev_and_test_profiles_configured() {
    let root_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.toml");
    let raw = fs::read_to_string(&root_path).expect("read workspace Cargo.toml");
    let parsed: Value = toml::from_str(&raw).expect("parse workspace Cargo.toml");
    let profile = parsed.get("profile").expect("root [profile] table");

    for name in ["dev", "test"] {
        let section = profile
            .get(name)
            .unwrap_or_else(|| panic!("[profile.{name}]"));
        assert_eq!(
            section.get("opt-level").and_then(Value::as_integer),
            Some(0)
        );
        assert_eq!(
            section.get("debug").and_then(Value::as_str),
            Some("line-tables-only")
        );
        let star = section
            .get("package")
            .and_then(|p| p.get("*"))
            .unwrap_or_else(|| panic!("[profile.{name}.package.\"*\"]"));
        assert_eq!(star.get("opt-level").and_then(Value::as_integer), Some(2));
        assert_eq!(star.get("debug").and_then(Value::as_bool), Some(false));
    }

    let release = profile.get("release").expect("[profile.release]");
    assert_eq!(
        release.get("opt-level").and_then(Value::as_integer),
        Some(3)
    );
    assert_eq!(
        release.get("overflow-checks").and_then(Value::as_bool),
        Some(true)
    );
    assert_eq!(release.get("lto").and_then(Value::as_bool), Some(true));
    assert_eq!(
        release.get("codegen-units").and_then(Value::as_integer),
        Some(1)
    );
    assert_eq!(release.get("strip").and_then(Value::as_bool), Some(true));
    assert_eq!(release.get("panic").and_then(Value::as_str), Some("abort"));

    let wasm_release = profile.get("wasm-release").expect("[profile.wasm-release]");
    assert_eq!(
        wasm_release.get("inherits").and_then(Value::as_str),
        Some("release")
    );
    assert_eq!(
        wasm_release.get("opt-level").and_then(Value::as_str),
        Some("z")
    );
    assert_ne!(
        wasm_release.get("overflow-checks").and_then(Value::as_bool),
        Some(false)
    );
}

#[test]
fn test_wasm_release_profile_inheritance_and_member_override_ban() {
    let _lock = crate::DIR_LOCK.lock().unwrap();
    let temp_dir = TempTestDir::new("unified_verification_wasm_release_profile");
    let _cwd_guard = CurrentDirGuard(env::current_dir().unwrap());
    env::set_current_dir(&*temp_dir).unwrap();

    fs::create_dir_all("crates/oxidize_wasm").unwrap();
    fs::write(
        "crates/oxidize_wasm/Cargo.toml",
        "[package]\nname = \"oxidize_wasm\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n",
    )
    .unwrap();

    // Missing [profile.wasm-release] when oxidize_wasm is present must fail
    fs::write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/oxidize_wasm\"]\n[profile.release]\nopt-level = 3\noverflow-checks = true\n",
    )
    .unwrap();
    assert!(!check_profiles(&["crates/oxidize_wasm"], false));

    // Invalid inherits, opt-level, or overflow-checks on [profile.wasm-release] must fail
    for bad_wasm in [
        "[profile.wasm-release]\ninherits = \"dev\"\nopt-level = \"z\"\n",
        "[profile.wasm-release]\ninherits = \"release\"\nopt-level = 3\n",
        "[profile.wasm-release]\ninherits = \"release\"\nopt-level = \"z\"\noverflow-checks = false\n",
    ] {
        fs::write(
            "Cargo.toml",
            format!(
                "[workspace]\nmembers = [\"crates/oxidize_wasm\"]\n[profile.release]\nopt-level = 3\noverflow-checks = true\n{bad_wasm}"
            ),
        )
        .unwrap();
        assert!(!check_profiles(&["crates/oxidize_wasm"], false));
    }

    // Valid root [profile.release] + [profile.wasm-release] passes, while member [profile.wasm-release] fails and autofixes
    fs::write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/oxidize_wasm\"]\n[profile.release]\nopt-level = 3\noverflow-checks = true\n[profile.wasm-release]\ninherits = \"release\"\nopt-level = \"z\"\n",
    )
    .unwrap();
    assert!(check_profiles(&["crates/oxidize_wasm"], false));

    fs::write(
        "crates/oxidize_wasm/Cargo.toml",
        "[package]\nname = \"oxidize_wasm\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n\n[profile.wasm-release]\nopt-level = 3\n\n[profile.wasm-release.package.\"*\"]\nopt-level = 2\n",
    )
    .unwrap();
    assert!(!check_profiles(&["crates/oxidize_wasm"], false));

    let mut cache = ManifestCache::new();
    assert!(check_profiles_with_cache(
        &["crates/oxidize_wasm"],
        true,
        &mut cache
    ));
    assert!(check_profiles_with_cache(
        &["crates/oxidize_wasm"],
        false,
        &mut cache
    ));
}

#[test]
fn test_cross_domain_dependency_ban_rejects_sibling_domain_edges() {
    let _lock = crate::DIR_LOCK.lock().unwrap();
    let temp_dir = TempTestDir::new("unified_verification_cross_domain_ban");
    let _cwd_guard = CurrentDirGuard(env::current_dir().unwrap());
    env::set_current_dir(&*temp_dir).unwrap();

    fs::write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/01_pure/pure_math\", \"crates/03_domains/domain_applied\", \"crates/03_domains/domain_physics\"]\n[workspace.package]\nversion = \"0.4.0\"\n[profile.release]\noverflow-checks = true\n",
    )
    .unwrap();
    for dir in [
        "crates/01_pure/pure_math",
        "crates/03_domains/domain_applied",
        "crates/03_domains/domain_physics",
    ] {
        fs::create_dir_all(dir).unwrap();
    }
    fs::write(
        "crates/01_pure/pure_math/Cargo.toml",
        "[package]\nname = \"pure_math\"\nversion.workspace = true\n[package.metadata.oxidize]\ntier = \"01_pure\"\nrelease_role = \"release\"\n[lints]\nworkspace = true\n",
    )
    .unwrap();
    fs::write(
        "crates/03_domains/domain_applied/Cargo.toml",
        "[package]\nname = \"domain_applied\"\nversion.workspace = true\n[package.metadata.oxidize]\ntier = \"03_domains\"\nrelease_role = \"release\"\n[dependencies]\npure_math = { path = \"../../01_pure/pure_math\" }\n[lints]\nworkspace = true\n",
    )
    .unwrap();
    fs::write(
        "crates/03_domains/domain_physics/Cargo.toml",
        "[package]\nname = \"domain_physics\"\nversion.workspace = true\n[package.metadata.oxidize]\ntier = \"03_domains\"\nrelease_role = \"release\"\n[dependencies]\npure_math = { path = \"../../01_pure/pure_math\" }\n[lints]\nworkspace = true\n",
    )
    .unwrap();

    let members = [
        "crates/01_pure/pure_math",
        "crates/03_domains/domain_applied",
        "crates/03_domains/domain_physics",
    ];
    assert!(
        check_profiles(&members, false),
        "domain_* -> pure_math downward dependency must pass"
    );

    fs::write(
        "crates/03_domains/domain_physics/Cargo.toml",
        "[package]\nname = \"domain_physics\"\nversion.workspace = true\n[package.metadata.oxidize]\ntier = \"03_domains\"\nrelease_role = \"release\"\n[dependencies]\npure_math = { path = \"../../01_pure/pure_math\" }\ndomain_applied = { path = \"../domain_applied\" }\n[lints]\nworkspace = true\n",
    )
    .unwrap();
    assert!(
        !check_profiles(&members, false),
        "domain_physics -> domain_applied sibling edge must be rejected"
    );
}
