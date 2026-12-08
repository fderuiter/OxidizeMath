use super::*;
use crate::utils::test_utils::{CurrentDirGuard, TempTestDir};
use std::env;
use std::fs;

#[test]
fn test_check_profiles_rejects_inline_external_version_and_missing_license() {
    let _lock = crate::DIR_LOCK.lock().unwrap();
    let temp_dir = TempTestDir::new("unified_verification_manifest_policy");
    let _cwd_guard = CurrentDirGuard(env::current_dir().unwrap());
    env::set_current_dir(&*temp_dir).unwrap();

    fs::write(
        "Cargo.toml",
        concat!(
            "[workspace]\nmembers = [\"member1\"]\n",
            "[workspace.package]\nversion = \"0.5.0\"\nlicense = \"AGPL-3.0-or-later\"\n",
            "[workspace.dependencies]\nserde = { version = \"1.0\", features = [\"derive\"] }\n",
            "[profile.release]\noverflow-checks = true\n"
        ),
    )
    .unwrap();
    fs::create_dir_all("member1").unwrap();

    // Missing [package].license must fail closed.
    fs::write(
        "member1/Cargo.toml",
        "[package]\nname = \"member1\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n",
    )
    .unwrap();
    assert!(
        !check_profiles(&["member1"], false),
        "check_profiles must fail closed when [package].license is missing"
    );

    // Inline external version must fail closed.
    fs::write(
        "member1/Cargo.toml",
        concat!(
            "[package]\nname = \"member1\"\nversion = \"0.1.0\"\nlicense.workspace = true\n",
            "[dependencies]\nserde = \"1.0\"\n",
            "[lints]\nworkspace = true\n"
        ),
    )
    .unwrap();
    assert!(
        !check_profiles(&["member1"], false),
        "check_profiles must fail closed on inline external versions"
    );

    // Redundant feature already enabled in root [workspace.dependencies] must fail closed.
    fs::write(
        "member1/Cargo.toml",
        concat!(
            "[package]\nname = \"member1\"\nversion = \"0.1.0\"\nlicense.workspace = true\n",
            "[dependencies]\nserde = { workspace = true, features = [\"derive\"] }\n",
            "[lints]\nworkspace = true\n"
        ),
    )
    .unwrap();
    assert!(
        !check_profiles(&["member1"], false),
        "check_profiles must fail closed on redundant workspace dependency features"
    );

    // Properly inherited license and external dependency pass.
    fs::write(
        "member1/Cargo.toml",
        concat!(
            "[package]\nname = \"member1\"\nversion = \"0.1.0\"\nlicense.workspace = true\n",
            "[dependencies]\nserde = { workspace = true }\n",
            "[lints]\nworkspace = true\n"
        ),
    )
    .unwrap();
    assert!(check_profiles(&["member1"], false));
}
