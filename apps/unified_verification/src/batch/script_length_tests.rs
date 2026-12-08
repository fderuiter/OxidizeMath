use super::*;
use crate::utils::test_utils::{CurrentDirGuard, TempTestDir};
use std::env;
use std::fs;

#[test]
fn test_staged_length_gate_rejects_oversized_py_sh_mjs_and_ignores_pycache() {
    let _lock = crate::DIR_LOCK.lock().unwrap();
    let tmp = TempTestDir::new("batch_staged_script_lengths");
    let orig = env::current_dir().unwrap();
    let _guard = CurrentDirGuard(orig);
    env::set_current_dir(&*tmp).unwrap();

    fs::create_dir_all("scripts/__pycache__").unwrap();
    fs::write("scripts/oversized.py", "x = 1\n".repeat(501)).unwrap();
    fs::write("scripts/oversized.sh", "echo ok\n".repeat(501)).unwrap();
    fs::write("scripts/oversized.mjs", "const x = 1;\n".repeat(501)).unwrap();
    fs::write("scripts/__pycache__/cached.py", "x = 1\n".repeat(501)).unwrap();
    fs::write("scripts/warn_only.py", "x = 1\n".repeat(450)).unwrap();

    let mut mcache = crate::manifest_cache::ManifestCache::new();
    for bad in [
        "scripts/oversized.py",
        "scripts/oversized.sh",
        "scripts/oversized.mjs",
    ] {
        let staged = vec![bad.to_string()];
        assert!(
            !run_staged_profile_and_length_gates(&staged, &staged, &[], &[], false, &mut mcache),
            "Expected staged length gate to reject {bad}"
        );
    }

    let cached = vec!["scripts/__pycache__/cached.py".to_string()];
    assert!(run_staged_profile_and_length_gates(
        &cached,
        &cached,
        &[],
        &[],
        false,
        &mut mcache
    ));

    let warn_only = vec!["scripts/warn_only.py".to_string()];
    assert!(run_staged_profile_and_length_gates(
        &warn_only,
        &warn_only,
        &[],
        &[],
        false,
        &mut mcache
    ));
}

#[test]
fn test_escalated_staged_length_gate_scans_scripts_dir() {
    let _lock = crate::DIR_LOCK.lock().unwrap();
    let tmp = TempTestDir::new("batch_staged_escalate_scripts");
    let orig = env::current_dir().unwrap();
    let _guard = CurrentDirGuard(orig);
    env::set_current_dir(&*tmp).unwrap();

    fs::create_dir_all("scripts").unwrap();
    fs::write("scripts/oversized.py", "x = 1\n".repeat(501)).unwrap();

    let mut mcache = crate::manifest_cache::ManifestCache::new();
    let staged = vec!["Cargo.toml".to_string()];
    assert!(
        !run_staged_profile_and_length_gates(&staged, &staged, &[], &[], true, &mut mcache),
        "Expected escalated length gate to scan scripts/ and reject oversized.py"
    );
}
