use super::*;
use crate::utils::test_utils::TempTestDir;
use std::fs;

#[test]
fn test_staged_length_gate_rejects_oversized_py_sh_mjs_and_ignores_pycache() {
    let tmp = TempTestDir::new("batch_staged_script_lengths");

    fs::create_dir_all(tmp.join("scripts/__pycache__")).unwrap();
    fs::write(tmp.join("scripts/oversized.py"), "x = 1\n".repeat(501)).unwrap();
    fs::write(tmp.join("scripts/oversized.sh"), "echo ok\n".repeat(501)).unwrap();
    fs::write(tmp.join("scripts/oversized.mjs"), "const x = 1;\n".repeat(501)).unwrap();
    fs::write(
        tmp.join("scripts/__pycache__/cached.py"),
        "x = 1\n".repeat(501),
    )
    .unwrap();
    fs::write(tmp.join("scripts/warn_only.py"), "x = 1\n".repeat(450)).unwrap();

    let mut mcache = crate::manifest_cache::ManifestCache::new();
    for bad in [
        "scripts/oversized.py",
        "scripts/oversized.sh",
        "scripts/oversized.mjs",
    ] {
        let staged = vec![bad.to_string()];
        assert!(
            !run_staged_profile_and_length_gates(
                &tmp,
                &staged,
                &staged,
                &[],
                &[],
                false,
                &mut mcache
            ),
            "Expected staged length gate to reject {bad}"
        );
    }

    let cached = vec!["scripts/__pycache__/cached.py".to_string()];
    assert!(run_staged_profile_and_length_gates(
        &tmp,
        &cached,
        &cached,
        &[],
        &[],
        false,
        &mut mcache
    ));

    let warn_only = vec!["scripts/warn_only.py".to_string()];
    assert!(run_staged_profile_and_length_gates(
        &tmp,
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
    let tmp = TempTestDir::new("batch_staged_escalate_scripts");

    fs::create_dir_all(tmp.join("scripts")).unwrap();
    fs::write(tmp.join("scripts/oversized.py"), "x = 1\n".repeat(501)).unwrap();

    let mut mcache = crate::manifest_cache::ManifestCache::new();
    let staged = vec!["Cargo.toml".to_string()];
    assert!(
        !run_staged_profile_and_length_gates(
            &tmp,
            &staged,
            &staged,
            &[],
            &[],
            true,
            &mut mcache
        ),
        "Expected escalated length gate to scan scripts/ and reject oversized.py"
    );
}
