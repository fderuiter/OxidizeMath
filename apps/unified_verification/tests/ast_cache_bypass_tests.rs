//! Integration tests verifying `--no-ast-cache` and `OXIDIZE_NO_AST_CACHE` bypass disk cache I/O.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

fn unique_temp_workspace(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "oxidize_ast_cache_cli_{tag}_{}_{}",
        std::process::id(),
        id
    ));
    fs::create_dir_all(&dir).expect("create temp workspace dir");
    dir
}

fn seed_minimal_traceability_workspace(root: &Path) {
    fs::create_dir_all(root.join("crates/demo/src")).unwrap();
    fs::create_dir_all(root.join("papers")).unwrap();
    fs::write(
        root.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/demo\"]\n",
    )
    .unwrap();
    fs::write(
        root.join("crates/demo/Cargo.toml"),
        concat!(
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
            "[package.metadata.oxidize]\ntraceability = true\n",
        ),
    )
    .unwrap();
    fs::write(
        root.join("crates/demo/src/lib.rs"),
        concat!(
            "//! [cite:demo]\n",
            "#[verified]\n",
            "pub fn f() { assert!(true); }\n",
        ),
    )
    .unwrap();
    fs::write(root.join("papers/demo.tex"), "\\section{Demo}\n").unwrap();
    fs::write(
        root.join("traceability.toml"),
        "[links]\ndemo = \"demo.tex\"\n",
    )
    .unwrap();
    fs::write(root.join("verification_whitelist.toml"), "").unwrap();
}

#[test]
fn cli_no_ast_cache_flag_and_env_bypass_skip_disk_cache_io() {
    let ws = unique_temp_workspace("bypass");
    seed_minimal_traceability_workspace(&ws);
    let cache_path = ws.join("target/verification/ast_summary_cache.json");
    let bin = env!("CARGO_BIN_EXE_unified_verification");

    let out_flag = Command::new(bin)
        .current_dir(&ws)
        .args(["traceability", "--no-ast-cache"])
        .output()
        .expect("run unified_verification traceability --no-ast-cache");
    assert!(
        out_flag.status.success(),
        "traceability --no-ast-cache failed: {}",
        String::from_utf8_lossy(&out_flag.stderr)
    );
    assert!(
        !cache_path.exists(),
        "--no-ast-cache must not create ast_summary_cache.json"
    );

    let out_env = Command::new(bin)
        .current_dir(&ws)
        .env("OXIDIZE_NO_AST_CACHE", "1")
        .args(["traceability"])
        .output()
        .expect("run OXIDIZE_NO_AST_CACHE=1 unified_verification traceability");
    assert!(
        out_env.status.success(),
        "OXIDIZE_NO_AST_CACHE=1 traceability failed: {}",
        String::from_utf8_lossy(&out_env.stderr)
    );
    assert!(
        !cache_path.exists(),
        "OXIDIZE_NO_AST_CACHE=1 must not create ast_summary_cache.json"
    );

    let out_default = Command::new(bin)
        .current_dir(&ws)
        .args(["traceability"])
        .output()
        .expect("run unified_verification traceability");
    assert!(
        out_default.status.success(),
        "default traceability failed: {}",
        String::from_utf8_lossy(&out_default.stderr)
    );
    assert!(
        cache_path.is_file(),
        "default traceability must populate ast_summary_cache.json"
    );
    let saved: serde_json::Value = serde_json::from_slice(&fs::read(&cache_path).unwrap()).unwrap();
    assert!(
        saved["extractor_fingerprint"]
            .as_str()
            .is_some_and(|s| s.len() == 64)
    );
    assert!(saved["entries"].get("crates/demo/src/lib.rs").is_some());

    let _ = fs::remove_dir_all(&ws);
}
