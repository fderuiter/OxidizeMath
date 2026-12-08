//! Offline synthetic workspace tests confirming fail-closed enforcement for unguarded
//! `extern crate alloc`, non-`serde` `alloc` leaks, and `std` leaks under `alloc`.

use super::discover::{BARE_METAL_TARGET, LeakPolicy};
use super::graph::audit_normal_graph;
use super::probe::{parse_rmeta_artifacts, probe_allocator_free_crate};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static SYNTH_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempWorkspace(PathBuf);

impl TempWorkspace {
    fn new(prefix: &str) -> Self {
        let id = SYNTH_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create synthetic workspace dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_crate(ws: &Path, rel_dir: &str, cargo_toml: &str, lib_rs: &str) {
    let src_dir = ws.join(rel_dir).join("src");
    fs::create_dir_all(&src_dir).expect("create synthetic crate src dir");
    fs::write(ws.join(rel_dir).join("Cargo.toml"), cargo_toml).expect("write Cargo.toml");
    fs::write(src_dir.join("lib.rs"), lib_rs).expect("write src/lib.rs");
}

fn run_bare_metal_check_json(ws: &Path, pkgs: &[&str]) -> BTreeMap<String, PathBuf> {
    let mut args = vec!["check", "--lib", "--target", BARE_METAL_TARGET];
    for pkg in pkgs {
        args.push("-p");
        args.push(pkg);
    }
    args.extend_from_slice(&[
        "--no-default-features",
        "--message-format=json-render-diagnostics",
    ]);
    let output = Command::new("cargo")
        .current_dir(ws)
        .env_remove("CARGO_TARGET_DIR")
        .args(&args)
        .output()
        .expect("run synthetic bare-metal cargo check");
    assert!(
        output.status.success(),
        "cargo check --lib should succeed on sysroot liballoc, stderr:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    parse_rmeta_artifacts(&String::from_utf8_lossy(&output.stdout))
}

#[test]
fn bare_metal_binary_probe_rejects_unguarded_extern_crate_alloc_and_accepts_clean_crate() {
    let ws = TempWorkspace::new("xtask_no_std_probe_synth");
    fs::write(
        ws.path().join("Cargo.toml"),
        "[workspace]\nresolver = \"2\"\nmembers = [\"leaky_alloc\", \"clean_core\"]\n",
    )
    .unwrap();
    write_crate(
        ws.path(),
        "leaky_alloc",
        "[package]\nname = \"leaky_alloc\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
        "#![no_std]\nextern crate alloc;\npub fn make_vec() -> alloc::vec::Vec<u8> { alloc::vec::Vec::new() }\n",
    );
    write_crate(
        ws.path(),
        "clean_core",
        "[package]\nname = \"clean_core\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
        "#![no_std]\npub fn add_one(x: u32) -> u32 { x.wrapping_add(1) }\n",
    );

    let artifacts = run_bare_metal_check_json(ws.path(), &["leaky_alloc", "clean_core"]);
    let leaky_rmeta = artifacts.get("leaky_alloc").expect("leaky_alloc .rmeta");
    let clean_rmeta = artifacts.get("clean_core").expect("clean_core .rmeta");

    let clean_res = probe_allocator_free_crate(
        ws.path(),
        "clean_core",
        "clean_core",
        clean_rmeta,
        "no-default-features",
    );
    assert!(
        clean_res.is_ok(),
        "clean_core should pass probe: {clean_res:?}"
    );

    let leaky_err = probe_allocator_free_crate(
        ws.path(),
        "leaky_alloc",
        "leaky_alloc",
        leaky_rmeta,
        "no-default-features",
    )
    .expect_err("leaky_alloc with unguarded extern crate alloc must fail closed");
    assert!(
        leaky_err.contains("global memory allocator") || leaky_err.contains("global_allocator"),
        "Expected missing global allocator diagnostic, got:\n{leaky_err}"
    );
}

#[test]
fn non_serde_alloc_leak_and_std_leak_under_alloc_fail_closed() {
    let ws = TempWorkspace::new("xtask_no_std_leaks_synth");
    fs::write(
        ws.path().join("Cargo.toml"),
        "[workspace]\nresolver = \"2\"\nmembers = [\"helper\", \"alloc_leaker\", \"std_under_alloc\"]\n",
    )
    .unwrap();
    write_crate(
        ws.path(),
        "helper",
        "[package]\nname = \"helper\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[features]\ndefault = []\nalloc = []\nstd = []\n",
        "#![no_std]\n",
    );
    write_crate(
        ws.path(),
        "alloc_leaker",
        "[package]\nname = \"alloc_leaker\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\nhelper = { path = \"../helper\", features = [\"alloc\"] }\n\n[features]\ndefault = []\n",
        "#![no_std]\n",
    );
    write_crate(
        ws.path(),
        "std_under_alloc",
        "[package]\nname = \"std_under_alloc\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\nhelper = { path = \"../helper\", default-features = false }\n\n[features]\ndefault = []\nalloc = [\"helper/std\"]\n",
        "#![no_std]\n",
    );

    let alloc_err = audit_normal_graph(
        ws.path(),
        "alloc_leaker",
        "no-default-features",
        &["--no-default-features"],
        Some(LeakPolicy::ForbidStdAndAlloc),
    )
    .expect_err("non-serde alloc leak must fail closed");
    assert!(
        alloc_err.contains("alloc_leaker") && alloc_err.contains("`alloc`"),
        "Unexpected alloc leak diagnostic: {alloc_err}"
    );

    let std_err = audit_normal_graph(
        ws.path(),
        "std_under_alloc",
        "alloc",
        &["--no-default-features", "--features", "alloc"],
        Some(LeakPolicy::ForbidStdOnly),
    )
    .expect_err("std leak under alloc must fail closed");
    assert!(
        std_err.contains("std_under_alloc") && std_err.contains("`std`"),
        "Unexpected std leak diagnostic: {std_err}"
    );
}
