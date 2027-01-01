use crate::gates::{resolve_workspace_root, run_cmd_in_path, workspace_wasm};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, exit};

const PINNED_WASM_OPT_DIR: &str = "wasm-opt-version_123";

/// Resolves Binaryen `wasm-opt`, preferring Trunk's cached `version_123` binary before falling back to `PATH`.
#[must_use]
pub fn resolve_wasm_opt_bin() -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        "wasm-opt.exe"
    } else {
        "wasm-opt"
    };
    for root in trunk_cache_roots() {
        let pinned = root.join(PINNED_WASM_OPT_DIR).join("bin").join(exe_name);
        if pinned.is_file() {
            return Some(pinned);
        }
        let direct = root.join(PINNED_WASM_OPT_DIR).join(exe_name);
        if direct.is_file() {
            return Some(direct);
        }
    }
    let path_probe = Command::new(exe_name).arg("--version").output().ok()?;
    path_probe.status.success().then(|| PathBuf::from(exe_name))
}

fn trunk_cache_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(xdg) = env::var("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        roots.push(PathBuf::from(xdg).join("trunk"));
    }
    if let Ok(home) = env::var("HOME")
        && !home.is_empty()
    {
        let home_path = PathBuf::from(home);
        roots.push(home_path.join(".cache").join("trunk"));
        roots.push(home_path.join("Library/Caches/trunk"));
    }
    if let Ok(local_app) = env::var("LOCALAPPDATA")
        && !local_app.is_empty()
    {
        roots.push(PathBuf::from(local_app).join("trunk"));
    }
    roots
}

fn optimize_wasm_sdk_binary(ws_root: &Path, sdk_dir: &Path) {
    let wasm_opt_bin = resolve_wasm_opt_bin().unwrap_or_else(|| {
        eprintln!(
            "Error: Binaryen `wasm-opt` not found in Trunk cache (~/.cache/trunk) or PATH. \
             Install Binaryen or run `trunk build --release` first."
        );
        exit(1);
    });
    let wasm_opt_str = wasm_opt_bin.to_string_lossy().into_owned();
    run_cmd_in_path(
        &wasm_opt_str,
        &[
            "-Oz",
            "--enable-bulk-memory",
            "--enable-nontrapping-float-to-int",
            "--enable-sign-ext",
            "--enable-mutable-globals",
            "-o",
            "target/wasm-sdk-pkg/oxidize_wasm_bg.wasm.opt",
            "target/wasm-sdk-pkg/oxidize_wasm_bg.wasm",
        ],
        ws_root,
    );
    let opt_path = sdk_dir.join("oxidize_wasm_bg.wasm.opt");
    let bg_path = sdk_dir.join("oxidize_wasm_bg.wasm");
    if let Err(err) = fs::rename(&opt_path, &bg_path) {
        eprintln!("Failed to replace {}: {err}", bg_path.display());
        exit(1);
    }
}

fn build_and_verify_wasm_sdk(ws_root: &Path) {
    println!("\n--- Step 2b: Build, Optimize (wasm-opt), and Verify oxidize_wasm SDK Budget ---");
    run_cmd_in_path(
        "cargo",
        &[
            "build",
            "--target",
            "wasm32-unknown-unknown",
            "--profile",
            "wasm-release",
            "-p",
            "oxidize_wasm",
        ],
        ws_root,
    );
    let sdk_dir = ws_root.join("target/wasm-sdk-pkg");
    let _ = fs::remove_dir_all(&sdk_dir);
    if let Err(err) = fs::create_dir_all(&sdk_dir) {
        eprintln!("Failed to create {}: {err}", sdk_dir.display());
        exit(1);
    }
    run_cmd_in_path(
        "wasm-bindgen",
        &[
            "--target",
            "web",
            "--typescript",
            "--out-dir",
            "target/wasm-sdk-pkg",
            "--out-name",
            "oxidize_wasm",
            "target/wasm32-unknown-unknown/wasm-release/oxidize_wasm.wasm",
        ],
        ws_root,
    );
    optimize_wasm_sdk_binary(ws_root, &sdk_dir);
    run_cmd_in_path(
        "bash",
        &[
            "scripts/verify_wasm_budget.sh",
            "--sdk",
            "target/wasm-sdk-pkg",
            "256000",
        ],
        ws_root,
    );
    crate::external_lints::run_wasm_sdk_js_lint_in_dir(ws_root);
}

fn parse_test_wasm_args(args: &[String], caller_cwd: &Path) -> (bool, Option<PathBuf>) {
    let mut skip_build = false;
    let mut screenshot_dir: Option<PathBuf> = None;
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--skip-build" => skip_build = true,
            "--screenshot-dir" if idx + 1 < args.len() => {
                let raw = Path::new(&args[idx + 1]);
                let resolved = if raw.is_absolute() {
                    raw.to_path_buf()
                } else {
                    caller_cwd.join(raw)
                };
                screenshot_dir = Some(resolved);
                idx += 1;
            }
            other => {
                eprintln!("Unknown test-wasm argument: {other}");
                exit(1);
            }
        }
        idx += 1;
    }
    (skip_build, screenshot_dir)
}

pub fn test_wasm(args: &[String]) {
    println!("=== Running WebAssembly Unit Tests & Headless Chromium Smoke Suite ===");
    let caller_cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let (skip_build, screenshot_dir) = parse_test_wasm_args(args, &caller_cwd);
    let ws_root = resolve_workspace_root();

    let wasm_crates = workspace_wasm::discover_wasm_crates(&ws_root).unwrap_or_else(|err| {
        eprintln!("Failed to discover wasm32 workspace crates: {err}");
        exit(1);
    });
    let invocations = workspace_wasm::build_wasm_cargo_test_invocations(&wasm_crates);
    for (step_idx, cargo_args) in invocations.iter().enumerate() {
        println!(
            "\n--- Step 1{}: WASM Workspace Crate Tests ({} crates discovered) ---",
            (b'a' + step_idx as u8) as char,
            wasm_crates.len()
        );
        let arg_refs: Vec<&str> = cargo_args.iter().map(String::as_str).collect();
        run_cmd_in_path("cargo", &arg_refs, &ws_root);
    }

    let gui_rel = workspace_wasm::find_package_member_path_std(&ws_root, "math_explorer_gui")
        .unwrap_or_else(|| "apps/math_explorer_gui".to_string());
    let gui_dist = format!("{gui_rel}/dist");
    let gui_trunk = format!("{gui_rel}/Trunk.toml");
    if !skip_build {
        println!("\n--- Step 2a: Build Release Web Bundle & Verify Budget ---");
        run_cmd_in_path("trunk", &["build", "--release"], &ws_root.join(&gui_rel));
        run_cmd_in_path(
            "bash",
            &["scripts/verify_wasm_budget.sh", &gui_dist],
            &ws_root,
        );
        build_and_verify_wasm_sdk(&ws_root);
    }

    println!("\n--- Step 3: Headless Chromium CSP & Fault-Injection Smoke Checks ---");
    let screenshot_str = screenshot_dir.map(|p| p.to_string_lossy().into_owned());
    let mut smoke_args = vec![
        "scripts/playwright_smoke.py",
        "--dist",
        &gui_dist,
        "--trunk-toml",
        &gui_trunk,
        "--verify-regression-detection",
    ];
    if let Some(dir) = screenshot_str.as_deref() {
        smoke_args.push("--screenshot-dir");
        smoke_args.push(dir);
    }
    run_cmd_in_path(crate::setup::resolve_python_bin(), &smoke_args, &ws_root);
}
