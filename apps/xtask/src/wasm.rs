use crate::gates::{resolve_workspace_root, run_cmd_in_path, workspace_wasm};
use std::path::{Path, PathBuf};
use std::process::exit;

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
        println!("\n--- Step 2: Build Release Web Bundle & Verify Budget ---");
        run_cmd_in_path("trunk", &["build", "--release"], &ws_root.join(&gui_rel));
        run_cmd_in_path(
            "bash",
            &["scripts/verify_wasm_budget.sh", &gui_dist],
            &ws_root,
        );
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
