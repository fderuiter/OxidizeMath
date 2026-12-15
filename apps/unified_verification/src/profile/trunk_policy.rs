use std::fs;
use std::path::Path;
use toml::Value;

fn check_codegen_option(trunk_path: &Path, opt: &str) -> bool {
    let trimmed = opt.trim();
    if trimmed == "strip" || trimmed == "debuginfo" {
        eprintln!(
            "[!] Trunk.toml policy violation in {}: bare `-C {trimmed}` override is forbidden; inherit [profile.wasm-release] from workspace Cargo.toml",
            trunk_path.display()
        );
        return false;
    }
    let Some((key, val)) = trimmed.split_once('=') else {
        return true;
    };
    let (key, val) = (key.trim(), val.trim());
    if key == "strip" && val != "symbols" {
        eprintln!(
            "[!] Trunk.toml policy violation in {}: `-C strip={val}` weakens workspace [profile.wasm-release] strip = true",
            trunk_path.display()
        );
        return false;
    }
    if key == "debuginfo" && !matches!(val, "0" | "none") {
        eprintln!(
            "[!] Trunk.toml policy violation in {}: `-C debuginfo={val}` weakens workspace [profile.wasm-release] symbol stripping",
            trunk_path.display()
        );
        return false;
    }
    true
}

fn check_trunk_rustflags(trunk_path: &Path, build: &Value) -> bool {
    let Some(rustflags_val) = build.get("rustflags") else {
        return true;
    };
    let Some(items) = rustflags_val.as_array() else {
        eprintln!(
            "[!] Trunk.toml policy violation in {}: [build].rustflags must be an array of strings",
            trunk_path.display()
        );
        return false;
    };
    let mut flags = Vec::with_capacity(items.len());
    for item in items {
        let Some(s) = item.as_str() else {
            eprintln!(
                "[!] Trunk.toml policy violation in {}: [build].rustflags must contain only strings",
                trunk_path.display()
            );
            return false;
        };
        flags.push(s);
    }
    let mut passed = true;
    let mut i = 0;
    while i < flags.len() {
        let flag = flags[i].trim();
        if flag == "-C" {
            if let Some(next) = flags.get(i + 1) {
                if !check_codegen_option(trunk_path, next) {
                    passed = false;
                }
                i += 2;
                continue;
            }
        } else if let Some(rest) = flag.strip_prefix("-C") {
            let opt = rest.trim_start_matches('=');
            if !check_codegen_option(trunk_path, opt) {
                passed = false;
            }
        }
        i += 1;
    }
    passed
}

pub(super) fn check_member_trunk_config(ws_root: &Path, member: &str) -> bool {
    let trunk_path =
        crate::policy_audit::lint_policy::resolve_member_dir_in(ws_root, member).join("Trunk.toml");
    if !trunk_path.is_file() {
        return true;
    }
    let raw = match fs::read_to_string(&trunk_path) {
        Ok(text) => text,
        Err(err) => {
            eprintln!("[!] Failed to read {}: {err}", trunk_path.display());
            return false;
        }
    };
    let parsed: Value = match toml::from_str(&raw) {
        Ok(val) => val,
        Err(err) => {
            eprintln!("[!] Failed to parse {}: {err}", trunk_path.display());
            return false;
        }
    };
    let Some(build) = parsed.get("build") else {
        eprintln!(
            "[!] Trunk.toml policy violation in {}: missing [build] table",
            trunk_path.display()
        );
        return false;
    };
    let mut passed = true;
    if build.get("cargo_profile").and_then(Value::as_str) != Some("wasm-release") {
        eprintln!(
            "[!] Trunk.toml policy violation in {}: [build].cargo_profile must equal \"wasm-release\"",
            trunk_path.display()
        );
        passed = false;
    }
    if !check_trunk_rustflags(&trunk_path, build) {
        passed = false;
    }
    passed
}
