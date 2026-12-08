//! Bare-metal `thumbv7em-none-eabihf` `.rmeta` extraction and allocator-free binary probe.

use super::discover::{BARE_METAL_TARGET, NoStdCrateSpec};
use crate::gates::resolve_target_dir;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static PROBE_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn decode_json_string(input: &str) -> Option<(String, usize)> {
    let bytes = input.as_bytes();
    if bytes.first().copied() != Some(b'"') {
        return None;
    }
    let mut out = String::new();
    let mut idx = 1;
    while idx < bytes.len() {
        match bytes[idx] {
            b'"' => return Some((out, idx + 1)),
            b'\\' => {
                idx += 1;
                let esc = *bytes.get(idx)?;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    other => out.push(other as char),
                }
                idx += 1;
            }
            _ => {
                let ch = input[idx..].chars().next()?;
                out.push(ch);
                idx += ch.len_utf8();
            }
        }
    }
    None
}

fn extract_json_string_field(obj: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\":");
    let pos = obj.find(&needle)?;
    let rest = obj[pos + needle.len()..].trim_start();
    decode_json_string(rest).map(|(value, _)| value)
}

fn extract_json_string_array(obj: &str, key: &str) -> Vec<String> {
    let needle = format!("\"{key}\":[");
    let Some(pos) = obj.find(&needle) else {
        return Vec::new();
    };
    let mut rest = &obj[pos + needle.len()..];
    let mut items = Vec::new();
    loop {
        rest = rest.trim_start();
        if rest.starts_with(']') || rest.is_empty() {
            break;
        }
        if let Some((value, consumed)) = decode_json_string(rest) {
            items.push(value);
            rest = rest[consumed..].trim_start();
            if let Some(after_comma) = rest.strip_prefix(',') {
                rest = after_comma;
            }
        } else {
            break;
        }
    }
    items
}

/// Parses Cargo `--message-format=json` lines to map library crate names to `.rmeta` paths.
#[must_use]
pub fn parse_rmeta_artifacts(json_stdout: &str) -> BTreeMap<String, PathBuf> {
    let mut artifacts = BTreeMap::new();
    for line in json_stdout.lines() {
        if !line.contains("\"reason\":\"compiler-artifact\"") {
            continue;
        }
        let Some(target_pos) = line.find("\"target\":{") else {
            continue;
        };
        let target_slice = &line[target_pos..];
        let kinds = extract_json_string_array(target_slice, "kind");
        if !kinds.iter().any(|k| k == "lib") {
            continue;
        }
        let Some(target_name) = extract_json_string_field(target_slice, "name") else {
            continue;
        };
        let filenames = extract_json_string_array(line, "filenames");
        if let Some(rmeta) = filenames.into_iter().find(|f| f.ends_with(".rmeta")) {
            artifacts.insert(target_name.replace('-', "_"), PathBuf::from(rmeta));
        }
    }
    artifacts
}

/// Verifies via `rustc --crate-type bin --emit=metadata` on `thumbv7em-none-eabihf` that
/// `lib_name` (at `rmeta_path`) links into a `#![no_std] #![no_main]` binary without a
/// `#[global_allocator]`, rejecting any direct or transitive `extern crate alloc`.
pub fn probe_allocator_free_crate(
    ws_root: &Path,
    package_name: &str,
    lib_name: &str,
    rmeta_path: &Path,
    leg_label: &str,
) -> Result<(), String> {
    let id = PROBE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp_dir = std::env::temp_dir().join(format!(
        "oxidizemath_no_std_probe_{}_{}",
        std::process::id(),
        id
    ));
    fs::create_dir_all(&temp_dir)
        .map_err(|e| format!("Failed to create probe dir {}: {e}", temp_dir.display()))?;
    let _guard = TempDirGuard(temp_dir.clone());

    let driver_rs = temp_dir.join("driver.rs");
    let driver_rmeta = temp_dir.join("driver.rmeta");
    let driver_src = format!(
        "#![no_std]\n#![no_main]\n\nextern crate {lib_name};\n\n#[panic_handler]\nfn panic(_info: &core::panic::PanicInfo<'_>) -> ! {{\n    loop {{}}\n}}\n"
    );
    fs::write(&driver_rs, driver_src)
        .map_err(|e| format!("Failed to write probe driver {}: {e}", driver_rs.display()))?;

    let target_deps = rmeta_path.parent().ok_or_else(|| {
        format!(
            "Could not determine deps directory from {}",
            rmeta_path.display()
        )
    })?;
    let host_deps = resolve_target_dir(ws_root).join("debug").join("deps");
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());

    let mut cmd = Command::new(rustc);
    cmd.args([
        "--edition=2024",
        "--crate-type",
        "bin",
        "--emit=metadata",
        "--target",
        BARE_METAL_TARGET,
    ])
    .arg("-L")
    .arg(format!("dependency={}", target_deps.display()));
    if host_deps.is_dir() {
        cmd.arg("-L")
            .arg(format!("dependency={}", host_deps.display()));
    }
    let output = cmd
        .arg("--extern")
        .arg(format!("{lib_name}={}", rmeta_path.display()))
        .arg("-o")
        .arg(&driver_rmeta)
        .arg(&driver_rs)
        .output()
        .map_err(|e| {
            format!("Failed to execute rustc allocator-free probe for {package_name}: {e}")
        })?;

    if !output.status.success() {
        return Err(format!(
            "Bare-metal allocator-free binary probe failed for `{package_name}` under leg `{leg_label}`:\n{}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(())
}

/// Runs bare-metal `cargo check --lib` for a batch of crates and, when `require_probe` is
/// `true`, probes each crate's emitted `.rmeta` with a `#![no_std] #![no_main]` driver.
pub fn run_bare_metal_batch(
    ws_root: &Path,
    batch_specs: &[&NoStdCrateSpec],
    leg_label: &str,
    cargo_args: &[&str],
    require_probe: bool,
) -> Result<(), String> {
    let mut cmd_args = vec!["check", "--lib", "--target", BARE_METAL_TARGET];
    for spec in batch_specs {
        cmd_args.push("-p");
        cmd_args.push(spec.package_name.as_str());
    }
    cmd_args.extend_from_slice(cargo_args);
    if require_probe {
        cmd_args.push("--message-format=json-render-diagnostics");
    }

    println!(
        "Running (in {}): cargo {}",
        ws_root.display(),
        cmd_args.join(" ")
    );
    let output = Command::new("cargo")
        .current_dir(ws_root)
        .args(&cmd_args)
        .output()
        .map_err(|e| format!("Failed to execute bare-metal cargo check: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "Bare-metal cargo check failed for leg `{leg_label}`:\n{stderr}"
        ));
    }
    if !require_probe {
        return Ok(());
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let artifacts = parse_rmeta_artifacts(&stdout);
    for spec in batch_specs {
        let rmeta = artifacts.get(&spec.lib_name).ok_or_else(|| {
            format!(
                "Missing `.rmeta` artifact for `{}` (`{}`) in bare-metal cargo check output",
                spec.package_name, spec.lib_name
            )
        })?;
        probe_allocator_free_crate(
            ws_root,
            &spec.package_name,
            &spec.lib_name,
            rmeta,
            leg_label,
        )?;
    }
    Ok(())
}
