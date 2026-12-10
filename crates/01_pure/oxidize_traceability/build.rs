//! Stages workspace `traceability.toml` and crate maturity metadata into `OUT_DIR` on `wasm32`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use workspace_manifest::{discover_workspace_packages_std, find_workspace_root};

fn write_if_changed(path: &Path, content: &[u8]) {
    if let Ok(existing) = fs::read(path)
        && existing == content
    {
        return;
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("Failed to create OUT_DIR parent directory");
    }
    fs::write(path, content).expect("Failed to write staged traceability artifact");
}

fn generate_crate_maturities_toml(ws_root: &Path) -> String {
    let mut out = String::from("[crates]\n");
    let mut facade_modules: Vec<(String, String)> = Vec::new();
    if let Ok(packages) = discover_workspace_packages_std(ws_root) {
        let mut entries: Vec<(String, &'static str)> = Vec::new();
        for pkg in packages {
            let member_manifest = ws_root.join(&pkg.member_path).join("Cargo.toml");
            println!("cargo:rerun-if-changed={}", member_manifest.display());
            if let Some(m) = pkg.metadata.maturity {
                entries.push((pkg.package_name.clone(), m.as_str()));
            }
            if let Some(fm) = pkg.metadata.facade_module {
                facade_modules.push((pkg.package_name, fm));
            }
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, tier) in entries {
            out.push_str(&format!("{name} = \"{tier}\"\n"));
        }
    }
    facade_modules.sort_by(|a, b| a.0.cmp(&b.0));
    out.push_str("\n[facade_modules]\n");
    for (name, module) in facade_modules {
        out.push_str(&format!("{name} = \"{module}\"\n"));
    }
    out
}

fn is_valid_hex_64(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn parse_release_public_key(trust_json: &str, trust_path: &Path) -> Result<String, String> {
    let parsed: serde_json::Value = serde_json::from_str(trust_json).map_err(|err| {
        format!(
            "Malformed JSON in trust manifest {}: {err}",
            trust_path.display()
        )
    })?;
    let obj = parsed.as_object().ok_or_else(|| {
        format!(
            "Trust manifest {} must be a top-level JSON object",
            trust_path.display()
        )
    })?;
    let raw_key = obj
        .get("release_public_key")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            format!(
                "Trust manifest {} is missing string field `release_public_key`",
                trust_path.display()
            )
        })?;
    if !is_valid_hex_64(raw_key) {
        return Err(format!(
            "Trust manifest {} has invalid `release_public_key` (expected 64 lowercase hex characters)",
            trust_path.display()
        ));
    }
    Ok(raw_key.to_string())
}

fn emit_pinned_release_public_key(ws_root: Option<&Path>, manifest_dir: &Path) {
    let trust_path = match ws_root {
        Some(root) => root.join("verification_trust.json"),
        None => manifest_dir.join("verification_trust.json"),
    };
    println!("cargo:rerun-if-changed={}", trust_path.display());
    let raw = fs::read_to_string(&trust_path).unwrap_or_else(|err| {
        panic!(
            "Failed to read trust manifest at {}: {err}. Workspace and standalone builds must provide a valid verification_trust.json with `release_public_key`.",
            trust_path.display()
        )
    });
    let resolved =
        parse_release_public_key(&raw, &trust_path).unwrap_or_else(|err| panic!("{err}"));
    println!("cargo:rustc-env=OXIDIZE_PINNED_RELEASE_PUBLIC_KEY_HEX={resolved}");
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let manifest_dir = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set by Cargo"),
    );
    let ws_root = find_workspace_root(&manifest_dir);
    emit_pinned_release_public_key(ws_root.as_deref(), &manifest_dir);

    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("wasm32") {
        return;
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set by Cargo"));
    let dest = out_dir.join("traceability.toml");
    let maturities_dest = out_dir.join("crate_maturities.toml");

    if let Some(ws_root) = ws_root {
        println!(
            "cargo:rerun-if-changed={}",
            ws_root.join("Cargo.toml").display()
        );
        let registry_path = ws_root.join("traceability.toml");
        println!("cargo:rerun-if-changed={}", registry_path.display());
        let bytes = fs::read(&registry_path).unwrap_or_default();
        write_if_changed(&dest, &bytes);

        let maturities = generate_crate_maturities_toml(&ws_root);
        write_if_changed(&maturities_dest, maturities.as_bytes());
    } else {
        write_if_changed(&dest, b"[links]\n[modules]\n");
        write_if_changed(&maturities_dest, b"[crates]\n");
    }
}
