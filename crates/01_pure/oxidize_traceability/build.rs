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

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("wasm32") {
        return;
    }

    let manifest_dir = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set by Cargo"),
    );
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set by Cargo"));
    let dest = out_dir.join("traceability.toml");
    let maturities_dest = out_dir.join("crate_maturities.toml");

    if let Some(ws_root) = find_workspace_root(&manifest_dir) {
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
