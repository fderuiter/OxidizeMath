//! Metadata-driven `wasm32-unknown-unknown` crate discovery and Cargo invocation helpers.

use crate::error::WorkspaceError;
use crate::metadata::parse_oxidize_metadata_std;
use crate::toml_lite::{
    extract_section_body, has_toml_section, is_proc_macro_manifest, parse_key_string,
    parse_workspace_members_std,
};
use std::fs;
use std::path::Path;

/// Target selection flag kind for testing a workspace crate on `wasm32-unknown-unknown`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WasmTestTargetKind {
    /// Library target exercised via `cargo test --lib`.
    Lib,
    /// Binary target exercised via `cargo test --bins`.
    Bin,
}

/// Metadata describing a `wasm32-unknown-unknown`-compatible workspace crate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasmCrateSpec {
    /// Workspace-relative member directory path from `[workspace].members`.
    pub member_path: String,
    /// Cargo `[package].name` identifier passed to `-p`.
    pub package_name: String,
    /// Whether the crate exposes a library or binary target for `wasm32` testing.
    pub target_kind: WasmTestTargetKind,
}

/// Discovers all `wasm32-unknown-unknown`-compatible crates under `workspace_root` using
/// `[package.metadata.oxidize].wasm_target` and `[lib].proc-macro`.
pub fn discover_wasm_crates(workspace_root: &Path) -> Result<Vec<WasmCrateSpec>, WorkspaceError> {
    let root_manifest = workspace_root.join("Cargo.toml");
    let root_toml = fs::read_to_string(&root_manifest).map_err(|e| WorkspaceError::ManifestIo {
        path: root_manifest.display().to_string(),
        reason: e.to_string(),
    })?;
    let members = parse_workspace_members_std(&root_toml)?;

    let mut specs = Vec::with_capacity(members.len());
    for member in members {
        let member_dir = workspace_root.join(&member);
        let manifest_path = member_dir.join("Cargo.toml");
        let manifest =
            fs::read_to_string(&manifest_path).map_err(|e| WorkspaceError::ManifestIo {
                path: manifest_path.display().to_string(),
                reason: e.to_string(),
            })?;
        let pkg_body = extract_section_body(&manifest, "package").ok_or_else(|| {
            WorkspaceError::MissingPackageField {
                path: manifest_path.display().to_string(),
                field: "[package]",
            }
        })?;
        let package_name = parse_key_string(&pkg_body, "name").ok_or_else(|| {
            WorkspaceError::MissingPackageField {
                path: manifest_path.display().to_string(),
                field: "package.name",
            }
        })?;
        let meta = parse_oxidize_metadata_std(&manifest);
        if meta.wasm_target == Some(false) || is_proc_macro_manifest(&manifest) {
            continue;
        }

        let has_lib = member_dir.join("src/lib.rs").is_file() || has_toml_section(&manifest, "lib");
        let has_bin = member_dir.join("src/main.rs").is_file() || manifest.contains("[[bin]]");
        let target_kind = if has_lib {
            WasmTestTargetKind::Lib
        } else if has_bin {
            WasmTestTargetKind::Bin
        } else {
            continue;
        };

        specs.push(WasmCrateSpec {
            member_path: member,
            package_name,
            target_kind,
        });
    }
    Ok(specs)
}

/// Constructs Cargo CLI argument vectors (`cargo test --target wasm32-unknown-unknown ...`)
/// covering all discovered library and binary crates.
#[must_use]
pub fn build_wasm_cargo_test_invocations(crates: &[WasmCrateSpec]) -> Vec<Vec<String>> {
    let mut invocations = Vec::new();
    let lib_pkgs: Vec<&str> = crates
        .iter()
        .filter(|c| c.target_kind == WasmTestTargetKind::Lib)
        .map(|c| c.package_name.as_str())
        .collect();
    if !lib_pkgs.is_empty() {
        let mut args = vec![
            "test".to_string(),
            "--target".to_string(),
            "wasm32-unknown-unknown".to_string(),
        ];
        for pkg in lib_pkgs {
            args.push("-p".to_string());
            args.push(pkg.to_string());
        }
        args.push("--lib".to_string());
        args.push("--all-features".to_string());
        invocations.push(args);
    }

    for bin_crate in crates
        .iter()
        .filter(|c| c.target_kind == WasmTestTargetKind::Bin)
    {
        invocations.push(vec![
            "test".to_string(),
            "--target".to_string(),
            "wasm32-unknown-unknown".to_string(),
            "-p".to_string(),
            bin_crate.package_name.clone(),
            "--bins".to_string(),
            "--all-features".to_string(),
        ]);
    }
    invocations
}
