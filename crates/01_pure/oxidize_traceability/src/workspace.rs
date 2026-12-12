//! Workspace discovery and manifest parsing utilities.

#[cfg(feature = "ast-analysis")]
#[path = "workspace_graph.rs"]
mod workspace_graph;

#[cfg(feature = "ast-analysis")]
pub use workspace_graph::{compute_gui_snapshot_code_dirs, resolve_transitive_workspace_deps};
pub use workspace_manifest::{
    FacadeRole, GuiCrateSpec, GuiRole, MaturityLevel, OxidizeMetadata, ReleaseRole, TierKind,
    WasmCrateSpec, WasmTestTargetKind, WorkspaceError, WorkspacePackageMeta,
    build_wasm_cargo_test_invocations, discover_gui_crates_std, discover_wasm_crates,
    discover_workspace_packages_std, find_gui_crate_by_role_std, find_package_member_path_std,
    is_root_escalation_path, parse_feature_keys_std, parse_oxidize_metadata_std,
    parse_package_name_std, parse_patched_crates_std, parse_workspace_members_std,
};

use std::fs;
use std::path::{Path, PathBuf};

const MAX_ANCESTOR_DEPTH: usize = 32;

/// Locates the workspace root directory by walking ancestor directories from `start`.
///
/// Checks up to 32 ancestor directories for a `Cargo.toml` containing a `[workspace]`
/// section with a valid `members` array.
///
/// # Example
/// ```
/// use oxidize_traceability::workspace::find_workspace_root_from;
/// use std::path::Path;
///
/// let _ = find_workspace_root_from(Path::new("."));
/// ```
pub fn find_workspace_root_from(start: &Path) -> Option<PathBuf> {
    let base = if start.is_file() {
        start.parent()?
    } else {
        start
    };
    for ancestor in base.ancestors().take(MAX_ANCESTOR_DEPTH) {
        let dir = if ancestor.as_os_str().is_empty() {
            Path::new(".")
        } else {
            ancestor
        };
        if try_read_members(&dir.join("Cargo.toml")).is_some() {
            return Some(dir.to_path_buf());
        }
    }
    workspace_manifest::find_workspace_root(base)
}

/// Locates the workspace root directory relative to the current working directory.
///
/// Returns `Some(PathBuf::from("."))` when `./Cargo.toml` defines `[workspace]`,
/// otherwise searches ancestor directories of `std::env::current_dir()`.
///
/// # Example
/// ```
/// use oxidize_traceability::workspace::find_workspace_root;
///
/// let _ = find_workspace_root();
/// ```
pub fn find_workspace_root() -> Option<PathBuf> {
    if try_read_members(Path::new("Cargo.toml")).is_some() {
        return Some(PathBuf::from("."));
    }
    if let Ok(cwd) = std::env::current_dir()
        && let Some(root) = find_workspace_root_from(&cwd)
    {
        return Some(root);
    }
    workspace_manifest::find_workspace_root(Path::new("."))
}

/// Discovers workspace members from `Cargo.toml` manifests.
///
/// The return tuple is `(is_root, members)`, where `is_root` is `true` if the manifest
/// was found in the current directory, and `false` if resolved via ancestor discovery.
pub fn get_workspace_members() -> (bool, Vec<String>) {
    if let Some(members) = try_read_members(Path::new("Cargo.toml")) {
        return (true, members);
    }
    if let Some(root) = find_workspace_root()
        && let Some(members) = try_read_members(&root.join("Cargo.toml"))
    {
        return (false, members);
    }
    (true, Vec::new())
}

fn try_read_members(path: &Path) -> Option<Vec<String>> {
    let content = fs::read_to_string(path).ok()?;
    if content.contains("[workspace]") {
        parse_workspace_members(&content).ok()
    } else {
        None
    }
}

/// Helper function to discover workspace members given primary and fallback manifest paths.
pub fn get_workspace_members_from_paths(primary: &Path, fallback: &Path) -> (bool, Vec<String>) {
    if let Some(members) = try_read_members(primary) {
        return (true, members);
    }
    if let Some(members) = try_read_members(fallback) {
        return (false, members);
    }
    (true, Vec::new())
}

/// Parses `[package.metadata.oxidize]` from a `Cargo.toml` manifest string.
#[cfg(feature = "ast-analysis")]
pub fn parse_oxidize_metadata(content: &str) -> Result<OxidizeMetadata, WorkspaceError> {
    let table = content
        .parse::<toml::Table>()
        .map_err(|e| WorkspaceError::InvalidManifestSyntax(e.to_string()))?;
    let Some(meta_table) = table
        .get("package")
        .and_then(|p| p.get("metadata"))
        .and_then(|m| m.get("oxidize"))
        .and_then(|o| o.as_table())
    else {
        return Ok(OxidizeMetadata::default());
    };
    let get_str = |k: &str| meta_table.get(k).and_then(toml::Value::as_str);
    let get_bool = |k: &str| meta_table.get(k).and_then(toml::Value::as_bool);
    Ok(OxidizeMetadata {
        tier: get_str("tier").and_then(TierKind::parse_str),
        release_role: get_str("release_role").and_then(ReleaseRole::parse_str),
        facade_role: get_str("facade_role")
            .and_then(FacadeRole::parse_str)
            .unwrap_or_default(),
        gui_role: get_str("gui_role")
            .and_then(GuiRole::parse_str)
            .unwrap_or_default(),
        facade_module: get_str("facade_module").map(String::from),
        traceability: get_bool("traceability"),
        traceability_subdir: get_str("traceability_subdir").map(String::from),
        math_contract: get_bool("math_contract"),
        maturity: get_str("maturity").and_then(MaturityLevel::parse_str),
        wasm_target: get_bool("wasm_target"),
        theory_verified: get_bool("theory_verified"),
        security_required: get_bool("security_required"),
    })
}

/// Parses `[package.metadata.oxidize]` from a `Cargo.toml` manifest string.
#[cfg(not(feature = "ast-analysis"))]
pub fn parse_oxidize_metadata(content: &str) -> Result<OxidizeMetadata, WorkspaceError> {
    workspace_manifest::validate_toml_bracket_balance(content)?;
    Ok(parse_oxidize_metadata_std(content))
}

/// Discovers all workspace member packages and their `[package.metadata.oxidize]` metadata.
pub fn discover_workspace_packages(
    workspace_root: &Path,
) -> Result<Vec<WorkspacePackageMeta>, WorkspaceError> {
    let root_manifest = workspace_root.join("Cargo.toml");
    let root_toml = fs::read_to_string(&root_manifest).map_err(|e| WorkspaceError::ManifestIo {
        path: root_manifest.display().to_string(),
        reason: e.to_string(),
    })?;
    let members = parse_workspace_members(&root_toml)?;
    let patched = parse_patched_crates_std(&root_toml);
    let mut pkgs = Vec::with_capacity(members.len());
    for member in members {
        let norm_member = member
            .replace('\\', "/")
            .trim_start_matches("./")
            .trim_end_matches('/')
            .to_string();
        let manifest_path = workspace_root.join(&norm_member).join("Cargo.toml");
        let manifest =
            fs::read_to_string(&manifest_path).map_err(|e| WorkspaceError::ManifestIo {
                path: manifest_path.display().to_string(),
                reason: e.to_string(),
            })?;
        let package_name = parse_package_name_std(&manifest).ok_or_else(|| {
            WorkspaceError::MissingPackageField {
                path: manifest_path.display().to_string(),
                field: "package.name",
            }
        })?;
        let metadata = parse_oxidize_metadata(&manifest)?;
        let is_vendored_patch = patched.iter().any(|p| p == &package_name);
        pkgs.push(WorkspacePackageMeta {
            member_path: norm_member,
            package_name,
            metadata,
            is_vendored_patch,
        });
    }
    Ok(pkgs)
}

/// Parses the `workspace.members` array from a TOML string.
#[cfg(feature = "ast-analysis")]
pub fn parse_workspace_members(content: &str) -> Result<Vec<String>, WorkspaceError> {
    let table = content
        .parse::<toml::Table>()
        .map_err(|e| WorkspaceError::InvalidManifestSyntax(e.to_string()))?;

    let members = table
        .get("workspace")
        .and_then(|w| w.as_table())
        .ok_or(WorkspaceError::MissingWorkspaceSection)?
        .get("members")
        .and_then(|m| m.as_array())
        .ok_or(WorkspaceError::MissingMembersArray)?
        .iter()
        .filter_map(|v| v.as_str().map(String::from))
        .collect();

    Ok(members)
}

/// Parses the `workspace.members` array from a TOML string.
#[cfg(not(feature = "ast-analysis"))]
pub fn parse_workspace_members(content: &str) -> Result<Vec<String>, WorkspaceError> {
    workspace_manifest::validate_toml_bracket_balance(content)?;
    parse_workspace_members_std(content)
}

#[cfg(test)]
mod tests;
