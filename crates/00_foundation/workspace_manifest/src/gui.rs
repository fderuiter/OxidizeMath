//! Metadata-driven GUI crate discovery and feature-key query helpers.

use crate::error::WorkspaceError;
use crate::metadata::{GuiRole, parse_oxidize_metadata_std};
use crate::toml_lite::{
    has_toml_section, parse_feature_keys_std, parse_package_name_std, parse_workspace_members_std,
};
use std::fs;
use std::path::Path;

/// Discovered GUI workspace crate paired with its role, target kinds, and declared `[features]` keys.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuiCrateSpec {
    /// Workspace-relative member directory path from `[workspace].members`.
    pub member_path: String,
    /// Cargo `[package].name` identifier passed to `-p`.
    pub package_name: String,
    /// Declarative GUI architectural role (`Shell`, `Framework`, or `Workbench`).
    pub role: GuiRole,
    /// Whether the crate defines a library target (`src/lib.rs` or `[lib]`).
    pub has_lib: bool,
    /// Whether the crate defines one or more binary targets (`src/main.rs`, `src/bin/`, or `[[bin]]`).
    pub has_bins: bool,
    /// Cargo `[features]` keys declared by this crate (excluding `"default"`).
    pub features: Vec<String>,
}

impl GuiCrateSpec {
    /// Returns `true` when this crate declares `feature` in its `[features]` table.
    #[must_use]
    pub fn declares_feature(&self, feature: &str) -> bool {
        self.features.iter().any(|f| f == feature)
    }

    /// Returns the subset of `requested` feature names that this crate declares, preserving order.
    #[must_use]
    pub fn matching_features<'a>(&self, requested: &'a [String]) -> Vec<&'a str> {
        requested
            .iter()
            .filter(|feat| self.declares_feature(feat))
            .map(String::as_str)
            .collect()
    }
}

/// Discovers all workspace crates annotated with a non-`none` `[package.metadata.oxidize].gui_role`
/// using only `std`, in `[workspace].members` order.
pub fn discover_gui_crates_std(workspace_root: &Path) -> Result<Vec<GuiCrateSpec>, WorkspaceError> {
    let root_manifest = workspace_root.join("Cargo.toml");
    let root_toml = fs::read_to_string(&root_manifest).map_err(|e| WorkspaceError::ManifestIo {
        path: root_manifest.display().to_string(),
        reason: e.to_string(),
    })?;
    let members = parse_workspace_members_std(&root_toml)?;
    let mut specs = Vec::new();
    for member in members {
        let norm_member = member
            .replace('\\', "/")
            .trim_start_matches("./")
            .trim_end_matches('/')
            .to_string();
        let member_dir = workspace_root.join(&norm_member);
        let manifest_path = member_dir.join("Cargo.toml");
        let manifest =
            fs::read_to_string(&manifest_path).map_err(|e| WorkspaceError::ManifestIo {
                path: manifest_path.display().to_string(),
                reason: e.to_string(),
            })?;
        let meta = parse_oxidize_metadata_std(&manifest);
        if !meta.gui_role.is_gui() {
            continue;
        }
        let package_name = parse_package_name_std(&manifest).ok_or_else(|| {
            WorkspaceError::MissingPackageField {
                path: manifest_path.display().to_string(),
                field: "package.name",
            }
        })?;
        let has_lib = member_dir.join("src/lib.rs").is_file() || has_toml_section(&manifest, "lib");
        let has_bins = member_dir.join("src/main.rs").is_file()
            || member_dir.join("src/bin").is_dir()
            || manifest.contains("[[bin]]");
        let features = parse_feature_keys_std(&manifest)
            .into_iter()
            .filter(|k| k != "default")
            .collect();
        specs.push(GuiCrateSpec {
            member_path: norm_member,
            package_name,
            role: meta.gui_role,
            has_lib,
            has_bins,
            features,
        });
    }
    Ok(specs)
}

/// Finds the first discovered GUI crate matching `role` under `workspace_root`, if any.
pub fn find_gui_crate_by_role_std(
    workspace_root: &Path,
    role: GuiRole,
) -> Result<Option<GuiCrateSpec>, WorkspaceError> {
    Ok(discover_gui_crates_std(workspace_root)?
        .into_iter()
        .find(|spec| spec.role == role))
}
