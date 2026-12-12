#![doc = include_str!("../README.md")]

/// Pure-`std` root configuration diff classifier for scoped staged/push verification.
pub mod config_diff;
/// Typed errors for Cargo workspace manifest discovery and parsing.
pub mod error;
/// Pure-`std` workspace dependency graph, closure resolution, and escalation rules.
pub mod graph;
/// Metadata-driven GUI crate discovery and `[features]` query helpers.
pub mod gui;
/// Declarative `[package.metadata.oxidize]` schema and package discovery.
pub mod metadata;
/// Pure-`std` TOML section, key, array, and workspace root helpers.
pub mod toml_lite;
/// Metadata-driven `wasm32-unknown-unknown` crate discovery.
pub mod wasm;

pub use config_diff::{
    ConfigDiffScope, classify_staged_config_diff, classify_traceability_diff,
    classify_whitelist_diff,
};

pub use error::WorkspaceError;
pub use graph::{
    WorkspaceCrate, compute_dep_closure, compute_web_package_set, expand_reverse_dependents,
    is_root_escalation_path, load_workspace_crates, parse_workspace_deps,
};
pub use gui::{GuiCrateSpec, discover_gui_crates_std, find_gui_crate_by_role_std};
pub use metadata::{
    FacadeRole, GuiRole, MaturityLevel, OxidizeMetadata, ReleaseRole, TierKind,
    WorkspacePackageMeta, discover_workspace_packages_std, parse_oxidize_metadata_std,
};
pub use toml_lite::{
    find_package_member_path_std, find_workspace_root, parse_feature_keys_std,
    parse_package_edition_std, parse_package_name_std, parse_patched_crates_std,
    parse_workspace_members_std, parse_workspace_version_std, strip_toml_comment,
    unquote_str_slice, validate_toml_bracket_balance,
};
pub use wasm::{
    WasmCrateSpec, WasmTestTargetKind, build_wasm_cargo_test_invocations, discover_wasm_crates,
};

#[cfg(test)]
mod tests;
