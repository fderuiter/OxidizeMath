//! Dynamic `#![no_std]` crate discovery and feature-leg planning metadata.

use crate::gates::workspace_wasm;
use std::fs;
use std::path::Path;

/// Canonical bare-metal ARM Cortex-M4F target without `std` or an OS allocator.
pub const BARE_METAL_TARGET: &str = "thumbv7em-none-eabihf";

/// Dependency-graph leak policy enforced via `cargo tree -e normal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeakPolicy {
    /// Forbid both `std` and `alloc` feature activations (allocator-free legs).
    ForbidStdAndAlloc,
    /// Forbid `std` while permitting `alloc` feature activations (`alloc` / `alloc,serde` legs).
    ForbidStdOnly,
}

impl LeakPolicy {
    /// Returns `true` when `feature` violates this leak policy.
    #[must_use]
    pub fn forbids(self, feature: &str) -> bool {
        match self {
            Self::ForbidStdAndAlloc => matches!(feature, "std" | "alloc"),
            Self::ForbidStdOnly => feature == "std",
        }
    }

    /// Returns `true` when bare-metal checks must run the allocator-free binary metadata probe.
    #[must_use]
    pub fn requires_allocator_free_probe(self) -> bool {
        matches!(self, Self::ForbidStdAndAlloc)
    }

    /// Human-readable description of forbidden features for error diagnostics.
    #[must_use]
    pub fn forbidden_label(self) -> &'static str {
        match self {
            Self::ForbidStdAndAlloc => "std/alloc",
            Self::ForbidStdOnly => "std",
        }
    }
}

/// Discovered metadata for a workspace library crate declaring `#![no_std]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoStdCrateSpec {
    /// Workspace-relative path from `[workspace].members`.
    pub member_path: String,
    /// Cargo `[package].name` identifier passed to `-p`.
    pub package_name: String,
    /// Library crate name (from `[lib].name` or `package_name` with `-` replaced by `_`).
    pub lib_name: String,
    /// Whether `[features]` defines an `alloc` feature.
    pub has_alloc: bool,
    /// Whether `[features]` defines a `serde` feature.
    pub has_serde: bool,
    /// Whether `[features]` defines a `std` feature.
    pub has_std: bool,
    /// Whether `[features].default` enables `std`.
    pub default_has_std: bool,
    /// Whether `[features].default` is absent or empty (`default = []`).
    pub default_is_empty: bool,
    /// Whether the crate defines any binary target (`src/main.rs`, `src/bin/`, or `[[bin]]`).
    pub has_bins: bool,
}

/// Feature combination leg exercised by `xtask check-no-std`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FeatureLeg {
    /// Human-readable label for diagnostic banners.
    pub label: &'static str,
    /// Extra Cargo CLI flags selecting the feature set.
    pub cargo_args: Vec<&'static str>,
    /// Whether this leg may compile on bare-metal `thumbv7em-none-eabihf`.
    pub bare_metal_compatible: bool,
    /// Leak-audit policy enforced via `cargo tree -e normal` (`None` on `std` defaults).
    pub audit_policy: Option<LeakPolicy>,
    /// Whether compile/doc/test builds duplicate `no-default-features` and can be skipped.
    pub skip_duplicate_build: bool,
    /// Whether this leg represents a `default` feature set that enables `std`.
    pub is_std_default: bool,
}

#[derive(Default)]
struct ParsedManifest {
    package_name: Option<String>,
    lib_name: Option<String>,
    is_proc_macro: bool,
    has_bin_table: bool,
    has_alloc: bool,
    has_serde: bool,
    has_std: bool,
    default_has_std: bool,
    default_is_non_empty: bool,
}

fn strip_unquoted_hash(raw: &str) -> &str {
    let mut quoted = false;
    for (idx, ch) in raw.char_indices() {
        if ch == '"' {
            quoted = !quoted;
        } else if ch == '#' && !quoted {
            return &raw[..idx];
        }
    }
    raw
}

fn collect_quoted_literals(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut inside = false;
    for ch in text.chars() {
        if ch == '"' {
            if inside {
                out.push(std::mem::take(&mut current));
            }
            inside = !inside;
        } else if inside {
            current.push(ch);
        }
    }
    out
}

fn record_feature_entry(entry: &str, meta: &mut ParsedManifest) {
    let Some((raw_key, raw_rhs)) = entry.split_once('=') else {
        return;
    };
    match raw_key.trim() {
        "alloc" => meta.has_alloc = true,
        "serde" => meta.has_serde = true,
        "std" => meta.has_std = true,
        "default" => {
            let defaults = collect_quoted_literals(raw_rhs);
            meta.default_is_non_empty = !defaults.is_empty();
            meta.default_has_std = defaults.iter().any(|item| item == "std");
        }
        _ => {}
    }
}

fn handle_section_line(section: &str, line: &str, meta: &mut ParsedManifest) {
    match section {
        "package" => {
            if let Some((k, rhs)) = line.split_once('=')
                && k.trim() == "name"
            {
                meta.package_name = collect_quoted_literals(rhs).into_iter().next();
            }
        }
        "lib" => {
            if let Some((k, rhs)) = line.split_once('=') {
                match k.trim() {
                    "proc-macro" if rhs.trim() == "true" => meta.is_proc_macro = true,
                    "name" => meta.lib_name = collect_quoted_literals(rhs).into_iter().next(),
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn parse_crate_manifest(manifest: &str) -> ParsedManifest {
    let mut meta = ParsedManifest::default();
    let mut section = String::new();
    let mut feature_buf = String::new();
    let mut bracket_depth: usize = 0;

    for raw_line in manifest.lines() {
        let line = strip_unquoted_hash(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if bracket_depth == 0 && line.starts_with("[[") && line.ends_with("]]") {
            let table = line[2..line.len() - 2].trim();
            if table == "bin" {
                meta.has_bin_table = true;
            }
            section = table.to_string();
            continue;
        }
        if bracket_depth == 0 && line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        if section == "features" {
            bracket_depth = bracket_depth
                .saturating_add(line.bytes().filter(|&b| b == b'[').count())
                .saturating_sub(line.bytes().filter(|&b| b == b']').count());
            feature_buf.push_str(line);
            feature_buf.push(' ');
            if bracket_depth == 0 {
                record_feature_entry(&feature_buf, &mut meta);
                feature_buf.clear();
            }
        } else {
            handle_section_line(&section, line, &mut meta);
        }
    }
    meta
}

/// Returns `true` when `lib_source` declares crate-level `#![no_std]` or
/// `#![cfg_attr(not(feature = "std"), no_std)]`.
#[must_use]
pub fn declares_no_std_attribute(lib_source: &str) -> bool {
    for raw_line in lib_source.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("//") {
            continue;
        }
        let code_head = trimmed.split("//").next().unwrap_or("").trim();
        if !code_head.starts_with("#![") {
            continue;
        }
        let compact: String = code_head.chars().filter(|c| !c.is_whitespace()).collect();
        if compact.contains("#![no_std]")
            || compact.contains("#![cfg_attr(not(feature=\"std\"),no_std)]")
        {
            return true;
        }
    }
    false
}

fn inspect_member_crate(
    workspace_root: &Path,
    member: String,
) -> Result<Option<NoStdCrateSpec>, String> {
    let member_dir = workspace_root.join(&member);
    let lib_path = member_dir.join("src/lib.rs");
    if !lib_path.is_file() {
        return Ok(None);
    }
    let manifest_path = member_dir.join("Cargo.toml");
    let manifest_src = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("Failed to read {}: {e}", manifest_path.display()))?;
    let meta = parse_crate_manifest(&manifest_src);
    if meta.is_proc_macro {
        return Ok(None);
    }
    let package_name = meta
        .package_name
        .ok_or_else(|| format!("Missing [package].name in {}", manifest_path.display()))?;
    let lib_src = fs::read_to_string(&lib_path)
        .map_err(|e| format!("Failed to read {}: {e}", lib_path.display()))?;
    if !declares_no_std_attribute(&lib_src) {
        return Ok(None);
    }
    let lib_name = meta
        .lib_name
        .unwrap_or_else(|| package_name.replace('-', "_"));
    let has_bins = meta.has_bin_table
        || member_dir.join("src/main.rs").is_file()
        || member_dir.join("src/bin").is_dir();
    Ok(Some(NoStdCrateSpec {
        member_path: member,
        package_name,
        lib_name,
        has_alloc: meta.has_alloc,
        has_serde: meta.has_serde,
        has_std: meta.has_std,
        default_has_std: meta.default_has_std,
        default_is_empty: !meta.default_is_non_empty,
        has_bins,
    }))
}

/// Dynamically discovers all `#![no_std]` library crates registered in `[workspace].members`.
pub fn discover_no_std_crates(workspace_root: &Path) -> Result<Vec<NoStdCrateSpec>, String> {
    let root_manifest = workspace_root.join("Cargo.toml");
    let root_toml = fs::read_to_string(&root_manifest)
        .map_err(|e| format!("Failed to read {}: {e}", root_manifest.display()))?;
    let members = workspace_wasm::parse_workspace_members_std(&root_toml)
        .map_err(|e| format!("Failed to parse workspace members: {e}"))?;

    let mut discovered = Vec::new();
    for member in members {
        if let Some(spec) = inspect_member_crate(workspace_root, member)? {
            discovered.push(spec);
        }
    }
    Ok(discovered)
}

/// Builds the ordered feature legs exercised for a discovered `#![no_std]` crate.
#[must_use]
pub fn feature_legs_for_crate(spec: &NoStdCrateSpec) -> Vec<FeatureLeg> {
    let mut legs = vec![
        FeatureLeg {
            label: "default",
            cargo_args: Vec::new(),
            bare_metal_compatible: !spec.default_has_std,
            audit_policy: (!spec.default_has_std).then_some(LeakPolicy::ForbidStdAndAlloc),
            skip_duplicate_build: spec.default_is_empty,
            is_std_default: spec.default_has_std,
        },
        FeatureLeg {
            label: "no-default-features",
            cargo_args: vec!["--no-default-features"],
            bare_metal_compatible: true,
            audit_policy: Some(LeakPolicy::ForbidStdAndAlloc),
            skip_duplicate_build: false,
            is_std_default: false,
        },
    ];
    if spec.has_alloc {
        legs.push(FeatureLeg {
            label: "alloc",
            cargo_args: vec!["--no-default-features", "--features", "alloc"],
            bare_metal_compatible: true,
            audit_policy: Some(LeakPolicy::ForbidStdOnly),
            skip_duplicate_build: false,
            is_std_default: false,
        });
    }
    if spec.has_serde {
        legs.push(FeatureLeg {
            label: "serde",
            cargo_args: vec!["--no-default-features", "--features", "serde"],
            bare_metal_compatible: true,
            audit_policy: Some(LeakPolicy::ForbidStdAndAlloc),
            skip_duplicate_build: false,
            is_std_default: false,
        });
    }
    if spec.has_alloc && spec.has_serde {
        legs.push(FeatureLeg {
            label: "alloc,serde",
            cargo_args: vec!["--no-default-features", "--features", "alloc,serde"],
            bare_metal_compatible: true,
            audit_policy: Some(LeakPolicy::ForbidStdOnly),
            skip_duplicate_build: false,
            is_std_default: false,
        });
    }
    legs
}
