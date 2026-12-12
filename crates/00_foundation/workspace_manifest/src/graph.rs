//! Pure-`std` workspace dependency graph, closure computation, and shared root-escalation rules.

pub use crate::config_diff::{
    ConfigDiffScope, classify_staged_config_diff, classify_traceability_diff,
    classify_whitelist_diff,
};
use crate::metadata::{OxidizeMetadata, parse_oxidize_metadata_std};
use crate::toml_lite::{
    is_proc_macro_manifest, parse_package_edition_std, parse_package_name_std,
    parse_workspace_members_std, strip_toml_comment,
};
use std::collections::{BTreeSet, VecDeque};
use std::fs;
use std::path::Path;

const WEB_ROOT_PACKAGES: &[&str] = &["math_explorer_gui", "oxidize_wasm"];

/// Workspace crate descriptor with direct workspace dependency edges and metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkspaceCrate {
    /// Workspace-relative directory path (forward-slash normalized).
    pub dir: String,
    /// Cargo `[package].name`.
    pub package_name: String,
    /// Cargo `[package].edition` (defaults to `"2024"`).
    pub edition: String,
    /// Whether the crate defines a library target.
    pub has_lib: bool,
    /// Whether the crate defines one or more binary targets.
    pub has_bins: bool,
    /// Whether the crate is a `proc-macro` library.
    pub is_proc_macro: bool,
    /// Whether the crate is transitively reachable from web targets (`math_explorer_gui` / `oxidize_wasm`).
    pub is_web: bool,
    /// Parsed `[package.metadata.oxidize]` metadata.
    pub metadata: OxidizeMetadata,
    /// Direct normal and build workspace dependencies.
    pub normal_deps: Vec<String>,
    /// Direct dev workspace dependencies.
    pub dev_deps: Vec<String>,
}

/// Returns `true` when modifying `path` must escalate staged/incremental checks to the full workspace.
///
/// Shared between `xtask` (`lint-staged`/`lint-push`) and `unified_verification` (`batch-staged`).
#[must_use]
pub fn is_root_escalation_path(path: &str) -> bool {
    let norm = path.trim().replace('\\', "/");
    let clean = norm.trim_start_matches("./");
    matches!(
        clean,
        "Cargo.toml"
            | "Cargo.lock"
            | "traceability.toml"
            | "rust-toolchain.toml"
            | "rust-toolchain"
            | ".clippy.toml"
            | "clippy.toml"
            | ".rustfmt.toml"
            | "rustfmt.toml"
            | "verification_whitelist.toml"
            | "verification_trust.json"
    ) || clean.starts_with(".cargo/")
        || clean.starts_with("proofs/")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DepSection {
    None,
    Table(DepKind),
    Dotted(DepKind),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DepKind {
    Normal,
    Dev,
}

fn collect_quoted_strings(line: &str, out: &mut Vec<String>) {
    let mut rest = line;
    while let Some(start) = rest.find('"') {
        rest = &rest[start + 1..];
        if let Some(end) = rest.find('"') {
            let val = rest[..end].trim();
            if !val.is_empty() {
                out.push(val.to_string());
            }
            rest = &rest[end + 1..];
        } else {
            break;
        }
    }
}

fn classify_section_header(inner: &str) -> (DepSection, Option<String>) {
    let trimmed = inner.trim();
    if trimmed == "dependencies" || trimmed == "build-dependencies" {
        return (DepSection::Table(DepKind::Normal), None);
    }
    if trimmed == "dev-dependencies" {
        return (DepSection::Table(DepKind::Dev), None);
    }
    if trimmed.ends_with(".dependencies") || trimmed.ends_with(".build-dependencies") {
        return (DepSection::Table(DepKind::Normal), None);
    }
    if trimmed.ends_with(".dev-dependencies") {
        return (DepSection::Table(DepKind::Dev), None);
    }
    for (marker, kind) in [
        ("dev-dependencies.", DepKind::Dev),
        ("build-dependencies.", DepKind::Normal),
        ("dependencies.", DepKind::Normal),
    ] {
        if let Some(rest) = trimmed
            .strip_prefix(marker)
            .or_else(|| trimmed.rsplit_once(&format!(".{marker}")).map(|(_, r)| r))
        {
            let pkg = rest.trim().trim_matches('"').trim_matches('\'');
            if !pkg.is_empty() && !pkg.contains('.') {
                return (DepSection::Dotted(kind), Some(pkg.to_string()));
            }
        }
    }
    (DepSection::None, None)
}

fn extract_inline_package_override(rhs: &str) -> Option<String> {
    for part in rhs.split([',', '{', '}']) {
        let trimmed = part.trim();
        if let Some(rest) = trimmed.strip_prefix("package")
            && rest.trim_start().starts_with('=')
        {
            let mut vals = Vec::new();
            collect_quoted_strings(rest, &mut vals);
            if let Some(pkg) = vals.into_iter().next() {
                return Some(pkg);
            }
        }
    }
    None
}

fn update_nesting_depth(line: &str, depth: &mut i32) {
    let mut in_quotes = false;
    let mut escaped = false;
    for ch in line.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            escaped = true;
        } else if ch == '"' {
            in_quotes = !in_quotes;
        } else if !in_quotes {
            if ch == '{' || ch == '[' {
                *depth += 1;
            } else if ch == '}' || ch == ']' {
                *depth = (*depth - 1).max(0);
            }
        }
    }
}

fn record_dep(
    pkg: String,
    kind: DepKind,
    self_pkg: &str,
    known_packages: &BTreeSet<String>,
    normal: &mut BTreeSet<String>,
    dev: &mut BTreeSet<String>,
) {
    if pkg != self_pkg && known_packages.contains(&pkg) {
        match kind {
            DepKind::Normal => {
                normal.insert(pkg);
            }
            DepKind::Dev => {
                dev.insert(pkg);
            }
        }
    }
}

/// Parses direct `(normal_and_build_deps, dev_deps)` referencing `known_packages` from a member `Cargo.toml`.
#[must_use]
pub fn parse_workspace_deps(
    manifest: &str,
    self_pkg: &str,
    known_packages: &BTreeSet<String>,
) -> (Vec<String>, Vec<String>) {
    let mut section = DepSection::None;
    let mut dotted_candidate: Option<(String, DepKind)> = None;
    let mut nesting = 0i32;
    let mut normal = BTreeSet::new();
    let mut dev = BTreeSet::new();

    for raw_line in manifest.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if nesting == 0 && line.starts_with('[') && line.ends_with(']') && !line.starts_with("[[") {
            if let Some((cand, kind)) = dotted_candidate.take() {
                record_dep(cand, kind, self_pkg, known_packages, &mut normal, &mut dev);
            }
            let (next_sec, dotted_pkg) = classify_section_header(&line[1..line.len() - 1]);
            section = next_sec;
            if let (DepSection::Dotted(kind), Some(pkg)) = (next_sec, dotted_pkg) {
                dotted_candidate = Some((pkg, kind));
            }
            continue;
        }
        if nesting == 0
            && line.starts_with("[[")
            && let Some((cand, kind)) = dotted_candidate.take()
        {
            record_dep(cand, kind, self_pkg, known_packages, &mut normal, &mut dev);
            section = DepSection::None;
        }
        if nesting == 0
            && let Some((lhs, rhs)) = line.split_once('=')
        {
            let key = lhs.trim().trim_matches('"').trim_matches('\'');
            match section {
                DepSection::Table(kind) => {
                    let pkg =
                        extract_inline_package_override(rhs).unwrap_or_else(|| key.to_string());
                    record_dep(pkg, kind, self_pkg, known_packages, &mut normal, &mut dev);
                }
                DepSection::Dotted(_) if key == "package" => {
                    let mut vals = Vec::new();
                    collect_quoted_strings(rhs, &mut vals);
                    if let (Some(override_name), Some((cand, _))) =
                        (vals.into_iter().next(), dotted_candidate.as_mut())
                    {
                        *cand = override_name;
                    }
                }
                _ => {}
            }
        }
        update_nesting_depth(line, &mut nesting);
    }
    if let Some((cand, kind)) = dotted_candidate.take() {
        record_dep(cand, kind, self_pkg, known_packages, &mut normal, &mut dev);
    }
    (normal.into_iter().collect(), dev.into_iter().collect())
}

/// Computes the transitive forward dependency closure starting from `root_packages`.
#[must_use]
pub fn compute_dep_closure(
    crates: &[WorkspaceCrate],
    root_packages: &[&str],
    include_root_dev_deps: bool,
) -> BTreeSet<String> {
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    for root_pkg in root_packages {
        let Some(root_krate) = crates.iter().find(|c| c.package_name == *root_pkg) else {
            continue;
        };
        visited.insert(root_krate.package_name.clone());
        let deps: Vec<&String> = if include_root_dev_deps {
            root_krate
                .normal_deps
                .iter()
                .chain(root_krate.dev_deps.iter())
                .collect()
        } else {
            root_krate.normal_deps.iter().collect()
        };
        for dep in deps {
            if visited.insert(dep.clone()) {
                queue.push_back(dep.clone());
            }
        }
    }
    while let Some(pkg) = queue.pop_front() {
        if let Some(krate) = crates.iter().find(|c| c.package_name == pkg) {
            for dep in &krate.normal_deps {
                if visited.insert(dep.clone()) {
                    queue.push_back(dep.clone());
                }
            }
        }
    }
    visited
}

/// Computes the set of workspace packages transitively reachable from web root crates.
#[must_use]
pub fn compute_web_package_set(crates: &[WorkspaceCrate]) -> BTreeSet<String> {
    let mut roots: Vec<&str> = WEB_ROOT_PACKAGES.to_vec();
    for krate in crates {
        if krate.metadata.gui_role.is_gui()
            && !roots.iter().any(|existing| *existing == krate.package_name)
        {
            roots.push(krate.package_name.as_str());
        }
    }
    compute_dep_closure(crates, &roots, true)
}

/// Loads all workspace member crates, their metadata, and inter-workspace dependency edges.
#[must_use]
pub fn load_workspace_crates(root: &Path) -> Vec<WorkspaceCrate> {
    let Ok(root_toml) = fs::read_to_string(root.join("Cargo.toml")) else {
        return Vec::new();
    };
    let Ok(dirs) = parse_workspace_members_std(&root_toml) else {
        return Vec::new();
    };
    let mut manifests = Vec::with_capacity(dirs.len());
    let mut known_packages = BTreeSet::new();

    for raw_dir in dirs {
        let dir = raw_dir
            .replace('\\', "/")
            .trim_start_matches("./")
            .trim_end_matches('/')
            .to_string();
        let member_root = root.join(&dir);
        let fallback = dir.rsplit('/').next().unwrap_or(&dir);
        let manifest = fs::read_to_string(member_root.join("Cargo.toml")).unwrap_or_default();
        let package_name =
            parse_package_name_std(&manifest).unwrap_or_else(|| fallback.to_string());
        let edition = parse_package_edition_std(&manifest).unwrap_or_else(|| "2024".to_string());
        known_packages.insert(package_name.clone());
        manifests.push((dir, member_root, manifest, package_name, edition));
    }

    let mut crates = Vec::with_capacity(manifests.len());
    for (dir, member_root, manifest, package_name, edition) in manifests {
        let has_lib = member_root.join("src/lib.rs").is_file()
            || manifest.lines().any(|l| l.trim() == "[lib]");
        let has_bins = member_root.join("src/main.rs").is_file()
            || member_root.join("src/bin").is_dir()
            || manifest.lines().any(|l| l.trim() == "[[bin]]");
        let is_proc_macro = is_proc_macro_manifest(&manifest);
        let metadata = parse_oxidize_metadata_std(&manifest);
        let (normal_deps, dev_deps) =
            parse_workspace_deps(&manifest, &package_name, &known_packages);
        crates.push(WorkspaceCrate {
            dir,
            package_name,
            edition,
            has_lib,
            has_bins,
            is_proc_macro,
            is_web: false,
            metadata,
            normal_deps,
            dev_deps,
        });
    }

    let web_set = compute_web_package_set(&crates);
    for krate in &mut crates {
        krate.is_web =
            web_set.contains(&krate.package_name) && krate.metadata.wasm_target != Some(false);
    }
    crates
}

/// Expands `direct` crates to include all transitive reverse normal-dependents and direct dev-dependents.
#[must_use]
pub fn expand_reverse_dependents<'a>(
    direct: &[&'a WorkspaceCrate],
    crates: &'a [WorkspaceCrate],
) -> Vec<&'a WorkspaceCrate> {
    let mut normal_closure: BTreeSet<&str> = BTreeSet::new();
    let mut queue: VecDeque<&str> = VecDeque::new();
    for krate in direct {
        if normal_closure.insert(krate.package_name.as_str()) {
            queue.push_back(krate.package_name.as_str());
        }
    }
    while let Some(target_pkg) = queue.pop_front() {
        for candidate in crates {
            if candidate.normal_deps.iter().any(|d| d == target_pkg)
                && normal_closure.insert(candidate.package_name.as_str())
            {
                queue.push_back(candidate.package_name.as_str());
            }
        }
    }

    let mut affected = normal_closure.clone();
    for candidate in crates {
        if candidate
            .dev_deps
            .iter()
            .any(|d| normal_closure.contains(d.as_str()))
        {
            affected.insert(candidate.package_name.as_str());
        }
    }

    crates
        .iter()
        .filter(|c| affected.contains(c.package_name.as_str()))
        .collect()
}
