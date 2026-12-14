use crate::manifest_cache::ManifestCache;
use oxidize_traceability::workspace::ReleaseRole;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use toml::Value;

const DEP_SECTIONS: &[&str] = &["dependencies", "dev-dependencies", "build-dependencies"];
const REQUIRED_STRING_METADATA: &[&str] = &[
    "description",
    "readme",
    "repository",
    "homepage",
    "documentation",
];
const REQUIRED_ARRAY_METADATA: &[&str] = &["keywords", "categories"];

/// Workspace-level license, discovery metadata, and dependency inheritance policy derived from root `Cargo.toml`.
#[derive(Clone, Debug, Default)]
pub(super) struct WorkspaceManifestPolicyContext {
    pub(super) ws_root: PathBuf,
    pub(super) workspace_license: Option<String>,
    pub(super) require_member_licenses: bool,
    pub(super) has_workspace_discovery_metadata: bool,
    pub(super) has_workspace_deps: bool,
    pub(super) workspace_dep_features: BTreeMap<String, BTreeSet<String>>,
    pub(super) member_versions: BTreeMap<String, String>,
    pub(super) packaging_enforced_crates: BTreeSet<String>,
}

fn is_non_empty_str(val: Option<&Value>) -> bool {
    val.and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty())
}

fn is_non_empty_str_array(val: Option<&Value>) -> bool {
    val.and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty() && a.iter().all(|v| is_non_empty_str(Some(v))))
}

fn is_workspace_inherited(val: Option<&Value>) -> bool {
    val.and_then(Value::as_table)
        .is_some_and(|t| t.len() == 1 && t.get("workspace").and_then(Value::as_bool) == Some(true))
}

fn extract_dep_features(spec: &Value) -> BTreeSet<String> {
    spec.get("features")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn collect_non_dev_path_dep_names(parsed: &Value) -> Vec<String> {
    let mut deps = Vec::new();
    for section in ["dependencies", "build-dependencies"] {
        if let Some(table) = parsed.get(section).and_then(Value::as_table) {
            for (k, v) in table {
                if let Some(tbl) = v.as_table()
                    && tbl.get("path").and_then(Value::as_str).is_some()
                {
                    let name = tbl.get("package").and_then(Value::as_str).unwrap_or(k);
                    deps.push(name.to_string());
                }
            }
        }
    }
    if let Some(targets) = parsed.get("target").and_then(Value::as_table) {
        for target_val in targets.values() {
            for section in ["dependencies", "build-dependencies"] {
                if let Some(table) = target_val.get(section).and_then(Value::as_table) {
                    for (k, v) in table {
                        if let Some(tbl) = v.as_table()
                            && tbl.get("path").and_then(Value::as_str).is_some()
                        {
                            let name = tbl.get("package").and_then(Value::as_str).unwrap_or(k);
                            deps.push(name.to_string());
                        }
                    }
                }
            }
        }
    }
    deps
}

fn resolve_member_packaging_graph(
    ws_root: &Path,
    workspace_members: &[&str],
    ws_version: Option<&str>,
    manifest_cache: &mut ManifestCache,
) -> (BTreeMap<String, String>, BTreeSet<String>) {
    let mut member_versions = BTreeMap::new();
    let mut release_crates = BTreeSet::new();
    let mut dep_graph: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for member in workspace_members {
        let path = crate::policy_audit::lint_policy::resolve_member_dir_in(ws_root, member)
            .join("Cargo.toml");
        let Ok(cached) = manifest_cache.get_or_load(&path) else {
            continue;
        };
        let parsed = &cached.parsed;
        let Some(pkg) = parsed.get("package") else {
            continue;
        };
        let Some(name) = pkg.get("name").and_then(Value::as_str) else {
            continue;
        };
        let resolved_ver = if is_workspace_inherited(pkg.get("version")) {
            ws_version.map(ToString::to_string)
        } else {
            pkg.get("version")
                .and_then(Value::as_str)
                .map(ToString::to_string)
        };
        if let Some(ver) = resolved_ver {
            member_versions.insert(name.to_string(), ver);
        }
        let is_release = pkg
            .get("metadata")
            .and_then(|m| m.get("oxidize"))
            .and_then(|o| o.get("release_role"))
            .and_then(Value::as_str)
            .and_then(ReleaseRole::parse_str)
            == Some(ReleaseRole::Release);
        if is_release {
            release_crates.insert(name.to_string());
        }
        dep_graph.insert(name.to_string(), collect_non_dev_path_dep_names(parsed));
    }

    let mut enforced = release_crates;
    let mut queue = VecDeque::new();
    if dep_graph.contains_key("oxidizemath") {
        queue.push_back("oxidizemath".to_string());
    }
    let mut visited = BTreeSet::new();
    while let Some(cur) = queue.pop_front() {
        if !visited.insert(cur.clone()) {
            continue;
        }
        enforced.insert(cur.clone());
        if let Some(neighbors) = dep_graph.get(&cur) {
            for dep in neighbors {
                if member_versions.contains_key(dep) && !visited.contains(dep) {
                    queue.push_back(dep.clone());
                }
            }
        }
    }

    (member_versions, enforced)
}

pub(super) fn build_manifest_policy_context(
    ws_root: &Path,
    root_parsed: &Value,
    workspace_members: &[&str],
    manifest_cache: &mut ManifestCache,
) -> WorkspaceManifestPolicyContext {
    let ws_pkg = root_parsed.get("workspace").and_then(|w| w.get("package"));
    let workspace_license = ws_pkg
        .and_then(|p| p.get("license"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let require_member_licenses = workspace_license.is_some();
    let ws_version = ws_pkg
        .and_then(|p| p.get("version"))
        .and_then(Value::as_str);
    let has_workspace_discovery_metadata = ws_pkg.is_some_and(|pkg| {
        ["repository", "homepage", "documentation"]
            .iter()
            .all(|k| is_non_empty_str(pkg.get(*k)))
            && REQUIRED_ARRAY_METADATA
                .iter()
                .all(|k| is_non_empty_str_array(pkg.get(*k)))
    });

    let mut workspace_dep_features = BTreeMap::new();
    let ws_deps = root_parsed
        .get("workspace")
        .and_then(|w| w.get("dependencies"))
        .and_then(Value::as_table);
    if let Some(table) = ws_deps {
        for (name, spec) in table {
            workspace_dep_features.insert(name.clone(), extract_dep_features(spec));
        }
    }

    let (member_versions, packaging_enforced_crates) =
        resolve_member_packaging_graph(ws_root, workspace_members, ws_version, manifest_cache);

    WorkspaceManifestPolicyContext {
        ws_root: ws_root.to_path_buf(),
        workspace_license,
        require_member_licenses,
        has_workspace_discovery_metadata,
        has_workspace_deps: ws_deps.is_some(),
        workspace_dep_features,
        member_versions,
        packaging_enforced_crates,
    }
}

pub(super) fn check_member_discovery_metadata(
    path: &Path,
    parsed: &Value,
    policy: &WorkspaceManifestPolicyContext,
) -> bool {
    if !policy.has_workspace_discovery_metadata {
        return true;
    }
    let Some(pkg) = parsed.get("package") else {
        return true;
    };
    let Some(name) = pkg.get("name").and_then(Value::as_str) else {
        return true;
    };
    if !policy.packaging_enforced_crates.contains(name) {
        return true;
    }

    let mut passed = true;
    for field in REQUIRED_STRING_METADATA {
        let val = pkg.get(*field);
        let ok = is_non_empty_str(val) || is_workspace_inherited(val);
        if !ok {
            eprintln!(
                "[!] Discovery metadata violation in {}: missing [package].{field} (set explicit value or `{field}.workspace = true`)",
                path.display()
            );
            passed = false;
        }
    }
    for field in REQUIRED_ARRAY_METADATA {
        let val = pkg.get(*field);
        let ok = is_non_empty_str_array(val) || is_workspace_inherited(val);
        if !ok {
            eprintln!(
                "[!] Discovery metadata violation in {}: missing [package].{field} (set non-empty array or `{field}.workspace = true`)",
                path.display()
            );
            passed = false;
        }
    }
    passed
}

pub(super) fn check_member_license(
    path: &Path,
    parsed: &Value,
    policy: &WorkspaceManifestPolicyContext,
) -> bool {
    let effective_license = match parsed.get("package").and_then(|p| p.get("license")) {
        Some(Value::String(lic)) if !lic.trim().is_empty() => Some(lic.trim()),
        Some(Value::Table(tbl))
            if tbl.len() == 1 && tbl.get("workspace").and_then(Value::as_bool) == Some(true) =>
        {
            if let Some(ws_lic) = policy.workspace_license.as_deref() {
                Some(ws_lic)
            } else {
                eprintln!(
                    "[!] License policy violation in {}: `license.workspace = true` requires [workspace.package].license in root Cargo.toml",
                    path.display()
                );
                return false;
            }
        }
        _ if !policy.require_member_licenses => None,
        _ => {
            eprintln!(
                "[!] License policy violation in {}: missing [package].license (set `license.workspace = true` or an explicit SPDX expression)",
                path.display()
            );
            return false;
        }
    };
    super::license_files::verify_member_license_files(
        path,
        parsed,
        &policy.ws_root,
        effective_license,
    )
}

fn check_path_dep_version(
    path: &Path,
    section: &str,
    dep_name: &str,
    tbl: &toml::map::Map<String, Value>,
    policy: &WorkspaceManifestPolicyContext,
    enforce_path_version: bool,
) -> bool {
    if !enforce_path_version || section.ends_with("dev-dependencies") {
        return true;
    }
    let declared_ver = tbl.get("version").and_then(Value::as_str);
    let actual_dep = tbl
        .get("package")
        .and_then(Value::as_str)
        .unwrap_or(dep_name);
    let Some(ver) = declared_ver.filter(|s| !s.trim().is_empty()) else {
        eprintln!(
            "[!] Dependency policy violation in {} [{section}]: path dependency `{dep_name}` must specify `version` alongside `path`",
            path.display()
        );
        return false;
    };
    if let Some(expected_ver) = policy.member_versions.get(actual_dep)
        && ver != expected_ver
    {
        eprintln!(
            "[!] Dependency policy violation in {} [{section}]: path dependency `{dep_name}` specifies version = \"{ver}\", expected \"{expected_ver}\"",
            path.display()
        );
        return false;
    }
    true
}

fn check_single_dep_entry(
    path: &Path,
    section: &str,
    dep_name: &str,
    dep_val: &Value,
    policy: &WorkspaceManifestPolicyContext,
    enforce_path_version: bool,
) -> bool {
    let Some(tbl) = dep_val.as_table() else {
        eprintln!(
            "[!] Dependency policy violation in {} [{section}]: inline external version on `{dep_name}` is forbidden; declare in [workspace.dependencies] and inherit via `{{ workspace = true }}`",
            path.display()
        );
        return false;
    };

    let is_ws = tbl.get("workspace").and_then(Value::as_bool) == Some(true);
    let is_path = tbl.get("path").and_then(Value::as_str).is_some();
    if !is_ws && !is_path {
        eprintln!(
            "[!] Dependency policy violation in {} [{section}]: external dependency `{dep_name}` must inherit from [workspace.dependencies] via `{{ workspace = true }}`",
            path.display()
        );
        return false;
    }

    if is_path
        && !check_path_dep_version(path, section, dep_name, tbl, policy, enforce_path_version)
    {
        return false;
    }

    if is_ws && policy.has_workspace_deps {
        let Some(root_feats) = policy.workspace_dep_features.get(dep_name) else {
            eprintln!(
                "[!] Dependency policy violation in {} [{section}]: `{dep_name}` sets `workspace = true` but is missing from root [workspace.dependencies]",
                path.display()
            );
            return false;
        };
        if let Some(member_feats) = tbl.get("features").and_then(Value::as_array) {
            let mut ok = true;
            for feat in member_feats.iter().filter_map(Value::as_str) {
                if root_feats.contains(feat) {
                    eprintln!(
                        "[!] Feature parity violation in {} [{section}]: redundant feature `{feat}` on `{dep_name}` is already enabled in root [workspace.dependencies]",
                        path.display()
                    );
                    ok = false;
                }
            }
            return ok;
        }
    }

    true
}

fn check_dep_table(
    path: &Path,
    section: &str,
    table: &toml::map::Map<String, Value>,
    policy: &WorkspaceManifestPolicyContext,
    enforce_path_version: bool,
) -> bool {
    let mut passed = true;
    for (dep_name, dep_val) in table {
        if !check_single_dep_entry(
            path,
            section,
            dep_name,
            dep_val,
            policy,
            enforce_path_version,
        ) {
            passed = false;
        }
    }
    passed
}

pub(super) fn check_member_external_deps_and_features(
    path: &Path,
    parsed: &Value,
    policy: &WorkspaceManifestPolicyContext,
) -> bool {
    let pkg_name = parsed
        .get("package")
        .and_then(|p| p.get("name"))
        .and_then(Value::as_str);
    let enforce_path_version = policy.has_workspace_discovery_metadata
        && pkg_name.is_some_and(|n| policy.packaging_enforced_crates.contains(n));

    let mut passed = true;
    for section in DEP_SECTIONS {
        if let Some(table) = parsed.get(*section).and_then(Value::as_table)
            && !check_dep_table(path, section, table, policy, enforce_path_version)
        {
            passed = false;
        }
    }
    if let Some(targets) = parsed.get("target").and_then(Value::as_table) {
        for (cfg_key, target_val) in targets {
            for section in DEP_SECTIONS {
                if let Some(table) = target_val.get(*section).and_then(Value::as_table) {
                    let full_section = format!("target.{cfg_key}.{section}");
                    if !check_dep_table(path, &full_section, table, policy, enforce_path_version) {
                        passed = false;
                    }
                }
            }
        }
    }
    passed
}
