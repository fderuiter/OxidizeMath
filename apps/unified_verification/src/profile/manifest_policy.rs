use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use toml::Value;

const DEP_SECTIONS: &[&str] = &["dependencies", "dev-dependencies", "build-dependencies"];

/// Workspace-level license and dependency inheritance policy derived from root `Cargo.toml`.
#[derive(Clone, Debug, Default)]
pub(super) struct WorkspaceManifestPolicyContext {
    pub(super) has_workspace_license: bool,
    pub(super) require_member_licenses: bool,
    pub(super) has_workspace_deps: bool,
    pub(super) workspace_dep_features: BTreeMap<String, BTreeSet<String>>,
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

pub(super) fn build_manifest_policy_context(root_parsed: &Value) -> WorkspaceManifestPolicyContext {
    let ws_pkg = root_parsed.get("workspace").and_then(|w| w.get("package"));
    let has_workspace_license = ws_pkg
        .and_then(|p| p.get("license"))
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());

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

    WorkspaceManifestPolicyContext {
        has_workspace_license,
        require_member_licenses: has_workspace_license,
        has_workspace_deps: ws_deps.is_some(),
        workspace_dep_features,
    }
}

pub(super) fn check_member_license(
    path: &Path,
    parsed: &Value,
    policy: &WorkspaceManifestPolicyContext,
) -> bool {
    match parsed.get("package").and_then(|p| p.get("license")) {
        Some(Value::String(lic)) if !lic.trim().is_empty() => true,
        Some(Value::Table(tbl))
            if tbl.len() == 1 && tbl.get("workspace").and_then(Value::as_bool) == Some(true) =>
        {
            if policy.has_workspace_license {
                true
            } else {
                eprintln!(
                    "[!] License policy violation in {}: `license.workspace = true` requires [workspace.package].license in root Cargo.toml",
                    path.display()
                );
                false
            }
        }
        _ if !policy.require_member_licenses => true,
        _ => {
            eprintln!(
                "[!] License policy violation in {}: missing [package].license (set `license.workspace = true` or an explicit SPDX expression)",
                path.display()
            );
            false
        }
    }
}

fn check_single_dep_entry(
    path: &Path,
    section: &str,
    dep_name: &str,
    dep_val: &Value,
    policy: &WorkspaceManifestPolicyContext,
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
) -> bool {
    let mut passed = true;
    for (dep_name, dep_val) in table {
        if !check_single_dep_entry(path, section, dep_name, dep_val, policy) {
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
    let mut passed = true;
    for section in DEP_SECTIONS {
        if let Some(table) = parsed.get(*section).and_then(Value::as_table)
            && !check_dep_table(path, section, table, policy)
        {
            passed = false;
        }
    }
    if let Some(targets) = parsed.get("target").and_then(Value::as_table) {
        for (cfg_key, target_val) in targets {
            for section in DEP_SECTIONS {
                if let Some(table) = target_val.get(*section).and_then(Value::as_table) {
                    let full_section = format!("target.{cfg_key}.{section}");
                    if !check_dep_table(path, &full_section, table, policy) {
                        passed = false;
                    }
                }
            }
        }
    }
    passed
}
