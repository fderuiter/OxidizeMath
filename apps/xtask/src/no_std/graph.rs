//! Cargo dependency-graph leak auditing and unification-safe batch planning.

use super::discover::LeakPolicy;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

/// Per-package active feature fingerprint extracted from `cargo tree`.
///
/// Maps each local path/workspace crate to its exact active feature set and each
/// non-proc-macro external crate to its active `{std, alloc}` subset. Two crates can
/// share a Cargo batch without altering active features iff they agree on every
/// package present in both fingerprints.
pub type FeatureFingerprint = BTreeMap<String, BTreeSet<String>>;

fn parse_tree_line(raw_line: &str) -> Option<(&str, &str)> {
    let mut line = raw_line.trim();
    if line.is_empty() || line.contains("(proc-macro)") {
        return None;
    }
    if let Some(stripped) = line.strip_suffix("(*)") {
        line = stripped.trim_end();
    }
    let (pkg_part, rest) = line.rsplit_once('[')?;
    let features_body = rest.strip_suffix(']')?;
    Some((pkg_part.trim(), features_body))
}

/// Scans `cargo tree -e normal --prefix none -f "{p} [{f}]"` output against `policy`.
#[must_use]
pub fn find_feature_leaks(cargo_tree_output: &str, policy: LeakPolicy) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut leaks = Vec::new();
    for raw_line in cargo_tree_output.lines() {
        let Some((pkg_part, features_body)) = parse_tree_line(raw_line) else {
            continue;
        };
        for feat in features_body.split(',').map(str::trim) {
            if !feat.is_empty() && policy.forbids(feat) {
                let entry = format!("{pkg_part} activates `{feat}`");
                if seen.insert(entry.clone()) {
                    leaks.push(entry);
                }
            }
        }
    }
    leaks
}

/// Extracts a unification-safety [`FeatureFingerprint`] from `cargo tree` output.
#[must_use]
pub fn parse_feature_fingerprint(cargo_tree_output: &str) -> FeatureFingerprint {
    let mut fingerprint: FeatureFingerprint = BTreeMap::new();
    for raw_line in cargo_tree_output.lines() {
        let Some((pkg_part, features_body)) = parse_tree_line(raw_line) else {
            continue;
        };
        let is_local_path_crate = pkg_part.contains('(') && pkg_part.ends_with(')');
        let entry = fingerprint.entry(pkg_part.to_string()).or_default();
        for feat in features_body
            .split(',')
            .map(str::trim)
            .filter(|f| !f.is_empty())
        {
            if is_local_path_crate || matches!(feat, "std" | "alloc") {
                entry.insert(feat.to_string());
            }
        }
    }
    fingerprint
}

fn fingerprints_compatible(batch_map: &FeatureFingerprint, candidate: &FeatureFingerprint) -> bool {
    candidate
        .iter()
        .all(|(pkg, feats)| batch_map.get(pkg).is_none_or(|existing| existing == feats))
}

/// Partitions `(package_name, fingerprint)` entries into deterministic unification-safe batches.
#[must_use]
pub fn plan_unification_safe_batches(entries: &[(String, FeatureFingerprint)]) -> Vec<Vec<String>> {
    let mut batches: Vec<(Vec<String>, FeatureFingerprint)> = Vec::new();
    for (pkg, fingerprint) in entries {
        let mut placed = false;
        for (batch_pkgs, batch_map) in &mut batches {
            if fingerprints_compatible(batch_map, fingerprint) {
                batch_pkgs.push(pkg.clone());
                for (dep, feats) in fingerprint {
                    batch_map
                        .entry(dep.clone())
                        .or_insert_with(|| feats.clone());
                }
                placed = true;
                break;
            }
        }
        if !placed {
            batches.push((vec![pkg.clone()], fingerprint.clone()));
        }
    }
    batches.into_iter().map(|(pkgs, _)| pkgs).collect()
}

/// Executes `cargo tree` for a single package and feature leg, returning raw stdout.
pub fn run_cargo_tree(
    ws_root: &Path,
    package_name: &str,
    edges: &str,
    cargo_args: &[&str],
) -> Result<String, String> {
    let mut tree_args = vec!["tree", "-e", edges, "--prefix", "none", "-p", package_name];
    tree_args.extend_from_slice(cargo_args);
    tree_args.extend_from_slice(&["-f", "{p} [{f}]"]);

    let output = Command::new("cargo")
        .current_dir(ws_root)
        .args(&tree_args)
        .output()
        .map_err(|e| format!("Failed to execute cargo tree for {package_name}: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "cargo tree ({edges}) failed for {package_name} ({}):\n{}",
            cargo_args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Audits a package's normal dependency graph for forbidden `std`/`alloc` activations
/// and returns its parsed normal-dependency [`FeatureFingerprint`].
pub fn audit_normal_graph(
    ws_root: &Path,
    package_name: &str,
    leg_label: &str,
    cargo_args: &[&str],
    policy: Option<LeakPolicy>,
) -> Result<FeatureFingerprint, String> {
    let stdout = run_cargo_tree(ws_root, package_name, "normal", cargo_args)?;
    if let Some(leak_policy) = policy {
        let leaks = find_feature_leaks(&stdout, leak_policy);
        if !leaks.is_empty() {
            let details = leaks
                .into_iter()
                .map(|leak| format!("  - {leak}"))
                .collect::<Vec<_>>()
                .join("\n");
            return Err(format!(
                "`{package_name}` leaked {} under leg `{leg_label}` ({}):\n{details}",
                leak_policy.forbidden_label(),
                cargo_args.join(" ")
            ));
        }
    }
    Ok(parse_feature_fingerprint(&stdout))
}
