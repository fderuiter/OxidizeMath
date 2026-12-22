//! Fail-closed tier, intra-`01_pure`, vendored, and full-graph cycle checks for `WorkspaceManifestModel`.

use super::manifest_model::PackageManifest;
use crate::dag_gate::{DagTier, effective_dag_tier, pure01_subrank};
use oxidize_traceability::workspace::{MaturityLevel, ReleaseRole, TierKind, WorkspacePackageMeta};
use std::collections::{BTreeMap, BTreeSet};

fn is_tooling_pkg(name: &str) -> bool {
    matches!(
        name,
        "xtask" | "unified_verification" | "ci_verification" | "markdown_tests"
    )
}

fn is_vendored_pkg(pkg: &PackageManifest) -> bool {
    pkg.effective_release_role == Some(ReleaseRole::Vendored)
        || pkg.effective_tier == Some(TierKind::Vendored)
}

fn check_vendored_edge(
    pkg: &PackageManifest,
    pkg_tier: TierKind,
    dep_pkg: &PackageManifest,
    kind: &str,
    violations: &mut Vec<String>,
) -> bool {
    let src_vendored = is_vendored_pkg(pkg);
    let dst_vendored = is_vendored_pkg(dep_pkg);
    if src_vendored {
        if !dst_vendored
            && let Some(dep_tier) = dep_pkg.effective_tier
            && dep_tier > TierKind::Engines02
        {
            violations.push(format!(
                "{}/Cargo.toml: Vendored tier violation in [{kind}]: vendored crate `{}` cannot depend on `{}` ({}) above `02_engines`",
                pkg.member_dir,
                pkg.name,
                dep_pkg.name,
                dep_tier.as_str()
            ));
        }
        return true;
    }
    if dst_vendored {
        if pkg_tier < TierKind::Bindings04 {
            violations.push(format!(
                "{}/Cargo.toml: Vendored tier violation in [{kind}]: `{}` ({}) cannot depend on vendored crate `{}` (restricted to `04_bindings` and `apps`)",
                pkg.member_dir,
                pkg.name,
                pkg_tier.as_str(),
                dep_pkg.name
            ));
        }
        return true;
    }
    false
}

fn check_manifest_edge(
    pkg: &PackageManifest,
    pkg_tier: TierKind,
    dep_pkg: &PackageManifest,
    kind: &str,
    violations: &mut Vec<String>,
) {
    if is_tooling_pkg(&pkg.name) {
        return;
    }
    if is_tooling_pkg(&dep_pkg.name) {
        violations.push(format!(
            "{}/Cargo.toml: Tooling dependency violation in [{kind}]: `{}` ({}) cannot depend on developer tooling crate `{}`",
            pkg.member_dir,
            pkg.name,
            pkg_tier.as_str(),
            dep_pkg.name
        ));
        return;
    }
    if check_vendored_edge(pkg, pkg_tier, dep_pkg, kind, violations) {
        return;
    }

    let Some(dep_tier) = dep_pkg.effective_tier else {
        return;
    };
    let pkg_dag = effective_dag_tier(&pkg.name, pkg_tier);
    let dep_dag = effective_dag_tier(&dep_pkg.name, dep_tier);
    if pkg_tier == TierKind::Pure01
        && dep_tier == TierKind::Pure01
        && pure01_subrank(&dep_pkg.name) > pure01_subrank(&pkg.name)
    {
        violations.push(format!(
            "{}/Cargo.toml: Intra-tier `01_pure` violation in [{kind}]: `{}` cannot depend upward on `{}` (`diagnostics`/`federated_registry`/`oxidize_core` < `math_commons` < `02_engines` < `pure_math`)",
            pkg.member_dir, pkg.name, dep_pkg.name
        ));
    } else if matches!((pkg_dag, dep_dag), (Some(src), Some(dst)) if dst > src) {
        violations.push(format!(
            "{}/Cargo.toml: Tier violation in [{kind}]: `{}` ({}) cannot depend on higher-tier `{}` ({})",
            pkg.member_dir,
            pkg.name,
            pkg_dag.map_or(pkg_tier.as_str(), DagTier::as_str),
            dep_pkg.name,
            dep_dag.map_or(dep_tier.as_str(), DagTier::as_str)
        ));
    } else if pkg_tier == TierKind::Domains03 && dep_tier == TierKind::Domains03 {
        violations.push(format!(
            "{}/Cargo.toml: Cross-domain dependency violation in [{kind}]: Tier 3 crate `{}` cannot depend on sibling Tier 3 crate `{}` (promote shared math primitives to `pure_math` or lower-tier engines instead)",
            pkg.member_dir, pkg.name, dep_pkg.name
        ));
    }
}

pub(super) fn audit_manifest_tier_dependencies(
    packages: &BTreeMap<String, PackageManifest>,
) -> Vec<String> {
    let mut violations = Vec::new();
    for pkg in packages.values() {
        let ws_meta = WorkspacePackageMeta {
            member_path: pkg.member_dir.clone(),
            package_name: pkg.name.clone(),
            metadata: pkg.metadata.clone(),
            is_vendored_patch: is_vendored_pkg(pkg),
        };
        if ws_meta.is_security_mandatory() && !ws_meta.is_security_required() {
            violations.push(format!(
                "{}/Cargo.toml: [package.metadata.oxidize].security_required cannot be `false` for `{}` (`{}` maturity in mandatory tier/role); set `security_required = true` and add `tests/security_*.rs`",
                pkg.member_dir,
                pkg.name,
                pkg.metadata.maturity.map_or("unknown", MaturityLevel::as_str)
            ));
        }
        if let Some(dir_tier) = TierKind::from_member_path(&pkg.member_dir)
            && let Some(decl_tier) = pkg.metadata.tier
            && dir_tier != decl_tier
        {
            violations.push(format!(
                "{}/Cargo.toml: [package.metadata.oxidize].tier `{}` conflicts with directory tier `{}`",
                pkg.member_dir,
                decl_tier.as_str(),
                dir_tier.as_str()
            ));
        }
        let Some(pkg_tier) = pkg.effective_tier else {
            continue;
        };
        for (kind, deps) in [
            ("dependencies", &pkg.normal_deps),
            ("build-dependencies", &pkg.build_deps),
            ("dev-dependencies", &pkg.dev_deps),
        ] {
            for dep_name in deps {
                if dep_name == &pkg.name {
                    continue;
                }
                if let Some(dep_pkg) = packages.get(dep_name) {
                    check_manifest_edge(pkg, pkg_tier, dep_pkg, kind, &mut violations);
                }
            }
        }
    }
    detect_all_dep_cycles(packages, &mut violations);
    violations
}

fn detect_all_dep_cycles(
    packages: &BTreeMap<String, PackageManifest>,
    violations: &mut Vec<String>,
) {
    let mut state: BTreeMap<&str, u8> = BTreeMap::new();
    for name in packages.keys() {
        if state.get(name.as_str()).copied().unwrap_or(0) == 0 {
            let mut stack = Vec::new();
            dfs_cycle(name, packages, &mut state, &mut stack, violations);
        }
    }
}

fn dfs_cycle<'a>(
    curr: &'a str,
    packages: &'a BTreeMap<String, PackageManifest>,
    state: &mut BTreeMap<&'a str, u8>,
    stack: &mut Vec<&'a str>,
    violations: &mut Vec<String>,
) {
    state.insert(curr, 1);
    stack.push(curr);
    if let Some(pkg) = packages.get(curr) {
        let all_deps: BTreeSet<&str> = pkg
            .normal_deps
            .iter()
            .chain(&pkg.dev_deps)
            .chain(&pkg.build_deps)
            .map(String::as_str)
            .collect();
        for dep in all_deps {
            if dep == curr {
                continue;
            }
            let Some(dep_pkg) = packages.get(dep) else {
                continue;
            };
            let dep_key = dep_pkg.name.as_str();
            match state.get(dep_key).copied().unwrap_or(0) {
                0 => dfs_cycle(dep_key, packages, state, stack, violations),
                1 => violations.push(format!(
                    "Workspace dependency cycle detected involving `{curr}` -> `{dep_key}` ({})",
                    stack.join(" -> ")
                )),
                _ => {}
            }
        }
    }
    stack.pop();
    state.insert(curr, 2);
}
