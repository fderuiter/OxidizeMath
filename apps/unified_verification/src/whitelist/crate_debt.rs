use super::verify_suite::OptOutAllowEntry;
use super::{
    CohesionConfig, DocVerificationConfig, IndexGuardConfig, MissingDocsConfig,
    VerificationDebtConfig, VerificationWhitelist, VerifySuiteConfig,
};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

pub const CRATE_DEBT_FILE_NAME: &str = "verification_debt.toml";

/// Per-crate sidecar schema loaded from `<crate_dir>/verification_debt.toml`.
#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub(crate) struct CrateDebtManifest {
    #[serde(default)]
    pub cohesion: Option<CrateCohesionDebt>,
    #[serde(default)]
    pub doc_verification: Option<CrateDocVerificationDebt>,
    #[serde(default)]
    pub index_guard: Option<IndexGuardConfig>,
    #[serde(default)]
    pub missing_docs: Option<CrateMissingDocsDebt>,
    #[serde(default)]
    pub verification_debt: Option<CrateVerificationDebt>,
    #[serde(default)]
    pub verify_suite: Option<CrateVerifySuiteDebt>,
}

#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub(crate) struct CrateCohesionDebt {
    #[serde(default)]
    pub impl_shard_caps: BTreeMap<String, usize>,
    #[serde(default)]
    pub unguarded_path_caps: BTreeMap<String, usize>,
}

#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub(crate) struct CrateDocVerificationDebt {
    #[serde(default, alias = "approved_rust_ignore_fences")]
    pub approved_ignore_fences: BTreeMap<String, usize>,
    #[serde(default)]
    pub min_src_doctests: BTreeMap<String, usize>,
}

#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub(crate) struct CrateMissingDocsDebt {
    #[serde(default, alias = "caps", alias = "max_counts")]
    pub files: BTreeMap<String, usize>,
}

#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub(crate) struct CrateVerificationDebt {
    #[serde(default, alias = "reason_caps")]
    pub opt_out_reasons: BTreeMap<String, usize>,
    #[serde(default, alias = "crate_caps")]
    pub crate_opt_out_caps: BTreeMap<String, usize>,
    #[serde(default, alias = "file_caps")]
    pub file_opt_out_caps: BTreeMap<String, usize>,
    #[serde(default)]
    pub alloc_ok_reasons: BTreeMap<String, usize>,
    #[serde(default)]
    pub crate_alloc_ok_caps: BTreeMap<String, usize>,
}

#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub(crate) struct CrateVerifySuiteDebt {
    #[serde(default)]
    pub opt_outs: Vec<OptOutAllowEntry>,
}

struct CrateOwner<'a> {
    pkg_name: &'a str,
    member_dir: &'a str,
    debt_path: &'a Path,
}

fn has_parent_traversal(path: &str) -> bool {
    path.split('/').any(|seg| seg == "..")
}

fn ensure_package_key_owned(
    key: &str,
    section: &str,
    owner: &CrateOwner<'_>,
) -> Result<(), String> {
    let norm = key.trim().replace('\\', "/");
    let clean = norm.trim_start_matches("./").trim_end_matches('/');
    if clean.is_empty() || (clean != owner.pkg_name && clean != owner.member_dir) {
        return Err(format!(
            "Cross-crate [{section}] key `{key}` in {}: expected `{}` (crate `{}`)",
            owner.debt_path.display(),
            owner.pkg_name,
            owner.member_dir
        ));
    }
    Ok(())
}

fn ensure_impl_shard_key_owned(
    key: &str,
    section: &str,
    owner: &CrateOwner<'_>,
) -> Result<(), String> {
    let Some((scope, ty)) = key.split_once(':') else {
        return Err(format!(
            "Invalid [{section}] key `{key}` in {}: expected `<package>:<Type>` for `{}`",
            owner.debt_path.display(),
            owner.pkg_name
        ));
    };
    let norm_scope = scope.trim().replace('\\', "/");
    let clean_scope = norm_scope.trim_start_matches("./").trim_end_matches('/');
    if ty.trim().is_empty() || (clean_scope != owner.pkg_name && clean_scope != owner.member_dir) {
        return Err(format!(
            "Cross-crate [{section}] key `{key}` in {}: expected scope `{}` (crate `{}`)",
            owner.debt_path.display(),
            owner.pkg_name,
            owner.member_dir
        ));
    }
    Ok(())
}

fn ensure_file_key_owned(key: &str, section: &str, owner: &CrateOwner<'_>) -> Result<(), String> {
    let norm = key.trim().replace('\\', "/");
    let clean = norm.trim_start_matches("./");
    if clean.is_empty() || has_parent_traversal(clean) {
        return Err(format!(
            "Invalid [{section}] path `{key}` in {}: path must be non-empty and relative to `{}`",
            owner.debt_path.display(),
            owner.member_dir
        ));
    }
    if let Some((pkg, rel)) = clean.split_once(':') {
        let rel_clean = rel.trim();
        if pkg.trim() == owner.pkg_name && !rel_clean.is_empty() && !has_parent_traversal(rel_clean)
        {
            return Ok(());
        }
    } else if clean == owner.member_dir || clean.starts_with(&format!("{}/", owner.member_dir)) {
        return Ok(());
    }
    Err(format!(
        "Cross-crate [{section}] path `{key}` in {}: must belong to `{}` (`{}`)",
        owner.debt_path.display(),
        owner.pkg_name,
        owner.member_dir
    ))
}

fn insert_unique_cap(
    target: &mut BTreeMap<String, usize>,
    key: String,
    cap: usize,
    section: &str,
    debt_path: &Path,
) -> Result<(), String> {
    if cap == 0 {
        return Err(format!(
            "Invalid [{section}] entry `{key}` in {}: cap must be >= 1",
            debt_path.display()
        ));
    }
    if target.contains_key(&key) {
        return Err(format!(
            "Duplicate [{section}] key `{key}` in {}: already defined in root verification_whitelist.toml or another crate manifest",
            debt_path.display()
        ));
    }
    target.insert(key, cap);
    Ok(())
}

fn merge_reason_totals(
    target: &mut BTreeMap<String, usize>,
    root_reasons: &BTreeSet<String>,
    incoming: BTreeMap<String, usize>,
    section: &str,
    debt_path: &Path,
) -> Result<(), String> {
    for (reason, cap) in incoming {
        if reason.trim().is_empty() || cap == 0 {
            return Err(format!(
                "Invalid [{section}] entry `{reason}` in {}: reason must be non-empty and cap must be >= 1",
                debt_path.display()
            ));
        }
        if root_reasons.contains(&reason) {
            return Err(format!(
                "Duplicate [{section}] reason `{reason}` in {}: already defined in root verification_whitelist.toml",
                debt_path.display()
            ));
        }
        let slot = target.entry(reason.clone()).or_insert(0);
        *slot = slot.checked_add(cap).ok_or_else(|| {
            format!(
                "Overflow summing [{section}] reason `{reason}` in {}",
                debt_path.display()
            )
        })?;
    }
    Ok(())
}

fn merge_cohesion(
    merged: &mut VerificationWhitelist,
    incoming: CrateCohesionDebt,
    owner: &CrateOwner<'_>,
) -> Result<(), String> {
    let target = merged.cohesion.get_or_insert_with(CohesionConfig::default);
    for (key, cap) in incoming.impl_shard_caps {
        ensure_impl_shard_key_owned(&key, "cohesion.impl_shard_caps", owner)?;
        insert_unique_cap(
            &mut target.impl_shard_caps,
            key,
            cap,
            "cohesion.impl_shard_caps",
            owner.debt_path,
        )?;
    }
    for (key, cap) in incoming.unguarded_path_caps {
        ensure_file_key_owned(&key, "cohesion.unguarded_path_caps", owner)?;
        insert_unique_cap(
            &mut target.unguarded_path_caps,
            key,
            cap,
            "cohesion.unguarded_path_caps",
            owner.debt_path,
        )?;
    }
    Ok(())
}

fn merge_doc_verification(
    merged: &mut VerificationWhitelist,
    incoming: CrateDocVerificationDebt,
    owner: &CrateOwner<'_>,
) -> Result<(), String> {
    let target = merged
        .doc_verification
        .get_or_insert_with(DocVerificationConfig::default);
    if !incoming.approved_ignore_fences.is_empty() {
        let fences = target
            .approved_ignore_fences
            .get_or_insert_with(BTreeMap::new);
        for (key, cap) in incoming.approved_ignore_fences {
            ensure_file_key_owned(&key, "doc_verification.approved_ignore_fences", owner)?;
            insert_unique_cap(
                fences,
                key,
                cap,
                "doc_verification.approved_ignore_fences",
                owner.debt_path,
            )?;
        }
    }
    if !incoming.min_src_doctests.is_empty() {
        let floors = target.min_src_doctests.get_or_insert_with(BTreeMap::new);
        for (key, floor) in incoming.min_src_doctests {
            ensure_package_key_owned(&key, "doc_verification.min_src_doctests", owner)?;
            insert_unique_cap(
                floors,
                key,
                floor,
                "doc_verification.min_src_doctests",
                owner.debt_path,
            )?;
        }
    }
    Ok(())
}

fn merge_verification_debt(
    merged: &mut VerificationWhitelist,
    incoming: CrateVerificationDebt,
    root_opt_out_reasons: &BTreeSet<String>,
    root_alloc_ok_reasons: &BTreeSet<String>,
    owner: &CrateOwner<'_>,
) -> Result<(), String> {
    let target = merged
        .verification_debt
        .get_or_insert_with(VerificationDebtConfig::default);
    merge_reason_totals(
        &mut target.opt_out_reasons,
        root_opt_out_reasons,
        incoming.opt_out_reasons,
        "verification_debt.opt_out_reasons",
        owner.debt_path,
    )?;
    for (key, cap) in incoming.crate_opt_out_caps {
        ensure_package_key_owned(&key, "verification_debt.crate_opt_out_caps", owner)?;
        insert_unique_cap(
            &mut target.crate_opt_out_caps,
            key,
            cap,
            "verification_debt.crate_opt_out_caps",
            owner.debt_path,
        )?;
    }
    for (key, cap) in incoming.file_opt_out_caps {
        ensure_file_key_owned(&key, "verification_debt.file_opt_out_caps", owner)?;
        insert_unique_cap(
            &mut target.file_opt_out_caps,
            key,
            cap,
            "verification_debt.file_opt_out_caps",
            owner.debt_path,
        )?;
    }
    merge_reason_totals(
        &mut target.alloc_ok_reasons,
        root_alloc_ok_reasons,
        incoming.alloc_ok_reasons,
        "verification_debt.alloc_ok_reasons",
        owner.debt_path,
    )?;
    for (key, cap) in incoming.crate_alloc_ok_caps {
        ensure_package_key_owned(&key, "verification_debt.crate_alloc_ok_caps", owner)?;
        insert_unique_cap(
            &mut target.crate_alloc_ok_caps,
            key,
            cap,
            "verification_debt.crate_alloc_ok_caps",
            owner.debt_path,
        )?;
    }
    Ok(())
}

fn merge_verify_suite_opt_outs(
    merged: &mut VerificationWhitelist,
    verify_suite: Option<CrateVerifySuiteDebt>,
    owner: &CrateOwner<'_>,
) -> Result<(), String> {
    let Some(vs) = verify_suite else {
        return Ok(());
    };
    let target = merged
        .verify_suite
        .get_or_insert_with(VerifySuiteConfig::default);
    for entry in vs.opt_outs {
        if entry.reason.trim().is_empty() {
            return Err(format!(
                "Invalid [[verify_suite.opt_outs]] entry in {}: reason must be non-empty",
                owner.debt_path.display()
            ));
        }
        ensure_file_key_owned(&entry.path, "verify_suite.opt_outs", owner)?;
        if target
            .opt_outs
            .iter()
            .any(|e| e.path == entry.path && e.reason == entry.reason)
        {
            return Err(format!(
                "Duplicate [[verify_suite.opt_outs]] entry (`{}`, `{}`) in {}",
                entry.path,
                entry.reason,
                owner.debt_path.display()
            ));
        }
        target.opt_outs.push(entry);
    }
    Ok(())
}

fn merge_index_guard_and_missing_docs(
    merged: &mut VerificationWhitelist,
    index_guard: Option<IndexGuardConfig>,
    missing_docs: Option<CrateMissingDocsDebt>,
    owner: &CrateOwner<'_>,
) -> Result<(), String> {
    if let Some(ig) = index_guard {
        super::index_guard::validate_index_guard_config(&ig, owner.debt_path)?;
        let target = merged
            .index_guard
            .get_or_insert_with(IndexGuardConfig::default);
        for entry in ig.exemptions {
            ensure_file_key_owned(&entry.file, "index_guard.exemptions", owner)?;
            if target
                .exemptions
                .iter()
                .any(|e| e.file == entry.file && e.function == entry.function)
            {
                return Err(format!(
                    "Duplicate [[index_guard.exemptions]] entry (`{}`, `{}`) in {}",
                    entry.file,
                    entry.function,
                    owner.debt_path.display()
                ));
            }
            target.exemptions.push(entry);
        }
    }
    if let Some(md) = missing_docs {
        let target = merged
            .missing_docs
            .get_or_insert_with(MissingDocsConfig::default);
        for (key, cap) in md.files {
            ensure_file_key_owned(&key, "missing_docs.files", owner)?;
            insert_unique_cap(
                &mut target.files,
                key,
                cap,
                "missing_docs.files",
                owner.debt_path,
            )?;
        }
    }
    Ok(())
}

/// Discovers and merges all `<crate_dir>/verification_debt.toml` manifests under the workspace
/// containing `root_whitelist_path`, failing closed on malformed TOML, unknown fields, cross-crate
/// entries, or duplicate keys.
pub(crate) fn merge_workspace_crate_debt_manifests(
    root_whitelist_path: &Path,
    merged: &mut VerificationWhitelist,
) -> Result<(), String> {
    let ws_root = match root_whitelist_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if !ws_root.join("Cargo.toml").is_file() {
        return Ok(());
    }
    let Ok(packages) = workspace_manifest::discover_workspace_packages_std(ws_root) else {
        return Ok(());
    };
    let root_opt_out_reasons: BTreeSet<String> = merged
        .verification_debt
        .as_ref()
        .map(|d| d.opt_out_reasons.keys().cloned().collect())
        .unwrap_or_default();
    let root_alloc_ok_reasons: BTreeSet<String> = merged
        .verification_debt
        .as_ref()
        .map(|d| d.alloc_ok_reasons.keys().cloned().collect())
        .unwrap_or_default();

    for pkg in packages {
        let debt_path = ws_root.join(&pkg.member_path).join(CRATE_DEBT_FILE_NAME);
        if !debt_path.exists() {
            continue;
        }
        let content = fs::read_to_string(&debt_path)
            .map_err(|err| format!("Failed to read {}: {}", debt_path.display(), err))?;
        let parsed = toml::from_str::<CrateDebtManifest>(&content)
            .map_err(|err| format!("Failed to parse {}: {}", debt_path.display(), err))?;
        let owner = CrateOwner {
            pkg_name: &pkg.package_name,
            member_dir: &pkg.member_path,
            debt_path: &debt_path,
        };
        if let Some(cohesion) = parsed.cohesion {
            merge_cohesion(merged, cohesion, &owner)?;
        }
        if let Some(doc_ver) = parsed.doc_verification {
            merge_doc_verification(merged, doc_ver, &owner)?;
        }
        if let Some(debt) = parsed.verification_debt {
            merge_verification_debt(
                merged,
                debt,
                &root_opt_out_reasons,
                &root_alloc_ok_reasons,
                &owner,
            )?;
        }
        merge_verify_suite_opt_outs(merged, parsed.verify_suite, &owner)?;
        merge_index_guard_and_missing_docs(
            merged,
            parsed.index_guard,
            parsed.missing_docs,
            &owner,
        )?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "crate_debt_tests.rs"]
mod tests;
