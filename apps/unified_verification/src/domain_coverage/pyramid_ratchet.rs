//! Fail-closed, ratcheted per-crate 6-tier scientific verification pyramid coverage gate.

use crate::doc_audit::manifest_model::{PackageManifest, WorkspaceManifestModel};
use crate::whitelist::{PyramidCoverageConfig, WHITELIST_FILE_NAME};
#[cfg(all(not(target_arch = "wasm32"), feature = "scientific"))]
use crate::whitelist::{ROOT_ONLY_WHITELIST_CANDIDATES, load_whitelist_strict};
use oxidize_traceability::traceability::CANONICAL_PYRAMID_TIERS;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
#[cfg(all(not(target_arch = "wasm32"), feature = "scientific"))]
use std::path::Path;

/// Outcome of auditing live per-crate 6-tier pyramid attribution against `[pyramid_coverage]`.
#[cfg(any(not(target_arch = "wasm32"), test))]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PyramidCoverageAudit {
    /// Fail-closed gate violations (missing/unlisted crates, unlinked crates, dropped tiers, stale floors).
    pub violations: Vec<String>,
    /// Advisory prompts when live execution covers new tiers not yet locked into `[pyramid_coverage]`.
    pub ratchet_prompts: Vec<String>,
    /// Total covered crate-tier cells in live execution across all math crates.
    pub covered_cells: usize,
    /// Total crate-tier cells (`math_crates.len() * 6`).
    pub total_cells: usize,
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn live_tiers_for_crate(
    krate: &str,
    tier_crate_counts: &BTreeMap<String, BTreeMap<String, usize>>,
) -> BTreeSet<&'static str> {
    let mut covered = BTreeSet::new();
    for &tier in &CANONICAL_PYRAMID_TIERS {
        let count = tier_crate_counts
            .get(tier)
            .and_then(|m| m.get(krate))
            .copied()
            .unwrap_or(0);
        if count > 0 {
            covered.insert(tier);
        }
    }
    covered
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn requires_scientific_verification_dep(required_tiers: &[String]) -> bool {
    required_tiers.iter().any(|t| t != "Tier6_Formal")
}

fn audit_single_math_crate(
    pkg: &PackageManifest,
    sv_pkg: &PackageManifest,
    config: &PyramidCoverageConfig,
    live: &BTreeSet<&'static str>,
    audit: &mut PyramidCoverageAudit,
) -> usize {
    let Some(required_tiers) = config.crates.get(&pkg.name) else {
        audit.violations.push(format!(
            "[PYRAMID_COVERAGE] Math crate `{}` ({}) is missing from `[pyramid_coverage.crates]` in `{WHITELIST_FILE_NAME}`.\n  Remediation: Add `{} = [...]` under `[pyramid_coverage.crates]` in `{WHITELIST_FILE_NAME}`.",
            pkg.name, pkg.member_dir, pkg.name
        ));
        return 0;
    };

    if requires_scientific_verification_dep(required_tiers)
        && !sv_pkg.normal_deps.contains(&pkg.name)
    {
        audit.violations.push(format!(
            "[PYRAMID_COVERAGE] Math crate `{}` declares Tier 1-5 floor coverage but is not linked in `{}/Cargo.toml`.\n  Remediation: Add `{}` to `[dependencies]` in `{}/Cargo.toml`.",
            pkg.name, sv_pkg.member_dir, pkg.name, sv_pkg.member_dir
        ));
    }

    let required_set: BTreeSet<&str> = required_tiers.iter().map(String::as_str).collect();
    for &req_tier in &required_set {
        if !live.contains(req_tier) {
            audit.violations.push(format!(
                "[PYRAMID_COVERAGE] Regression: math crate `{}` dropped required tier `{req_tier}` (0 live checks).\n  Remediation: Restore passing `{req_tier}` verification for `{}`.",
                pkg.name, pkg.name
            ));
        }
    }
    for &live_tier in live {
        if !required_set.contains(live_tier) {
            audit.ratchet_prompts.push(format!(
                "Crate `{}` now passes `{live_tier}`; add `\"{live_tier}\"` under `[pyramid_coverage.crates]` and raise `min_covered_cells` in `{WHITELIST_FILE_NAME}` to lock in coverage.",
                pkg.name
            ));
        }
    }
    required_tiers.len()
}

/// Audits live per-crate 6-tier attribution against `[pyramid_coverage]` floors for all math crates.
#[must_use]
pub fn audit_pyramid_coverage(
    model: &WorkspaceManifestModel,
    config: &PyramidCoverageConfig,
    tier_crate_counts: &BTreeMap<String, BTreeMap<String, usize>>,
) -> PyramidCoverageAudit {
    let math_pkgs = model.math_pkgs();
    if math_pkgs.is_empty() {
        return PyramidCoverageAudit {
            violations: vec![
                "[PYRAMID_COVERAGE] Fail-closed empty math crate roster: zero crates discovered under `crates/01_pure`, `crates/02_engines`, or `crates/03_domains`."
                    .to_string(),
            ],
            ..PyramidCoverageAudit::default()
        };
    }
    let Some(sv_pkg) = model.packages_by_name.get("scientific_verification") else {
        return PyramidCoverageAudit {
            violations: vec![
                "[PYRAMID_COVERAGE] Fail-closed manifest error: `scientific_verification` package not found in workspace."
                    .to_string(),
            ],
            ..PyramidCoverageAudit::default()
        };
    };

    let math_names: BTreeSet<&str> = math_pkgs.iter().map(|p| p.name.as_str()).collect();
    let mut audit = PyramidCoverageAudit {
        total_cells: math_pkgs.len() * CANONICAL_PYRAMID_TIERS.len(),
        ..PyramidCoverageAudit::default()
    };

    for cfg_crate in config.crates.keys() {
        if !math_names.contains(cfg_crate.as_str()) {
            audit.violations.push(format!(
                "[PYRAMID_COVERAGE] Unknown or non-math crate `{cfg_crate}` listed in `[pyramid_coverage.crates]`.\n  Remediation: Remove `{cfg_crate}` from `verification_whitelist.toml`."
            ));
        }
    }

    let mut floor_cell_sum = 0usize;
    for pkg in &math_pkgs {
        let live = live_tiers_for_crate(&pkg.name, tier_crate_counts);
        audit.covered_cells += live.len();
        floor_cell_sum += audit_single_math_crate(pkg, sv_pkg, config, &live, &mut audit);
    }

    if floor_cell_sum < config.min_covered_cells {
        audit.violations.push(format!(
            "[PYRAMID_COVERAGE] Stale floor: sum of per-crate floors ({floor_cell_sum}) is below `min_covered_cells` ({}).",
            config.min_covered_cells
        ));
    }
    if audit.covered_cells < config.min_covered_cells {
        audit.violations.push(format!(
            "[PYRAMID_COVERAGE] Regression: live covered cells ({}/{}) fell below `min_covered_cells` ({}).",
            audit.covered_cells, audit.total_cells, config.min_covered_cells
        ));
    }
    audit
}

/// Formats a deterministic per-crate 6-tier pyramid coverage matrix and aggregate percentage.
#[cfg(any(not(target_arch = "wasm32"), test))]
#[must_use]
pub fn format_pyramid_coverage_matrix(
    model: &WorkspaceManifestModel,
    tier_crate_counts: &BTreeMap<String, BTreeMap<String, usize>>,
) -> String {
    let math_pkgs = model.math_pkgs();
    let mut out = String::new();
    let _ = writeln!(out, "=== Per-Crate 6-Tier Pyramid Coverage Matrix ===");
    let _ = writeln!(
        out,
        "{:<24} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4}  {:>6}",
        "Crate", "T1", "T2", "T3", "T4", "T5", "T6", "Tiers"
    );
    let mut tier_totals = [0usize; 6];
    let mut total_covered = 0usize;
    for pkg in &math_pkgs {
        let mut row_covered = 0usize;
        let mut cells = [const { String::new() }; 6];
        for (idx, &tier) in CANONICAL_PYRAMID_TIERS.iter().enumerate() {
            let count = tier_crate_counts
                .get(tier)
                .and_then(|m| m.get(&pkg.name))
                .copied()
                .unwrap_or(0);
            if count > 0 {
                row_covered += 1;
                tier_totals[idx] += 1;
                cells[idx] = format!("{count}");
            } else {
                cells[idx] = "-".to_string();
            }
        }
        total_covered += row_covered;
        let _ = writeln!(
            out,
            "{:<24} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4}  {:>2}/6",
            pkg.name, cells[0], cells[1], cells[2], cells[3], cells[4], cells[5], row_covered
        );
    }
    let total_cells = math_pkgs.len() * CANONICAL_PYRAMID_TIERS.len();
    let pct = if total_cells > 0 {
        (total_covered as f64 / total_cells as f64) * 100.0
    } else {
        0.0
    };
    let _ = writeln!(
        out,
        "{:<24} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4}  {total_covered}/{total_cells} ({pct:.2}%)",
        "Covered crates/tier",
        tier_totals[0],
        tier_totals[1],
        tier_totals[2],
        tier_totals[3],
        tier_totals[4],
        tier_totals[5]
    );
    out
}

/// Loads workspace manifests and `[pyramid_coverage]` from `workspace_root`, prints the
/// deterministic coverage matrix, and enforces the fail-closed per-crate ratchet gate.
#[cfg(all(not(target_arch = "wasm32"), feature = "scientific"))]
#[must_use]
pub fn check_pyramid_coverage_in_dir(
    workspace_root: &Path,
    tier_crate_counts: &BTreeMap<String, BTreeMap<String, usize>>,
) -> bool {
    let model = match WorkspaceManifestModel::load(workspace_root) {
        Ok(m) => m,
        Err(err) => {
            eprintln!(
                "[!] [PYRAMID_COVERAGE] Fail-closed manifest load error in {}: {err}",
                workspace_root.display()
            );
            return false;
        }
    };
    let wl_path = workspace_root.join(WHITELIST_FILE_NAME);
    let wl = match load_whitelist_strict(Some(&wl_path), ROOT_ONLY_WHITELIST_CANDIDATES) {
        Ok(w) => w,
        Err(err) => {
            eprintln!("[!] [PYRAMID_COVERAGE] Fail-closed whitelist load error: {err}");
            return false;
        }
    };
    let Some(cfg) = wl.pyramid_coverage else {
        eprintln!(
            "[!] [PYRAMID_COVERAGE] Missing `[pyramid_coverage]` section in {}.",
            wl_path.display()
        );
        return false;
    };

    print!(
        "{}",
        format_pyramid_coverage_matrix(&model, tier_crate_counts)
    );
    let audit = audit_pyramid_coverage(&model, &cfg, tier_crate_counts);
    for prompt in &audit.ratchet_prompts {
        println!("[INFO] [PYRAMID_COVERAGE] {prompt}");
    }
    if audit.violations.is_empty() {
        let pct = if audit.total_cells > 0 {
            (audit.covered_cells as f64 / audit.total_cells as f64) * 100.0
        } else {
            0.0
        };
        println!(
            "[+] Verified per-crate 6-tier pyramid coverage ratchet: {}/{} cells ({pct:.2}% >= floor {}).",
            audit.covered_cells, audit.total_cells, cfg.min_covered_cells
        );
        return true;
    }
    for v in &audit.violations {
        eprintln!("[!] {v}");
    }
    false
}
