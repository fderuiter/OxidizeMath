use oxidize_traceability::traceability::CANONICAL_PYRAMID_TIERS;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Monotonic per-crate 6-tier scientific verification pyramid coverage floor loaded from
/// `[pyramid_coverage]` in `verification_whitelist.toml`.
#[derive(Deserialize, Debug, Clone, Default, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct PyramidCoverageConfig {
    /// Minimum aggregate covered crate-tier cells required across all math crates.
    #[serde(default)]
    pub min_covered_cells: usize,
    /// Per-crate list of required covered canonical pyramid tiers (`crate_name -> [tier_name]`).
    #[serde(default)]
    pub crates: BTreeMap<String, Vec<String>>,
}

/// Validates `[pyramid_coverage]` entries in `verification_whitelist.toml`.
pub(crate) fn validate_pyramid_coverage_config(
    cfg: &PyramidCoverageConfig,
    path: &Path,
) -> Result<(), String> {
    if cfg.crates.is_empty() {
        return Err(format!(
            "Invalid [pyramid_coverage] in {}: [pyramid_coverage.crates] must be non-empty",
            path.display()
        ));
    }
    let mut total_floor_cells = 0usize;
    for (krate, tiers) in &cfg.crates {
        if krate.trim().is_empty() {
            return Err(format!(
                "Invalid [pyramid_coverage.crates] entry in {}: crate name must be non-empty",
                path.display()
            ));
        }
        let mut seen = BTreeSet::new();
        for tier in tiers {
            if !CANONICAL_PYRAMID_TIERS.contains(&tier.as_str()) {
                return Err(format!(
                    "Invalid [pyramid_coverage.crates] tier `{tier}` for crate `{krate}` in {}: expected one of {:?}",
                    path.display(),
                    CANONICAL_PYRAMID_TIERS
                ));
            }
            if !seen.insert(tier.as_str()) {
                return Err(format!(
                    "Duplicate [pyramid_coverage.crates] tier `{tier}` for crate `{krate}` in {}",
                    path.display()
                ));
            }
        }
        total_floor_cells += tiers.len();
    }
    if total_floor_cells < cfg.min_covered_cells {
        return Err(format!(
            "Invalid [pyramid_coverage] in {}: sum of per-crate tier floors ({total_floor_cells}) is below min_covered_cells ({})",
            path.display(),
            cfg.min_covered_cells
        ));
    }
    Ok(())
}
