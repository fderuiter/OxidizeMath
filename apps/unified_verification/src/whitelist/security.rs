use serde::Deserialize;
use std::path::Path;

/// Supply-chain and Tier 5 security gate policy loaded from `[security]` in `verification_whitelist.toml`.
#[derive(Deserialize, Debug, Clone, Default, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct SecurityConfig {
    /// Allowed `source` strings for external packages in `Cargo.lock`.
    #[serde(default)]
    pub allowed_sources: Vec<String>,
    /// Allowed SPDX license identifiers for external crates in `cargo metadata`.
    #[serde(default)]
    pub allowed_licenses: Vec<String>,
    /// Maximum number of crate families permitted to resolve to multiple versions in `Cargo.lock`.
    #[serde(default)]
    pub max_duplicate_crate_families: Option<usize>,
    /// Maximum number of crate families permitted to resolve to multiple versions in the compiled host graph.
    #[serde(default)]
    pub max_host_duplicate_crate_families: Option<usize>,
    /// Math crates required to maintain `tests/security_*.rs` numerical boundary suites.
    #[serde(default)]
    pub required_security_crates: Vec<String>,
    /// Audited advisory exemptions with mandatory crate binding and human-readable justification.
    #[serde(default)]
    pub ignored_advisories: Vec<IgnoredAdvisoryEntry>,
}

/// Audited advisory exception loaded from `[[security.ignored_advisories]]`.
#[derive(Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct IgnoredAdvisoryEntry {
    /// Advisory identifier (`RUSTSEC-YYYY-NNNN` or `GHSA-...`).
    pub id: String,
    /// Affected crate name expected for this advisory.
    #[serde(rename = "crate")]
    pub krate: String,
    /// Mandatory documented justification explaining why the advisory is safe to ignore.
    pub reason: String,
}

pub(crate) fn validate_security_config(cfg: &SecurityConfig, path: &Path) -> Result<(), String> {
    if cfg.allowed_sources.iter().any(|s| s.trim().is_empty()) {
        return Err(format!(
            "Invalid [security] allowed_sources in {}: entries must be non-empty",
            path.display()
        ));
    }
    if cfg.allowed_licenses.iter().any(|s| s.trim().is_empty()) {
        return Err(format!(
            "Invalid [security] allowed_licenses in {}: entries must be non-empty",
            path.display()
        ));
    }
    if cfg
        .required_security_crates
        .iter()
        .any(|s| s.trim().is_empty())
    {
        return Err(format!(
            "Invalid [security] required_security_crates in {}: entries must be non-empty",
            path.display()
        ));
    }
    for entry in &cfg.ignored_advisories {
        let id = entry.id.trim();
        let valid_prefix = id.starts_with("RUSTSEC-") || id.starts_with("GHSA-");
        if !valid_prefix || entry.krate.trim().is_empty() || entry.reason.trim().is_empty() {
            return Err(format!(
                "Invalid [[security.ignored_advisories]] entry `{id}` in {}: id must start with RUSTSEC-/GHSA- and crate and reason must be non-empty",
                path.display()
            ));
        }
    }
    Ok(())
}
