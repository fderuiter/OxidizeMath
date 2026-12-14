use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};

/// Canonical workspace whitelist manifest filename.
pub const WHITELIST_FILE_NAME: &str = "verification_whitelist.toml";

/// Default candidate paths searched when resolving `verification_whitelist.toml`.
pub const WORKSPACE_WHITELIST_CANDIDATES: &[&str] = &[
    "verification_whitelist.toml",
    "../../verification_whitelist.toml",
];

/// Configuration for `workflow_linter` loaded from `verification_whitelist.toml`.
#[derive(Deserialize, Debug, Clone, Default)]
pub struct WorkflowLinterConfig {
    /// Explicit job-level write permission exceptions for deployment workflows.
    #[serde(default, alias = "allowed_job_permissions")]
    pub exceptions: Vec<JobPermissionException>,
}

/// Scoped exception allowing specific write permissions on a named job in a specific workflow.
#[derive(Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct JobPermissionException {
    /// Relative path to the workflow file (e.g., `.github/workflows/pages.yml`).
    pub workflow: String,
    /// Job identifier within the `jobs` mapping (e.g., `deploy`).
    pub job: String,
    /// Permission scopes explicitly permitted to use `write` on this job (e.g., `["pages", "id-token"]`).
    #[serde(default, alias = "permissions", alias = "write_scopes")]
    pub allow_write: Vec<String>,
    /// Optional human-readable justification for the exception.
    #[serde(default)]
    pub reason: Option<String>,
}

/// Supply-chain and Tier 5 security gate policy loaded from `[security]` in `verification_whitelist.toml`.
#[derive(Deserialize, Debug, Clone, Default, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SecurityConfig {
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

/// Validates `[security]` entries from `verification_whitelist.toml`.
pub fn validate_security_config(
    cfg: &SecurityConfig,
    path: &Path,
) -> Result<(), crate::CiVerificationError> {
    if cfg.allowed_sources.iter().any(|s| s.trim().is_empty()) {
        return Err(crate::CiVerificationError::InvalidConfig(format!(
            "Invalid [security] allowed_sources in {}: entries must be non-empty",
            path.display()
        )));
    }
    if cfg.allowed_licenses.iter().any(|s| s.trim().is_empty()) {
        return Err(crate::CiVerificationError::InvalidConfig(format!(
            "Invalid [security] allowed_licenses in {}: entries must be non-empty",
            path.display()
        )));
    }
    if cfg
        .required_security_crates
        .iter()
        .any(|s| s.trim().is_empty())
    {
        return Err(crate::CiVerificationError::InvalidConfig(format!(
            "Invalid [security] required_security_crates in {}: entries must be non-empty",
            path.display()
        )));
    }
    for entry in &cfg.ignored_advisories {
        let id = entry.id.trim();
        let valid_prefix = id.starts_with("RUSTSEC-") || id.starts_with("GHSA-");
        if !valid_prefix || entry.krate.trim().is_empty() || entry.reason.trim().is_empty() {
            return Err(crate::CiVerificationError::InvalidConfig(format!(
                "Invalid [[security.ignored_advisories]] entry `{id}` in {}: id must start with RUSTSEC-/GHSA- and crate and reason must be non-empty",
                path.display()
            )));
        }
    }
    Ok(())
}

/// Validates `[workflow_linter]` entries from `verification_whitelist.toml`.
pub fn validate_workflow_linter_config(
    cfg: &WorkflowLinterConfig,
    path: &Path,
) -> Result<(), crate::CiVerificationError> {
    for exc in &cfg.exceptions {
        if exc.workflow.trim().is_empty()
            || exc.job.trim().is_empty()
            || exc.allow_write.iter().any(|s| s.trim().is_empty())
        {
            return Err(crate::CiVerificationError::InvalidConfig(format!(
                "Invalid [workflow_linter] exception in {}: workflow, job, and allow_write scopes must be non-empty",
                path.display()
            )));
        }
    }
    Ok(())
}

/// Subset of `verification_whitelist.toml` consumed by zero-AST CI gates.
#[derive(Deserialize, Debug, Clone, Default)]
pub struct CiWhitelistSections {
    /// `[security]` supply-chain policy table.
    #[serde(default)]
    pub security: Option<SecurityConfig>,
    /// `[workflow_linter]` exception table.
    #[serde(default)]
    pub workflow_linter: Option<WorkflowLinterConfig>,
}

/// Resolves the first existing whitelist path from an explicit slice of candidate paths.
pub fn resolve_whitelist_path<P: AsRef<Path>>(candidates: &[P]) -> Option<PathBuf> {
    candidates
        .iter()
        .map(AsRef::as_ref)
        .find(|candidate| candidate.exists())
        .map(Path::to_path_buf)
}

/// Locates `verification_whitelist.toml` relative to the current working directory or workspace root.
#[must_use]
pub fn find_whitelist_path() -> Option<PathBuf> {
    resolve_whitelist_path(WORKSPACE_WHITELIST_CANDIDATES).or_else(|| {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        workspace_manifest::find_workspace_root(&cwd)
            .map(|root| root.join(WHITELIST_FILE_NAME))
            .filter(|candidate| candidate.exists())
    })
}

fn read_ci_whitelist(path: &Path) -> Result<CiWhitelistSections, String> {
    let content = fs::read_to_string(path)
        .map_err(|err| format!("Failed to read {}: {}", path.display(), err))?;
    let parsed = toml::from_str::<CiWhitelistSections>(&content)
        .map_err(|err| format!("Failed to parse {}: {}", path.display(), err))?;
    if let Some(cfg) = &parsed.security {
        validate_security_config(cfg, path).map_err(|e| e.to_string())?;
    }
    Ok(parsed)
}

/// Loads CI whitelist sections strictly, failing closed on read errors or invalid TOML.
pub(crate) fn load_ci_whitelist_strict<P: AsRef<Path>>(
    explicit_path: Option<&Path>,
    candidates: &[P],
) -> Result<CiWhitelistSections, String> {
    if let Some(path) = explicit_path {
        return read_ci_whitelist(path);
    }
    let Some(resolved) = resolve_whitelist_path(candidates) else {
        return Ok(CiWhitelistSections::default());
    };
    read_ci_whitelist(&resolved)
}

/// Loads CI whitelist sections with fallback semantics, returning defaults when missing or invalid.
pub fn load_ci_whitelist_or_default<P: AsRef<Path>>(
    explicit_path: Option<&Path>,
    candidates: &[P],
) -> CiWhitelistSections {
    load_ci_whitelist_strict(explicit_path, candidates).unwrap_or_default()
}

/// Matches a workflow path against a configured relative path using forward-slash normalization.
pub(crate) fn workflow_path_matches_normalized(path: &Path, configured: &str) -> bool {
    let raw_actual = path.to_string_lossy().replace('\\', "/");
    let norm_actual = raw_actual.trim_start_matches("./");
    let raw_expected = configured.replace('\\', "/");
    let norm_expected = raw_expected.trim_start_matches("./");
    if norm_expected.is_empty() {
        return false;
    }
    if norm_expected.ends_with('/') {
        let trimmed = norm_expected.trim_end_matches('/');
        !trimmed.is_empty()
            && (norm_actual == trimmed
                || norm_actual.starts_with(&format!("{trimmed}/"))
                || norm_actual.contains(&format!("/{trimmed}/")))
    } else {
        norm_actual == norm_expected || norm_actual.ends_with(&format!("/{norm_expected}"))
    }
}
