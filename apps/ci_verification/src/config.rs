use crate::date::{SimpleDate, current_utc_date, parse_iso_date};
use serde::Deserialize;
use std::collections::BTreeMap;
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
#[derive(Deserialize, Debug, Clone, Default, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct WorkflowLinterConfig {
    /// Explicit job-level write permission exceptions for deployment and security workflows.
    #[serde(default, alias = "allowed_job_permissions")]
    pub exceptions: Vec<JobPermissionException>,
    /// Minimum release cooldown in days required on Dependabot version updates.
    #[serde(default)]
    pub min_dependabot_cooldown_days: Option<u64>,
    /// Maximum `open-pull-requests-limit` permitted on any single Dependabot ecosystem entry.
    #[serde(default)]
    pub max_dependabot_open_prs_per_ecosystem: Option<u64>,
    /// Maximum combined `open-pull-requests-limit` permitted across Dependabot entries sharing a schedule slot.
    #[serde(default)]
    pub max_dependabot_open_prs_per_slot: Option<u64>,
    /// Required Dependabot ecosystem entries expected in `.github/dependabot.yml`.
    #[serde(default)]
    pub required_dependabot_ecosystems: Vec<RequiredDependabotEcosystem>,
    /// Required security workflows and action prefixes expected under `.github/workflows/`.
    #[serde(default)]
    pub required_security_workflows: Vec<RequiredSecurityWorkflow>,
    /// Required release workflow policies (deployment environment and attestation/SBOM actions).
    #[serde(default)]
    pub required_release_policies: Vec<RequiredReleasePolicy>,
}

impl WorkflowLinterConfig {
    /// Returns `true` when any Dependabot, security workflow, or release policy is configured.
    #[must_use]
    pub fn has_supply_chain_policy(&self) -> bool {
        self.min_dependabot_cooldown_days.is_some()
            || self.max_dependabot_open_prs_per_ecosystem.is_some()
            || self.max_dependabot_open_prs_per_slot.is_some()
            || !self.required_dependabot_ecosystems.is_empty()
            || !self.required_security_workflows.is_empty()
            || !self.required_release_policies.is_empty()
    }
}

/// Required package ecosystem entry enforced in `.github/dependabot.yml`.
#[derive(Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RequiredDependabotEcosystem {
    /// Dependabot `package-ecosystem` identifier (e.g., `"cargo"`, `"github-actions"`, `"pip"`, `"npm"`).
    pub ecosystem: String,
    /// Expected manifest `directory` path in `.github/dependabot.yml` (e.g., `"/"`).
    pub directory: String,
}

/// Required security workflow and action prefix enforced under `.github/workflows/`.
#[derive(Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RequiredSecurityWorkflow {
    /// Relative workflow path (e.g., `".github/workflows/codeql.yml"`).
    pub workflow: String,
    /// Required action repository/prefix invoked by at least one step (e.g., `"github/codeql-action/"`).
    pub action_prefix: String,
}

/// Required release workflow protections enforced under `.github/workflows/`.
#[derive(Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RequiredReleasePolicy {
    /// Relative workflow path (e.g., `".github/workflows/ci-release.yml"`).
    pub workflow: String,
    /// Job identifier within the `jobs` mapping (e.g., `"publish-release"`).
    pub job: String,
    /// Whether the target job must declare a non-empty deployment `environment`.
    #[serde(default)]
    pub require_environment: bool,
    /// Required action prefixes that must each be invoked by at least one step in the job.
    #[serde(default)]
    pub required_action_prefixes: Vec<String>,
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
    /// Audited advisory exemptions with mandatory crate binding, reason, and UTC expiry date.
    #[serde(default)]
    pub ignored_advisories: Vec<IgnoredAdvisoryEntry>,
    /// Offline runtime and toolchain end-of-life (EOL) policy table.
    #[serde(default)]
    pub toolchain_eol: Option<ToolchainEolConfig>,
}

/// Offline runtime and toolchain end-of-life (EOL) policy loaded from `[security.toolchain_eol]`.
#[derive(Deserialize, Debug, Clone, Default, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ToolchainEolConfig {
    /// Minimum supported Rust channel version (e.g., `"1.90.0"`).
    #[serde(default)]
    pub min_rust: Option<String>,
    /// Minimum supported Lean 4 version (e.g., `"4.14.0"`).
    #[serde(default)]
    pub min_lean: Option<String>,
    /// Minimum supported Python version (e.g., `"3.11"`).
    #[serde(default)]
    pub min_python: Option<String>,
    /// Minimum supported Node.js version (e.g., `"22.0.0"`).
    #[serde(default)]
    pub min_node: Option<String>,
    /// Explicit EOL dates (`YYYY-MM-DD`) keyed by `"<runtime>:<version>"` (e.g., `"python:3.10"`).
    #[serde(default)]
    pub eol_dates: BTreeMap<String, String>,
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
    /// Mandatory UTC expiration date (`YYYY-MM-DD`) after which the exemption fails closed.
    pub expires_on: String,
    /// Optional UTC review reminder date (`YYYY-MM-DD`, must be `<= expires_on`).
    #[serde(default)]
    pub review_by: Option<String>,
}

fn validate_ignored_advisories(
    entries: &[IgnoredAdvisoryEntry],
    path: &Path,
    today: SimpleDate,
) -> Result<(), crate::CiVerificationError> {
    for entry in entries {
        let id = entry.id.trim();
        let valid_prefix = id.starts_with("RUSTSEC-") || id.starts_with("GHSA-");
        if !valid_prefix || entry.krate.trim().is_empty() || entry.reason.trim().is_empty() {
            return Err(crate::CiVerificationError::InvalidConfig(format!(
                "Invalid [[security.ignored_advisories]] entry `{id}` in {}: id must start with RUSTSEC-/GHSA- and crate and reason must be non-empty",
                path.display()
            )));
        }
        let expires_on = parse_iso_date(&entry.expires_on).map_err(|err| {
            crate::CiVerificationError::InvalidConfig(format!(
                "Invalid expires_on on [[security.ignored_advisories]] entry `{id}` in {}: {err}",
                path.display()
            ))
        })?;
        if today > expires_on {
            return Err(crate::CiVerificationError::InvalidConfig(format!(
                "Advisory exemption `{id}` for crate `{}` in {} expired on {expires_on} (today is {today} UTC); upgrade the dependency or renew with a documented review",
                entry.krate,
                path.display()
            )));
        }
        if let Some(raw_review) = entry.review_by.as_deref() {
            let review_by = parse_iso_date(raw_review).map_err(|err| {
                crate::CiVerificationError::InvalidConfig(format!(
                    "Invalid review_by on [[security.ignored_advisories]] entry `{id}` in {}: {err}",
                    path.display()
                ))
            })?;
            if review_by > expires_on {
                return Err(crate::CiVerificationError::InvalidConfig(format!(
                    "Invalid [[security.ignored_advisories]] entry `{id}` in {}: review_by ({review_by}) must be <= expires_on ({expires_on})",
                    path.display()
                )));
            }
            if today >= review_by {
                eprintln!(
                    "[!] Advisory exemption `{id}` for crate `{}` is due for review (review_by={review_by}, expires_on={expires_on})",
                    entry.krate
                );
            }
        }
    }
    Ok(())
}

fn validate_toolchain_eol_config(
    eol: &ToolchainEolConfig,
    path: &Path,
) -> Result<(), crate::CiVerificationError> {
    for (field, value) in [
        ("min_rust", eol.min_rust.as_deref()),
        ("min_lean", eol.min_lean.as_deref()),
        ("min_python", eol.min_python.as_deref()),
        ("min_node", eol.min_node.as_deref()),
    ] {
        if let Some(raw) = value
            && (raw.trim().is_empty()
                || !raw.trim().bytes().all(|b| b.is_ascii_digit() || b == b'.'))
        {
            return Err(crate::CiVerificationError::InvalidConfig(format!(
                "Invalid [security.toolchain_eol] {field} `{raw}` in {}: expected dotted numeric version",
                path.display()
            )));
        }
    }
    for (key, date_str) in &eol.eol_dates {
        let Some((runtime, version)) = key.split_once(':') else {
            return Err(crate::CiVerificationError::InvalidConfig(format!(
                "Invalid [security.toolchain_eol.eol_dates] key `{key}` in {}: expected `<runtime>:<version>`",
                path.display()
            )));
        };
        if runtime.trim().is_empty() || version.trim().is_empty() {
            return Err(crate::CiVerificationError::InvalidConfig(format!(
                "Invalid [security.toolchain_eol.eol_dates] key `{key}` in {}: runtime and version must be non-empty",
                path.display()
            )));
        }
        parse_iso_date(date_str).map_err(|err| {
            crate::CiVerificationError::InvalidConfig(format!(
                "Invalid [security.toolchain_eol.eol_dates] date for `{key}` in {}: {err}",
                path.display()
            ))
        })?;
    }
    Ok(())
}

/// Validates `[security]` entries from `verification_whitelist.toml` against a specific UTC date.
pub fn validate_security_config_on_date(
    cfg: &SecurityConfig,
    path: &Path,
    today: SimpleDate,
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
    validate_ignored_advisories(&cfg.ignored_advisories, path, today)?;
    if let Some(eol) = &cfg.toolchain_eol {
        validate_toolchain_eol_config(eol, path)?;
    }
    Ok(())
}

/// Validates `[security]` entries from `verification_whitelist.toml` against the current UTC date.
pub fn validate_security_config(
    cfg: &SecurityConfig,
    path: &Path,
) -> Result<(), crate::CiVerificationError> {
    validate_security_config_on_date(cfg, path, current_utc_date())
}

fn validate_required_release_policies(
    policies: &[RequiredReleasePolicy],
    path: &Path,
) -> Result<(), crate::CiVerificationError> {
    for entry in policies {
        let empty_prefix = entry
            .required_action_prefixes
            .iter()
            .any(|p| p.trim().is_empty());
        let no_controls = !entry.require_environment && entry.required_action_prefixes.is_empty();
        if entry.workflow.trim().is_empty()
            || entry.job.trim().is_empty()
            || empty_prefix
            || no_controls
        {
            return Err(crate::CiVerificationError::InvalidConfig(format!(
                "Invalid [[workflow_linter.required_release_policies]] entry in {}: workflow, job, and required_action_prefixes must be non-empty and enable at least one check",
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
    if cfg.min_dependabot_cooldown_days == Some(0) {
        return Err(crate::CiVerificationError::InvalidConfig(format!(
            "Invalid [workflow_linter] min_dependabot_cooldown_days in {}: must be greater than 0",
            path.display()
        )));
    }
    if cfg.max_dependabot_open_prs_per_ecosystem == Some(0) {
        return Err(crate::CiVerificationError::InvalidConfig(format!(
            "Invalid [workflow_linter] max_dependabot_open_prs_per_ecosystem in {}: must be greater than 0",
            path.display()
        )));
    }
    if cfg.max_dependabot_open_prs_per_slot == Some(0) {
        return Err(crate::CiVerificationError::InvalidConfig(format!(
            "Invalid [workflow_linter] max_dependabot_open_prs_per_slot in {}: must be greater than 0",
            path.display()
        )));
    }
    for entry in &cfg.required_dependabot_ecosystems {
        let dir = entry.directory.trim();
        if entry.ecosystem.trim().is_empty() || dir.is_empty() || !dir.starts_with('/') {
            return Err(crate::CiVerificationError::InvalidConfig(format!(
                "Invalid [[workflow_linter.required_dependabot_ecosystems]] entry in {}: ecosystem must be non-empty and directory must start with '/'",
                path.display()
            )));
        }
    }
    for entry in &cfg.required_security_workflows {
        if entry.workflow.trim().is_empty() || entry.action_prefix.trim().is_empty() {
            return Err(crate::CiVerificationError::InvalidConfig(format!(
                "Invalid [[workflow_linter.required_security_workflows]] entry in {}: workflow and action_prefix must be non-empty",
                path.display()
            )));
        }
    }
    validate_required_release_policies(&cfg.required_release_policies, path)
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
    if let Some(cfg) = &parsed.workflow_linter {
        validate_workflow_linter_config(cfg, path).map_err(|e| e.to_string())?;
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

#[cfg(test)]
mod tests;
