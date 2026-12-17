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
mod tests {
    use super::*;

    #[test]
    fn test_workflow_linter_supply_chain_config_parsing_and_validation() {
        let raw = r#"
[workflow_linter]
min_dependabot_cooldown_days = 7
max_dependabot_open_prs_per_ecosystem = 4
max_dependabot_open_prs_per_slot = 4

[[workflow_linter.required_dependabot_ecosystems]]
ecosystem = "cargo"
directory = "/"

[[workflow_linter.required_security_workflows]]
workflow = ".github/workflows/codeql.yml"
action_prefix = "github/codeql-action/"

[[workflow_linter.required_release_policies]]
workflow = ".github/workflows/ci-release.yml"
job = "publish-release"
require_environment = true
required_action_prefixes = ["anchore/sbom-action@", "actions/attest-build-provenance@"]
"#;
        let parsed: CiWhitelistSections = toml::from_str(raw).expect("valid config");
        let cfg = parsed.workflow_linter.expect("workflow_linter section");
        assert!(cfg.has_supply_chain_policy());
        assert_eq!(cfg.min_dependabot_cooldown_days, Some(7));
        assert_eq!(cfg.max_dependabot_open_prs_per_ecosystem, Some(4));
        assert_eq!(cfg.max_dependabot_open_prs_per_slot, Some(4));
        assert_eq!(cfg.required_dependabot_ecosystems.len(), 1);
        assert_eq!(cfg.required_security_workflows.len(), 1);
        assert_eq!(cfg.required_release_policies.len(), 1);
        assert!(validate_workflow_linter_config(&cfg, Path::new("test.toml")).is_ok());

        let eco_cap_only = WorkflowLinterConfig {
            max_dependabot_open_prs_per_ecosystem: Some(4),
            ..Default::default()
        };
        assert!(eco_cap_only.has_supply_chain_policy());

        let slot_cap_only = WorkflowLinterConfig {
            max_dependabot_open_prs_per_slot: Some(4),
            ..Default::default()
        };
        assert!(slot_cap_only.has_supply_chain_policy());
    }

    #[test]
    fn test_workflow_linter_config_rejects_invalid_supply_chain_fields() {
        let zero_cooldown = WorkflowLinterConfig {
            min_dependabot_cooldown_days: Some(0),
            ..Default::default()
        };
        assert!(validate_workflow_linter_config(&zero_cooldown, Path::new("t.toml")).is_err());

        let zero_per_eco = WorkflowLinterConfig {
            max_dependabot_open_prs_per_ecosystem: Some(0),
            ..Default::default()
        };
        assert!(validate_workflow_linter_config(&zero_per_eco, Path::new("t.toml")).is_err());

        let zero_per_slot = WorkflowLinterConfig {
            max_dependabot_open_prs_per_slot: Some(0),
            ..Default::default()
        };
        assert!(validate_workflow_linter_config(&zero_per_slot, Path::new("t.toml")).is_err());

        let bad_dir = WorkflowLinterConfig {
            required_dependabot_ecosystems: vec![RequiredDependabotEcosystem {
                ecosystem: "pip".to_string(),
                directory: "crates/04_bindings/oxidize_py".to_string(),
            }],
            ..Default::default()
        };
        assert!(validate_workflow_linter_config(&bad_dir, Path::new("t.toml")).is_err());

        let empty_action = WorkflowLinterConfig {
            required_security_workflows: vec![RequiredSecurityWorkflow {
                workflow: ".github/workflows/codeql.yml".to_string(),
                action_prefix: "   ".to_string(),
            }],
            ..Default::default()
        };
        assert!(validate_workflow_linter_config(&empty_action, Path::new("t.toml")).is_err());

        let noop_release = WorkflowLinterConfig {
            required_release_policies: vec![RequiredReleasePolicy {
                workflow: ".github/workflows/ci-release.yml".to_string(),
                job: "publish-release".to_string(),
                require_environment: false,
                required_action_prefixes: vec![],
            }],
            ..Default::default()
        };
        assert!(validate_workflow_linter_config(&noop_release, Path::new("t.toml")).is_err());
    }
}
