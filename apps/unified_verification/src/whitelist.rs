mod verify_suite;

#[cfg(all(test, any(target_arch = "wasm32", feature = "scientific")))]
pub use verify_suite::OptOutAllowEntry;
pub use verify_suite::VerifySuiteConfig;

use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

pub(crate) mod crate_debt;
pub(crate) mod debt;
pub(crate) mod index_guard;
pub(crate) mod pyramid_coverage;
mod vendored_files;
pub use ci_verification::config::{
    SecurityConfig, WorkflowLinterConfig, validate_security_config, validate_workflow_linter_config,
};
pub use crate_debt::CRATE_DEBT_FILE_NAME;
pub(crate) use debt::VerificationDebtConfig;
pub(crate) use index_guard::{IndexGuardConfig, IndexGuardExemption};
#[cfg(any(all(not(target_arch = "wasm32"), feature = "scientific"), test))]
pub(crate) use pyramid_coverage::PyramidCoverageConfig;
pub(crate) use vendored_files::{is_vendored_file_for_path, is_vendored_file_in_root};

pub const WHITELIST_FILE_NAME: &str = "verification_whitelist.toml";

pub const WORKSPACE_WHITELIST_CANDIDATES: &[&str] = &[
    "verification_whitelist.toml",
    "../../verification_whitelist.toml",
];

pub const ROOT_ONLY_WHITELIST_CANDIDATES: &[&str] = &["verification_whitelist.toml"];

/// Unified top-level schema for `verification_whitelist.toml` shared by all verification gates.
#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub(crate) struct VerificationWhitelist {
    #[serde(default)]
    pub adr_verification: Option<AdrVerificationConfig>,
    #[serde(default)]
    pub cohesion: Option<CohesionConfig>,
    #[serde(default)]
    pub doc_verification: Option<DocVerificationConfig>,
    #[serde(default)]
    pub entropy_guard: Option<EntropyGuardConfig>,
    #[serde(default)]
    pub index_guard: Option<IndexGuardConfig>,
    #[serde(default)]
    pub missing_docs: Option<MissingDocsConfig>,
    #[serde(default)]
    pub pyramid_coverage: Option<pyramid_coverage::PyramidCoverageConfig>,
    #[serde(default)]
    pub security: Option<SecurityConfig>,
    #[serde(default)]
    pub verification_debt: Option<VerificationDebtConfig>,
    #[serde(default)]
    pub workflow_linter: Option<WorkflowLinterConfig>,
    #[serde(default)]
    pub verify_suite: Option<VerifySuiteConfig>,
    #[serde(default)]
    pub vendored_files: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub dead_code: Vec<DeadCodeEntry>,
    #[serde(default)]
    pub unused_dependencies: Vec<UnusedDependencyEntry>,
}

fn default_max_inherent_impl_files() -> usize {
    4
}

/// Configuration for structural cohesion gates loaded from `[cohesion]`.
#[derive(Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct CohesionConfig {
    /// Default maximum distinct files per inherent `impl` type (default `4`).
    #[serde(default = "default_max_inherent_impl_files")]
    pub max_inherent_impl_files: usize,
    /// Downward-only ratchet table for legacy structs sharded across more than `max_inherent_impl_files` files.
    /// Keyed as `"<package_name>:<TypeIdent>"` -> ratcheted file count (`> max_inherent_impl_files`).
    #[serde(default)]
    pub impl_shard_caps: BTreeMap<String, usize>,
    /// Downward-only ratchet table for legacy files containing unguarded `#[path = "..."]` module attributes.
    /// Keyed as `"<package_name>:<crate_rel_path>"` -> ratcheted attribute count (`>= 1`).
    #[serde(default)]
    pub unguarded_path_caps: BTreeMap<String, usize>,
}

impl Default for CohesionConfig {
    fn default() -> Self {
        Self {
            max_inherent_impl_files: default_max_inherent_impl_files(),
            impl_shard_caps: BTreeMap::new(),
            unguarded_path_caps: BTreeMap::new(),
        }
    }
}

/// Configuration for `missing_docs` ratcheted caps loaded from `[missing_docs]`.
#[derive(Deserialize, Debug, Clone, Default, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct MissingDocsConfig {
    /// Vendored workspace crates explicitly exempt from `missing_docs` AST checks (e.g., `["egui_plot"]`).
    #[serde(default, alias = "vendored_allowlist")]
    pub vendored_crates: Vec<String>,
    /// Per-file maximum `#[allow(missing_docs)]` counts (`>= 1`).
    #[serde(default, alias = "caps", alias = "max_counts")]
    pub files: BTreeMap<String, usize>,
}

/// Configuration for `records` ADR verification loaded from `[adr_verification]`.
#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub(crate) struct AdrVerificationConfig {
    #[serde(
        default,
        alias = "legacy_allowlist",
        alias = "duplicate_allowlist",
        alias = "legacy_duplicate_files"
    )]
    pub allowlist: Option<Vec<String>>,
}

/// Configuration for `doc_audit` loaded from `[doc_verification]`.
#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub(crate) struct DocVerificationConfig {
    #[serde(default)]
    pub allowlist: Option<Vec<String>>,
    #[serde(default, alias = "approved_rust_ignore_fences")]
    pub approved_ignore_fences: Option<BTreeMap<String, usize>>,
    #[serde(default)]
    pub doctest_floor_exempt_crates: Option<Vec<String>>,
    #[serde(default)]
    pub min_src_doctests: Option<BTreeMap<String, usize>>,
}

/// Configuration for `entropy_guard` loaded from `[entropy_guard]`.
#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct EntropyGuardConfig {
    #[serde(default, alias = "targets", alias = "paths", alias = "scan_targets")]
    pub scan_paths: Option<Vec<String>>,
    #[serde(default, alias = "extensions", alias = "file_extensions")]
    pub target_extensions: Option<Vec<String>>,
    #[serde(default, alias = "exemptions", alias = "path_exemptions")]
    pub allowlist: Option<Vec<String>>,
}

/// Authorized dead-code suppression entry loaded from `[[dead_code]]`.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct DeadCodeEntry {
    pub(crate) file: String,
    pub(crate) identifier: Option<String>,
}

/// Authorized unused dependency entry loaded from `[[unused_dependencies]]`.
#[derive(Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct UnusedDependencyEntry {
    #[serde(rename = "crate")]
    pub(crate) krate: String,
    pub(crate) dependency: String,
    pub(crate) reason: String,
}

/// Resolves the first existing whitelist path from an explicit slice of candidate paths.
pub(crate) fn resolve_whitelist_path<P: AsRef<Path>>(candidates: &[P]) -> Option<PathBuf> {
    candidates
        .iter()
        .map(AsRef::as_ref)
        .find(|candidate| candidate.exists())
        .map(Path::to_path_buf)
}

/// Locates `verification_whitelist.toml` relative to the current working directory or workspace root.
pub fn find_whitelist_path() -> Option<PathBuf> {
    resolve_whitelist_path(WORKSPACE_WHITELIST_CANDIDATES).or_else(|| {
        oxidize_traceability::workspace::find_workspace_root()
            .map(|root| root.join(WHITELIST_FILE_NAME))
            .filter(|candidate| candidate.exists())
    })
}

fn validate_cohesion_config(cfg: &CohesionConfig, path: &Path) -> Result<(), String> {
    if cfg.max_inherent_impl_files == 0 {
        return Err(format!(
            "Invalid [cohesion] max_inherent_impl_files in {}: must be >= 1",
            path.display()
        ));
    }
    for (key, &cap) in &cfg.impl_shard_caps {
        if key.trim().is_empty() || cap <= cfg.max_inherent_impl_files {
            return Err(format!(
                "Invalid [cohesion.impl_shard_caps] entry `{key}` in {}: key must be non-empty and cap must be > {}",
                path.display(),
                cfg.max_inherent_impl_files
            ));
        }
    }
    for (file, &cap) in &cfg.unguarded_path_caps {
        if file.trim().is_empty() || cap == 0 {
            return Err(format!(
                "Invalid [cohesion.unguarded_path_caps] entry `{file}` in {}: path must be non-empty and cap must be >= 1",
                path.display()
            ));
        }
    }
    Ok(())
}

fn validate_missing_docs_config(cfg: &MissingDocsConfig, path: &Path) -> Result<(), String> {
    if cfg.vendored_crates.iter().any(|c| c.trim().is_empty()) {
        return Err(format!(
            "Invalid [missing_docs] vendored_crates in {}: entries must be non-empty",
            path.display()
        ));
    }
    for (file, &cap) in &cfg.files {
        if file.trim().is_empty() || cap == 0 {
            return Err(format!(
                "Invalid [missing_docs.files] entry `{file}` in {}: path must be non-empty and cap must be >= 1",
                path.display()
            ));
        }
    }
    Ok(())
}

fn validate_doc_verification_config(
    cfg: &DocVerificationConfig,
    path: &Path,
) -> Result<(), String> {
    if let Some(fences) = &cfg.approved_ignore_fences {
        for (file, &cap) in fences {
            if file.trim().is_empty() || cap == 0 {
                return Err(format!(
                    "Invalid [doc_verification.approved_ignore_fences] entry `{file}` in {}: path must be non-empty and cap must be >= 1",
                    path.display()
                ));
            }
        }
    }
    if let Some(exempt) = &cfg.doctest_floor_exempt_crates
        && exempt.iter().any(|c| c.trim().is_empty())
    {
        return Err(format!(
            "Invalid [doc_verification] doctest_floor_exempt_crates in {}: entries must be non-empty",
            path.display()
        ));
    }
    if let Some(floors) = &cfg.min_src_doctests {
        for (krate, &floor) in floors {
            if krate.trim().is_empty() || floor == 0 {
                return Err(format!(
                    "Invalid [doc_verification.min_src_doctests] entry `{krate}` in {}: crate must be non-empty and floor must be >= 1",
                    path.display()
                ));
            }
        }
    }
    Ok(())
}

fn read_and_parse_whitelist(path: &Path) -> Result<VerificationWhitelist, String> {
    let content = fs::read_to_string(path)
        .map_err(|err| format!("Failed to read {}: {}", path.display(), err))?;
    let mut parsed = toml::from_str::<VerificationWhitelist>(&content)
        .map_err(|err| format!("Failed to parse {}: {}", path.display(), err))?;
    crate_debt::merge_workspace_crate_debt_manifests(path, &mut parsed)?;
    for entry in &parsed.unused_dependencies {
        if entry.krate.trim().is_empty()
            || entry.dependency.trim().is_empty()
            || entry.reason.trim().is_empty()
        {
            return Err(format!(
                "Invalid [[unused_dependencies]] entry in {}: crate, dependency, and reason must be non-empty",
                path.display()
            ));
        }
    }
    if let Some(cfg) = &parsed.cohesion {
        validate_cohesion_config(cfg, path)?;
    }
    if let Some(cfg) = &parsed.missing_docs {
        validate_missing_docs_config(cfg, path)?;
    }
    if let Some(cfg) = &parsed.pyramid_coverage {
        pyramid_coverage::validate_pyramid_coverage_config(cfg, path)?;
    }
    if let Some(cfg) = &parsed.verification_debt {
        debt::validate_verification_debt_config(cfg, path)?;
    }
    if let Some(cfg) = &parsed.security {
        validate_security_config(cfg, path).map_err(|e| e.to_string())?;
    }
    if let Some(cfg) = &parsed.workflow_linter {
        validate_workflow_linter_config(cfg, path).map_err(|e| e.to_string())?;
    }
    if let Some(cfg) = &parsed.doc_verification {
        validate_doc_verification_config(cfg, path)?;
    }
    if let Some(cfg) = &parsed.index_guard {
        index_guard::validate_index_guard_config(cfg, path)?;
    }
    vendored_files::validate_vendored_files_config(&parsed.vendored_files, path)?;
    Ok(parsed)
}

/// Loads `verification_whitelist.toml` strictly, failing closed on read errors or invalid TOML.
///
/// When `explicit_path` is `None` and no path in `candidates` exists, returns default configuration.
pub(crate) fn load_whitelist_strict<P: AsRef<Path>>(
    explicit_path: Option<&Path>,
    candidates: &[P],
) -> Result<VerificationWhitelist, String> {
    if let Some(path) = explicit_path {
        return read_and_parse_whitelist(path);
    }
    let Some(resolved) = resolve_whitelist_path(candidates) else {
        return Ok(VerificationWhitelist::default());
    };
    read_and_parse_whitelist(&resolved)
}

/// Loads `verification_whitelist.toml` with fallback semantics, returning defaults when missing or invalid.
pub(crate) fn load_whitelist_or_default<P: AsRef<Path>>(
    explicit_path: Option<&Path>,
    candidates: &[P],
) -> VerificationWhitelist {
    load_whitelist_strict(explicit_path, candidates).unwrap_or_default()
}

/// Converts a path lossily to UTF-8 and replaces backslashes with forward slashes.
pub(crate) fn lossy_slash_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

/// Configurable options for lossy path matching across verification gates.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PathMatchOptions {
    pub trim_dot_slash: bool,
    pub require_non_empty: bool,
    pub match_file_name: bool,
}

type PkgCacheKey = (PathBuf, Option<SystemTime>);

fn cached_package_member_path(ws_root: &Path, package_name: &str) -> Option<String> {
    static CACHE: OnceLock<Mutex<HashMap<PkgCacheKey, HashMap<String, String>>>> = OnceLock::new();
    let mtime = fs::metadata(ws_root.join("Cargo.toml"))
        .and_then(|m| m.modified())
        .ok();
    let key = (ws_root.to_path_buf(), mtime);
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(map) = guard.get(&key)
    {
        return map.get(package_name).cloned();
    }
    let Ok(pkgs) = oxidize_traceability::workspace::discover_workspace_packages_std(ws_root) else {
        return oxidize_traceability::workspace::find_package_member_path_std(
            ws_root,
            package_name,
        );
    };
    let map: HashMap<String, String> = pkgs
        .into_iter()
        .map(|p| (p.package_name, p.member_path))
        .collect();
    let result = map.get(package_name).cloned();
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, map);
    }
    result
}

/// Resolves `<package_name>:<crate_rel_path>` or bare `<package_name>` to a workspace-relative slash path.
pub(crate) fn expand_package_pattern_in_ws(ws_root: &Path, pattern: &str) -> Option<String> {
    if let Some((pkg, rel)) = pattern.split_once(':') {
        let member_dir = cached_package_member_path(ws_root, pkg.trim())?;
        let clean_rel = rel.trim().trim_start_matches("./").trim_start_matches('/');
        if clean_rel.is_empty() {
            return Some(member_dir);
        }
        return Some(format!("{member_dir}/{clean_rel}"));
    }
    if !pattern.contains('/') && !pattern.contains('.') && !pattern.trim().is_empty() {
        return cached_package_member_path(ws_root, pattern.trim());
    }
    None
}

/// Resolves `<package_name>:<crate_rel_path>` or bare `<package_name>` against the active workspace root.
pub(crate) fn expand_package_pattern(pattern: &str) -> Option<String> {
    let ws_root = crate::manifest_cache::workspace_root_dir();
    expand_package_pattern_in_ws(&ws_root, pattern)
}

fn matches_dir_or_exact(norm_actual: &str, candidate: &str, is_dir_prefix: bool) -> bool {
    let trimmed = candidate.trim_end_matches('/');
    if is_dir_prefix {
        !trimmed.is_empty()
            && (norm_actual == trimmed
                || norm_actual.starts_with(&format!("{trimmed}/"))
                || norm_actual.contains(&format!("/{trimmed}/")))
    } else {
        norm_actual == candidate || norm_actual.ends_with(&format!("/{candidate}"))
    }
}

/// Matches `path` against `pattern` using lossy slash normalization, package-keyed expansion, and per-gate matching flags.
pub(crate) fn path_matches_lossy(path: &Path, pattern: &str, opts: PathMatchOptions) -> bool {
    let raw_actual = lossy_slash_path(path);
    let norm_actual = if opts.trim_dot_slash {
        raw_actual.trim_start_matches("./")
    } else {
        raw_actual.as_str()
    };

    let raw_expected = pattern.replace('\\', "/");
    let norm_expected = if opts.trim_dot_slash {
        raw_expected.trim_start_matches("./")
    } else {
        raw_expected.as_str()
    };

    if opts.require_non_empty && norm_expected.is_empty() {
        return false;
    }

    let is_dir_prefix = norm_expected.ends_with('/');
    if matches_dir_or_exact(norm_actual, norm_expected, is_dir_prefix)
        || (!is_dir_prefix
            && opts.match_file_name
            && path.file_name().and_then(|f| f.to_str()) == Some(norm_expected))
    {
        return true;
    }

    if !norm_expected.contains(':') && (norm_expected.contains('/') || norm_expected.contains('.'))
    {
        return false;
    }
    let ws_root = oxidize_traceability::workspace::find_workspace_root_from(path)
        .unwrap_or_else(crate::manifest_cache::workspace_root_dir);
    if let Some(expanded) = expand_package_pattern_in_ws(&ws_root, norm_expected)
        && matches_dir_or_exact(norm_actual, &expanded, is_dir_prefix)
    {
        return true;
    }
    if let Some((pkg, rel)) = norm_expected.split_once(':') {
        let fallback = format!("{}/{}", pkg.trim(), rel.trim_start_matches('/'));
        if matches_dir_or_exact(norm_actual, &fallback, is_dir_prefix) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests;
