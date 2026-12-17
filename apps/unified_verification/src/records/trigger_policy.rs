use super::DiffSource;
use super::comment_scanner::count_added_core_code_lines;
use super::git_range::{read_base_file, read_target_file, unified_zero_context_diff};
use std::collections::BTreeMap;
use std::path::Path;
use toml::Value;

/// Maximum added non-comment, non-blank production Rust lines allowed without an ADR.
pub(crate) const MAX_PRODUCTION_LINES_WITHOUT_ADR: usize = 5;

/// Assessment of whether a git diff requires an active `docs/adr/YYYYMMDD-<slug>.md` record.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AdrTriggerAssessment {
    /// Count of added non-comment, non-blank, non-`#[cfg(test)]` production Rust lines.
    pub(crate) added_production_lines: usize,
    /// Structural files (such as `api_baseline*`, `traceability.toml`, or runtime `Cargo.toml`
    /// tables) whose changes independently require an ADR.
    pub(crate) structural_triggers: Vec<String>,
}

impl AdrTriggerAssessment {
    /// Returns `true` when the diff exceeds the production line threshold or touches a
    /// structural trigger.
    pub(crate) fn requires_adr(&self) -> bool {
        self.added_production_lines > MAX_PRODUCTION_LINES_WITHOUT_ADR
            || !self.structural_triggers.is_empty()
    }
}

fn is_excluded_crate_prefix(path: &str) -> bool {
    path.starts_with("crates/unified_verification/")
        || path.starts_with("crates/markdown_tests/")
        || path.starts_with("crates/04_bindings/markdown_tests/")
}

fn is_core_crate_area(path: &str) -> bool {
    path.starts_with("math_explorer/")
        || path.starts_with("apps/math_explorer_gui/")
        || path.starts_with("apps/gui_framework/")
        || path.starts_with("apps/gui_workbench_")
        || (path.starts_with("crates/") && !is_excluded_crate_prefix(path))
}

fn is_test_source_path(path: &str) -> bool {
    let file_name = path.rsplit('/').next().unwrap_or(path);
    file_name == "tests.rs" || file_name.ends_with("_tests.rs") || path.contains("/tests/")
}

/// Returns `true` if `path` is a production `src/*.rs` file in a core mathematical or runtime
/// crate (`crates/`, `math_explorer/`, or `apps/math_explorer_gui/`), excluding manifested
/// vendored files, tooling/test crates, and `*_tests.rs` / `tests.rs` test modules.
pub(crate) fn is_core_path(path: &str) -> bool {
    let norm = path.replace('\\', "/");
    let trimmed = norm.strip_prefix("./").unwrap_or(&norm);
    if !trimmed.ends_with(".rs") || is_test_source_path(trimmed) || !is_core_crate_area(trimmed) {
        return false;
    }
    if crate::whitelist::load_workspace_whitelist().is_vendored_file(Path::new(trimmed)) {
        return false;
    }
    trimmed.contains("/src/")
}

fn is_runtime_manifest_path(path: &str) -> bool {
    let norm = path.replace('\\', "/");
    let trimmed = norm.strip_prefix("./").unwrap_or(&norm);
    if trimmed == "Cargo.toml" {
        return true;
    }
    trimmed.ends_with("/Cargo.toml") && is_core_crate_area(trimmed)
}

fn is_always_structural_path(path: &str) -> bool {
    let norm = path.replace('\\', "/");
    let trimmed = norm.strip_prefix("./").unwrap_or(&norm);
    trimmed == "traceability.toml"
        || trimmed == "apps/unified_verification/api_baseline.json"
        || trimmed.starts_with("apps/unified_verification/api_baseline/")
        || trimmed.starts_with("apps/unified_verification/api_baseline")
}

fn extract_runtime_tables(raw: &str) -> Option<BTreeMap<String, Value>> {
    let table: toml::Table = raw.parse().ok()?;
    let mut out = BTreeMap::new();

    for key in ["dependencies", "features", "patch", "profile", "lib", "bin"] {
        if let Some(val) = table.get(key) {
            out.insert(key.to_string(), val.clone());
        }
    }

    if let Some(ws) = table.get("workspace").and_then(Value::as_table) {
        let mut ws_runtime = toml::map::Map::new();
        for key in ["dependencies", "members", "exclude"] {
            if let Some(val) = ws.get(key) {
                ws_runtime.insert(key.to_string(), val.clone());
            }
        }
        if !ws_runtime.is_empty() {
            out.insert("workspace".to_string(), Value::Table(ws_runtime));
        }
    }

    if let Some(targets) = table.get("target").and_then(Value::as_table) {
        let mut target_deps = toml::map::Map::new();
        for (cfg, cfg_val) in targets {
            if let Some(deps) = cfg_val.as_table().and_then(|t| t.get("dependencies")) {
                target_deps.insert(cfg.clone(), deps.clone());
            }
        }
        if !target_deps.is_empty() {
            out.insert("target_dependencies".to_string(), Value::Table(target_deps));
        }
    }

    Some(out)
}

pub(crate) fn cargo_toml_runtime_tables_changed(
    base_content: Option<&str>,
    target_content: Option<&str>,
) -> bool {
    let base_tables = match base_content {
        Some(raw) => match extract_runtime_tables(raw) {
            Some(t) => t,
            None => return true,
        },
        None => BTreeMap::new(),
    };
    let target_tables = match target_content {
        Some(raw) => match extract_runtime_tables(raw) {
            Some(t) => t,
            None => return true,
        },
        None => BTreeMap::new(),
    };
    base_tables != target_tables
}

/// Evaluates whether the changed files and diff in `repo_dir` require an ADR.
pub(crate) fn evaluate_adr_triggers(
    repo_dir: &Path,
    source: &DiffSource,
    changed_lines: &[&str],
) -> AdrTriggerAssessment {
    let mut structural_triggers = Vec::new();
    for &path in changed_lines {
        if is_always_structural_path(path) {
            structural_triggers.push(path.to_string());
        } else if is_runtime_manifest_path(path) {
            let base = read_base_file(repo_dir, source, path);
            let target = read_target_file(repo_dir, source, path);
            if cargo_toml_runtime_tables_changed(base.as_deref(), target.as_deref()) {
                structural_triggers.push(format!("{path} (runtime tables)"));
            }
        }
    }

    let has_core_rs = changed_lines.iter().any(|p| is_core_path(p));
    let added_production_lines = if has_core_rs {
        let diff = unified_zero_context_diff(repo_dir, source);
        count_added_core_code_lines(&diff, |path| read_target_file(repo_dir, source, path))
    } else {
        0
    };

    AdrTriggerAssessment {
        added_production_lines,
        structural_triggers,
    }
}
