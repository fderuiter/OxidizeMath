use crate::config::{RequiredDependabotEcosystem, RequiredSecurityWorkflow, WorkflowLinterConfig};
use serde_json::{Map, Value};
use std::fs;
use std::path::{Path, PathBuf};

fn normalize_dependabot_dir(dir: &str) -> String {
    let trimmed = dir.trim().replace('\\', "/");
    if trimmed == "/" {
        "/".to_string()
    } else {
        trimmed.trim_end_matches('/').to_string()
    }
}

fn find_dependabot_manifest(repo_root: &Path) -> Option<PathBuf> {
    let dot_github = repo_root.join(".github");
    for name in ["dependabot.yml", "dependabot.yaml"] {
        let candidate = dot_github.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn validate_dependabot_entry_cooldown(
    entry: &Map<String, Value>,
    ecosystem: &str,
    directory: &str,
    min_days: u64,
) -> Result<(), String> {
    let default_days = entry
        .get("cooldown")
        .and_then(Value::as_object)
        .and_then(|c| c.get("default-days"))
        .and_then(Value::as_u64);
    match default_days {
        Some(days) if days >= min_days => Ok(()),
        Some(days) => Err(format!(
            ".github/dependabot.yml entry '{ecosystem}' ({directory}) has cooldown.default-days={days}, below required minimum of {min_days} days."
        )),
        None => Err(format!(
            ".github/dependabot.yml entry '{ecosystem}' ({directory}) is missing required cooldown.default-days >= {min_days}."
        )),
    }
}

fn validate_dependabot_updates(
    updates: &[Value],
    required: &[RequiredDependabotEcosystem],
    min_cooldown: Option<u64>,
) -> Result<(), String> {
    let mut parsed_entries = Vec::new();
    for (idx, item) in updates.iter().enumerate() {
        let Some(map) = item.as_object() else {
            return Err(format!(
                ".github/dependabot.yml updates[{idx}] must be a mapping."
            ));
        };
        let Some(eco) = map.get("package-ecosystem").and_then(Value::as_str) else {
            return Err(format!(
                ".github/dependabot.yml updates[{idx}] is missing 'package-ecosystem'."
            ));
        };
        let Some(dir) = map.get("directory").and_then(Value::as_str) else {
            return Err(format!(
                ".github/dependabot.yml updates[{idx}] ('{eco}') is missing 'directory'."
            ));
        };
        let norm_dir = normalize_dependabot_dir(dir);
        if let Some(min_days) = min_cooldown {
            validate_dependabot_entry_cooldown(map, eco, &norm_dir, min_days)?;
        }
        parsed_entries.push((eco.trim().to_string(), norm_dir));
    }

    for req in required {
        let expected_eco = req.ecosystem.trim();
        let expected_dir = normalize_dependabot_dir(&req.directory);
        let found = parsed_entries
            .iter()
            .any(|(eco, dir)| eco == expected_eco && dir == &expected_dir);
        if !found {
            return Err(format!(
                ".github/dependabot.yml is missing required ecosystem '{expected_eco}' for directory '{expected_dir}'."
            ));
        }
    }
    Ok(())
}

/// Validates `.github/dependabot.yml` against required ecosystems and minimum release cooldown.
pub(super) fn validate_dependabot_config(
    repo_root: &Path,
    cfg: &WorkflowLinterConfig,
) -> Result<(), String> {
    if cfg.required_dependabot_ecosystems.is_empty() && cfg.min_dependabot_cooldown_days.is_none() {
        return Ok(());
    }
    let Some(path) = find_dependabot_manifest(repo_root) else {
        return Err(
            "Missing .github/dependabot.yml required by [workflow_linter] policy in verification_whitelist.toml.".to_string(),
        );
    };
    let label = path.to_string_lossy().to_string();
    super::docker::canonicalize_within(&path, repo_root, &label, "repository root")?;
    let content = fs::read_to_string(&path)
        .map_err(|e| format!("Failed to read .github/dependabot.yml: {e}"))?;
    let yaml: Value = serde_saphyr::from_str(&content)
        .map_err(|e| format!("Invalid YAML syntax in .github/dependabot.yml: {e}"))?;

    if yaml.get("version").and_then(Value::as_u64) != Some(2) {
        return Err(".github/dependabot.yml must declare 'version: 2'.".to_string());
    }
    let Some(updates) = yaml.get("updates").and_then(Value::as_array) else {
        return Err(".github/dependabot.yml must define an 'updates' sequence.".to_string());
    };
    if updates.is_empty() {
        return Err(".github/dependabot.yml 'updates' sequence cannot be empty.".to_string());
    }
    validate_dependabot_updates(
        updates,
        &cfg.required_dependabot_ecosystems,
        cfg.min_dependabot_cooldown_days,
    )
}

fn has_active_trigger(yaml: &Value) -> bool {
    match yaml.get("on") {
        Some(Value::String(s)) => !s.trim().is_empty(),
        Some(Value::Array(arr)) => !arr.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
        _ => false,
    }
}

fn workflow_invokes_action_prefix(yaml: &Value, action_prefix: &str) -> bool {
    let Some(jobs) = yaml.get("jobs").and_then(Value::as_object) else {
        return false;
    };
    jobs.values().any(|job| {
        job.get("steps")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|step| step.get("uses").and_then(Value::as_str))
            .any(|uses| uses.trim().starts_with(action_prefix))
    })
}

fn validate_single_security_workflow(
    repo_root: &Path,
    req: &RequiredSecurityWorkflow,
) -> Result<(), String> {
    let wf_rel = req.workflow.trim().trim_start_matches("./");
    let wf_path = repo_root.join(wf_rel);
    if !wf_path.is_file() {
        return Err(format!(
            "Missing required security workflow '{wf_rel}' configured in [workflow_linter] policy."
        ));
    }
    super::docker::canonicalize_within(&wf_path, repo_root, wf_rel, "repository root")?;
    let content = fs::read_to_string(&wf_path)
        .map_err(|e| format!("Failed to read required security workflow '{wf_rel}': {e}"))?;
    let yaml: Value = serde_saphyr::from_str(&content).map_err(|e| {
        format!("Invalid YAML syntax in required security workflow '{wf_rel}': {e}")
    })?;

    if !has_active_trigger(&yaml) {
        return Err(format!(
            "Required security workflow '{wf_rel}' must declare a non-empty 'on' trigger block."
        ));
    }
    let prefix = req.action_prefix.trim();
    if !workflow_invokes_action_prefix(&yaml, prefix) {
        return Err(format!(
            "Required security workflow '{wf_rel}' must invoke an action matching '{prefix}'."
        ));
    }
    Ok(())
}

/// Validates all required security workflows configured in `[workflow_linter]`.
pub(super) fn validate_required_security_workflows(
    repo_root: &Path,
    cfg: &WorkflowLinterConfig,
) -> Result<(), String> {
    for req in &cfg.required_security_workflows {
        validate_single_security_workflow(repo_root, req)?;
    }
    Ok(())
}

/// Runs all declarative supply-chain policy checks (Dependabot + required security workflows).
pub(super) fn validate_supply_chain_policy(repo_root: &Path, cfg: &WorkflowLinterConfig) -> bool {
    let mut passed = true;
    for check in [
        validate_dependabot_config(repo_root, cfg),
        validate_required_security_workflows(repo_root, cfg),
    ] {
        if let Err(msg) = check {
            eprintln!("Error in supply-chain policy: {msg}");
            passed = false;
        }
    }
    passed
}
