use super::concurrency::analyze_and_render_template;
use super::concurrency_eval::{EvalContext, GhaVal};
use super::{validate_concurrency_block, validate_job_timeouts, validate_permissions_block};
use serde_json::Value;
use std::fs;

const CLOSED_PR_CANCEL_PAIRS: [(&str, &str); 4] = [
    (
        ".github/workflows/ci.yml",
        ".github/workflows/ci-cancel.yml",
    ),
    (
        ".github/workflows/codeql.yml",
        ".github/workflows/codeql-cancel.yml",
    ),
    (
        ".github/workflows/dependency-review.yml",
        ".github/workflows/dependency-review-cancel.yml",
    ),
    (
        ".github/workflows/readme-maintenance.yml",
        ".github/workflows/readme-maintenance-cancel.yml",
    ),
];

struct PrSimContext<'a> {
    workflow: &'a str,
    pr_number: Option<i64>,
    git_ref: &'a str,
    run_id: &'a str,
    sha: &'a str,
}

impl EvalContext for PrSimContext<'_> {
    fn resolve(&self, segments: &[String]) -> Result<GhaVal, ()> {
        if !segments
            .first()
            .is_some_and(|r| r.eq_ignore_ascii_case("github"))
        {
            return Err(());
        }
        let prop = segments.get(1).ok_or(())?.to_ascii_lowercase();
        if prop == "event" {
            let is_pr = segments
                .get(2)
                .is_some_and(|s| s.eq_ignore_ascii_case("pull_request"));
            let is_num = segments
                .get(3)
                .is_some_and(|s| s.eq_ignore_ascii_case("number"));
            return if is_pr && is_num && segments.len() == 4 {
                Ok(self.pr_number.map_or(GhaVal::Null, GhaVal::Num))
            } else {
                Err(())
            };
        }
        if segments.len() != 2 {
            return Err(());
        }
        match prop.as_str() {
            "workflow" => Ok(GhaVal::Str(self.workflow.to_string())),
            "event_name" => Ok(GhaVal::Str("pull_request".to_string())),
            "ref" => Ok(GhaVal::Str(self.git_ref.to_string())),
            "ref_name" => Ok(GhaVal::Str("42/merge".to_string())),
            "run_id" => Ok(GhaVal::Str(self.run_id.to_string())),
            "sha" => Ok(GhaVal::Str(self.sha.to_string())),
            _ => Err(()),
        }
    }
}

fn workflow_name<'a>(yaml: &'a Value, rel_path: &str) -> Result<&'a str, String> {
    yaml.get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("{rel_path} is missing a non-empty top-level 'name'."))
}

fn concurrency_group<'a>(yaml: &'a Value, rel_path: &str) -> Result<&'a str, String> {
    yaml.get("concurrency")
        .and_then(Value::as_object)
        .and_then(|c| c.get("group"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("{rel_path} is missing top-level 'concurrency.group'."))
}

fn validate_cancel_triggers_and_permissions(
    target_yaml: &Value,
    cancel_yaml: &Value,
    cancel_path: &str,
) -> Result<(), String> {
    let perms = cancel_yaml
        .get("permissions")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{cancel_path} must set top-level 'permissions: {{}}'."))?;
    if !perms.is_empty() {
        return Err(format!(
            "{cancel_path} must set empty top-level 'permissions: {{}}'."
        ));
    }

    let cancel_pr = cancel_yaml
        .get("on")
        .and_then(|on| on.get("pull_request"))
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{cancel_path} is missing 'on.pull_request'."))?;
    let has_closed = cancel_pr
        .get("types")
        .and_then(Value::as_array)
        .is_some_and(|types| types.iter().any(|t| t.as_str() == Some("closed")));
    if !has_closed {
        return Err(format!(
            "{cancel_path} 'on.pull_request.types' must include 'closed'."
        ));
    }

    let branches = cancel_pr
        .get("branches")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{cancel_path} 'on.pull_request.branches' must be a list."))?;
    for required in ["main", "master"] {
        if !branches.iter().any(|b| b.as_str() == Some(required)) {
            return Err(format!(
                "{cancel_path} 'on.pull_request.branches' must include '{required}'."
            ));
        }
    }

    let target_paths = target_yaml
        .get("on")
        .and_then(|on| on.get("pull_request"))
        .and_then(|pr| pr.get("paths"));
    if target_paths != cancel_pr.get("paths") {
        return Err(format!(
            "{cancel_path} 'on.pull_request.paths' must mirror its target workflow."
        ));
    }
    Ok(())
}

fn validate_cancel_jobs_and_flag(cancel_yaml: &Value, cancel_path: &str) -> Result<(), String> {
    let cancel_in_progress = cancel_yaml
        .get("concurrency")
        .and_then(Value::as_object)
        .and_then(|c| c.get("cancel-in-progress"))
        .and_then(Value::as_bool);
    if cancel_in_progress != Some(true) {
        return Err(format!(
            "{cancel_path} must set 'concurrency.cancel-in-progress: true'."
        ));
    }

    let jobs = cancel_yaml
        .get("jobs")
        .and_then(Value::as_object)
        .filter(|j| !j.is_empty())
        .ok_or_else(|| format!("{cancel_path} must define at least one job."))?;
    for (job_id, job_val) in jobs {
        let job_map = job_val
            .as_object()
            .ok_or_else(|| format!("{cancel_path} job '{job_id}' must be a mapping."))?;
        if job_map.get("if") != Some(&Value::Bool(false)) {
            return Err(format!(
                "{cancel_path} job '{job_id}' must set 'if: false' for zero-runner execution."
            ));
        }
        if job_map.get("timeout-minutes").and_then(Value::as_u64) != Some(1) {
            return Err(format!(
                "{cancel_path} job '{job_id}' must set 'timeout-minutes: 1'."
            ));
        }
    }
    Ok(())
}

fn validate_target_jobs_skip_on_cancel(
    target_yaml: &Value,
    target_path: &str,
) -> Result<(), String> {
    let Some(jobs) = target_yaml.get("jobs").and_then(Value::as_object) else {
        return Ok(());
    };
    for (job_id, job_val) in jobs {
        let Some(cond) = job_val.get("if").and_then(Value::as_str) else {
            continue;
        };
        let compact: String = cond
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect::<String>()
            .to_ascii_lowercase();
        if compact.contains("always()") && !compact.contains("!cancelled()") {
            return Err(format!(
                "{target_path} job '{job_id}' calls always() without guarding against cancellation via !cancelled(): '{cond}'"
            ));
        }
    }
    Ok(())
}

fn validate_closed_pr_cancel_pair(
    target_yaml: &Value,
    cancel_yaml: &Value,
    target_path: &str,
    cancel_path: &str,
) -> Result<(), String> {
    validate_cancel_triggers_and_permissions(target_yaml, cancel_yaml, cancel_path)?;
    validate_cancel_jobs_and_flag(cancel_yaml, cancel_path)?;
    validate_target_jobs_skip_on_cancel(target_yaml, target_path)?;

    let target_name = workflow_name(target_yaml, target_path)?;
    let cancel_name = workflow_name(cancel_yaml, cancel_path)?;
    let target_group = concurrency_group(target_yaml, target_path)?;
    let cancel_group = concurrency_group(cancel_yaml, cancel_path)?;

    for pr_number in [Some(42), None] {
        let target_ctx = PrSimContext {
            workflow: target_name,
            pr_number,
            git_ref: "refs/pull/42/merge",
            run_id: "9001",
            sha: "1111111111111111111111111111111111111111",
        };
        let cancel_ctx = PrSimContext {
            workflow: cancel_name,
            pr_number,
            git_ref: "refs/pull/42/merge",
            run_id: "9002",
            sha: "2222222222222222222222222222222222222222",
        };
        let (target_eval, _) = analyze_and_render_template(target_group, Some(&target_ctx))
            .map_err(|()| {
                format!("Failed to evaluate concurrency.group in {target_path}: {target_group}")
            })?;
        let (cancel_eval, _) = analyze_and_render_template(cancel_group, Some(&cancel_ctx))
            .map_err(|()| {
                format!("Failed to evaluate concurrency.group in {cancel_path}: {cancel_group}")
            })?;
        if target_eval != cancel_eval {
            return Err(format!(
                "PR concurrency group mismatch between {target_path} ('{target_eval}') and {cancel_path} ('{cancel_eval}') for pr_number={pr_number:?}"
            ));
        }
    }
    Ok(())
}

fn load_yaml(rel_path: &str) -> Value {
    let full_path = crate::workspace_root_dir().join(rel_path);
    let raw =
        fs::read_to_string(&full_path).unwrap_or_else(|e| panic!("failed to read {rel_path}: {e}"));
    serde_saphyr::from_str(&raw).unwrap_or_else(|e| panic!("failed to parse {rel_path}: {e}"))
}

#[test]
fn test_closed_pr_cancellation_workflows_match_target_concurrency_groups() {
    for (target_rel, cancel_rel) in CLOSED_PR_CANCEL_PAIRS {
        let target_yaml = load_yaml(target_rel);
        let cancel_yaml = load_yaml(cancel_rel);
        assert_eq!(
            validate_permissions_block(&cancel_yaml),
            Ok(()),
            "{cancel_rel} failed permissions validation"
        );
        assert_eq!(
            validate_concurrency_block(&cancel_yaml),
            Ok(()),
            "{cancel_rel} failed concurrency validation"
        );
        assert_eq!(
            validate_job_timeouts(&cancel_yaml),
            Ok(()),
            "{cancel_rel} failed timeout validation"
        );
        assert_eq!(
            validate_closed_pr_cancel_pair(&target_yaml, &cancel_yaml, target_rel, cancel_rel),
            Ok(()),
            "closed-PR cancellation parity failed for {target_rel} <-> {cancel_rel}"
        );
    }
}

#[test]
fn test_closed_pr_cancel_parity_detects_drift() {
    let target = load_yaml(".github/workflows/ci.yml");
    let cancel = load_yaml(".github/workflows/ci-cancel.yml");

    let mut renamed_target = target.clone();
    renamed_target["name"] = Value::String("Rust CI Renamed".to_string());
    let err = validate_closed_pr_cancel_pair(&renamed_target, &cancel, "ci.yml", "ci-cancel.yml")
        .expect_err("renamed target workflow must fail parity");
    assert!(err.contains("mismatch"), "unexpected error: {err}");

    let mut drifted_cancel = cancel.clone();
    drifted_cancel["concurrency"]["group"] = Value::String(
        "${{ github.workflow }}-${{ format('pr-{0}', github.event.pull_request.number || github.ref) }}"
            .to_string(),
    );
    let err = validate_closed_pr_cancel_pair(&target, &drifted_cancel, "ci.yml", "ci-cancel.yml")
        .expect_err("github.workflow in cancellation file must fail parity");
    assert!(err.contains("mismatch"), "unexpected error: {err}");

    let mut missing_closed = cancel.clone();
    missing_closed["on"]["pull_request"]["types"] =
        Value::Array(vec![Value::String("opened".to_string())]);
    let err = validate_closed_pr_cancel_pair(&target, &missing_closed, "ci.yml", "ci-cancel.yml")
        .expect_err("missing closed type must fail");
    assert!(err.contains("closed"), "unexpected error: {err}");

    let mut cancel_disabled = cancel.clone();
    cancel_disabled["concurrency"]["cancel-in-progress"] = Value::Bool(false);
    let err = validate_closed_pr_cancel_pair(&target, &cancel_disabled, "ci.yml", "ci-cancel.yml")
        .expect_err("cancel-in-progress: false must fail");
    assert!(
        err.contains("cancel-in-progress"),
        "unexpected error: {err}"
    );

    let mut always_target = target.clone();
    always_target["jobs"]["ci-gate"]["if"] = Value::String("always()".to_string());
    let err = validate_closed_pr_cancel_pair(&always_target, &cancel, "ci.yml", "ci-cancel.yml")
        .expect_err("target job with unguarded always() must fail");
    assert!(err.contains("!cancelled()"), "unexpected error: {err}");

    let mut runnable_job = cancel;
    runnable_job["jobs"]["cancel"]["if"] = Value::Bool(true);
    let err = validate_closed_pr_cancel_pair(&target, &runnable_job, "ci.yml", "ci-cancel.yml")
        .expect_err("job with if: true must fail");
    assert!(err.contains("if: false"), "unexpected error: {err}");
}
