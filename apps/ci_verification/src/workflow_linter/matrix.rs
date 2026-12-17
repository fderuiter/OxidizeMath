use super::concurrency::eval_condition;
use super::concurrency_eval::{PushSimContext, SimEvent};
use serde_json::{Map, Value};

fn is_pr_runnable_trigger(trigger: &str) -> bool {
    matches!(
        trigger.trim(),
        "pull_request" | "pull_request_target" | "workflow_call"
    )
}

fn workflow_can_run_on_pull_request(yaml: &Value) -> bool {
    match yaml.get("on") {
        Some(Value::String(s)) => is_pr_runnable_trigger(s),
        Some(Value::Array(items)) => items
            .iter()
            .any(|v| v.as_str().is_some_and(is_pr_runnable_trigger)),
        Some(Value::Object(map)) => map.keys().any(|k| is_pr_runnable_trigger(k)),
        _ => true,
    }
}

fn job_excludes_pull_request(job_map: &Map<String, Value>, pr_ctx: &PushSimContext<'_>) -> bool {
    match job_map.get("if") {
        Some(Value::Bool(false)) => true,
        Some(Value::String(expr)) => matches!(eval_condition(expr, pr_ctx), Ok(false)),
        _ => false,
    }
}

fn fail_fast_is_false_on_pr(fail_fast: &Value, pr_ctx: &PushSimContext<'_>) -> bool {
    match fail_fast {
        Value::Bool(false) => true,
        Value::String(expr) => matches!(eval_condition(expr, pr_ctx), Ok(false)),
        _ => false,
    }
}

/// Validates that pull-request-runnable matrix jobs do not hardcode `strategy.fail-fast: false`.
pub(super) fn validate_matrix_fail_fast(yaml: &Value) -> Result<(), String> {
    if !workflow_can_run_on_pull_request(yaml) {
        return Ok(());
    }
    let jobs = match yaml.get("jobs") {
        Some(Value::Object(map)) => map,
        Some(_) => return Err("Workflow 'jobs' block must be a mapping.".to_string()),
        None => return Ok(()),
    };
    let pr_ctx = PushSimContext::for_event(SimEvent::PullRequest("main"));
    for (job_name, job_val) in jobs {
        let Some(job_map) = job_val.as_object() else {
            return Err(format!("Job '{job_name}' must be a mapping."));
        };
        let Some(strategy) = job_map.get("strategy").and_then(Value::as_object) else {
            continue;
        };
        if !strategy.contains_key("matrix") || job_excludes_pull_request(job_map, &pr_ctx) {
            continue;
        }
        if strategy
            .get("fail-fast")
            .is_some_and(|val| fail_fast_is_false_on_pr(val, &pr_ctx))
        {
            return Err(format!(
                "Job '{job_name}' hardcodes 'strategy.fail-fast: false' on a pull-request-runnable matrix; use '${{{{ github.event_name == 'pull_request' }}}}' or exclude pull_request in the job 'if' condition."
            ));
        }
    }
    Ok(())
}
