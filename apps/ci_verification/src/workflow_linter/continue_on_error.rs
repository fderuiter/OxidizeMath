use serde_json::Value;

fn step_label(step: &Value, idx: usize) -> String {
    step.get("name")
        .and_then(Value::as_str)
        .map(|n| format!("step '{n}'"))
        .unwrap_or_else(|| format!("step #{}", idx + 1))
}

/// Rejects any workflow job or step whose `continue-on-error` field is not `false`.
pub(super) fn validate_continue_on_error(yaml: &Value) -> Result<(), String> {
    let jobs = match yaml.get("jobs") {
        Some(Value::Object(map)) => map,
        Some(_) => return Err("Workflow 'jobs' block must be a mapping.".to_string()),
        None => return Ok(()),
    };

    for (job_name, job_val) in jobs {
        let Some(job_map) = job_val.as_object() else {
            return Err(format!("Job '{job_name}' must be a mapping."));
        };

        if let Some(coe) = job_map.get("continue-on-error")
            && !matches!(coe, Value::Bool(false))
        {
            return Err(format!(
                "Job '{job_name}' sets 'continue-on-error: {coe}'; masking job failures with continue-on-error is forbidden (omit it or set explicit false)."
            ));
        }

        let Some(steps_val) = job_map.get("steps") else {
            continue;
        };
        let Some(steps) = steps_val.as_array() else {
            return Err(format!(
                "Job '{job_name}' 'steps' block must be a sequence."
            ));
        };
        for (idx, step) in steps.iter().enumerate() {
            if let Some(coe) = step.get("continue-on-error")
                && !matches!(coe, Value::Bool(false))
            {
                let label = step_label(step, idx);
                return Err(format!(
                    "Job '{job_name}' {label} sets 'continue-on-error: {coe}'; masking step failures with continue-on-error is forbidden (omit it or set explicit false)."
                ));
            }
        }
    }

    Ok(())
}
