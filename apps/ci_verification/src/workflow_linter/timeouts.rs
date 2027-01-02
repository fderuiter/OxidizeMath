use serde_json::{Map, Value};

/// Maximum permitted `timeout-minutes` value for non-Windows workflow jobs.
pub const MAX_JOB_TIMEOUT_MINUTES: u64 = 60;
/// Maximum permitted `timeout-minutes` value for Windows native workflow jobs.
pub const MAX_WINDOWS_JOB_TIMEOUT_MINUTES: u64 = 90;

fn is_windows_runner_label(label: &str) -> bool {
    label.trim().to_ascii_lowercase().starts_with("windows-")
}

fn is_windows_runner(runs_on: Option<&Value>) -> bool {
    match runs_on {
        Some(Value::String(label)) => is_windows_runner_label(label),
        Some(Value::Array(labels)) => labels
            .iter()
            .filter_map(Value::as_str)
            .any(is_windows_runner_label),
        _ => false,
    }
}

fn max_timeout_for_runs_on(runs_on: Option<&Value>) -> u64 {
    if is_windows_runner(runs_on) {
        MAX_WINDOWS_JOB_TIMEOUT_MINUTES
    } else {
        MAX_JOB_TIMEOUT_MINUTES
    }
}

fn parse_matrix_expression(expr: &str) -> Option<&str> {
    let inner = expr.trim().strip_prefix("${{")?.strip_suffix("}}")?.trim();
    let field = inner.strip_prefix("matrix.")?;
    if !field.is_empty()
        && field
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        Some(field)
    } else {
        None
    }
}

fn validate_timeout_number(job_name: &str, value: &Value, max_minutes: u64) -> Result<(), String> {
    match value {
        Value::Number(num) if num.as_u64().is_some_and(|m| (1..=max_minutes).contains(&m)) => {
            Ok(())
        }
        Value::Number(num) if num.as_u64().is_some_and(|m| m > max_minutes) => Err(format!(
            "Job '{job_name}' timeout-minutes ({num}) exceeds the maximum allowed {max_minutes} minutes."
        )),
        _ => Err(format!(
            "Job '{job_name}' timeout-minutes must be a positive integer."
        )),
    }
}

fn validate_matrix_timeout(
    job_name: &str,
    job_map: &Map<String, Value>,
    field: &str,
) -> Result<(), String> {
    let Some(matrix) = job_map
        .get("strategy")
        .and_then(|s| s.get("matrix"))
        .and_then(Value::as_object)
    else {
        return Err(format!(
            "Job '{job_name}' timeout-minutes references 'matrix.{field}' without a static 'strategy.matrix.include' definition."
        ));
    };
    if matrix.keys().any(|k| k != "include") {
        return Err(format!(
            "Job '{job_name}' timeout-minutes references 'matrix.{field}' on a matrix with non-include axes; use a static 'include'-only matrix or an integer timeout-minutes."
        ));
    }
    let Some(includes) = matrix.get("include").and_then(Value::as_array) else {
        return Err(format!(
            "Job '{job_name}' timeout-minutes references 'matrix.{field}' without a 'strategy.matrix.include' sequence."
        ));
    };
    if includes.is_empty() {
        return Err(format!(
            "Job '{job_name}' strategy.matrix.include must not be empty when referencing 'matrix.{field}' for timeout-minutes."
        ));
    }

    let runs_on_matrix_field = job_map
        .get("runs-on")
        .and_then(Value::as_str)
        .and_then(parse_matrix_expression);

    for (idx, entry) in includes.iter().enumerate() {
        let Some(entry_map) = entry.as_object() else {
            return Err(format!(
                "Job '{job_name}' strategy.matrix.include[{idx}] must be a mapping."
            ));
        };
        let Some(timeout_val) = entry_map.get(field) else {
            return Err(format!(
                "Job '{job_name}' strategy.matrix.include[{idx}] is missing '{field}' for 'timeout-minutes'."
            ));
        };
        let effective_runs_on = runs_on_matrix_field
            .map(|os_field| entry_map.get(os_field))
            .unwrap_or_else(|| job_map.get("runs-on"));
        let max_minutes = max_timeout_for_runs_on(effective_runs_on);
        validate_timeout_number(job_name, timeout_val, max_minutes)?;
    }

    Ok(())
}

/// Validates job-level `timeout-minutes` settings, exempting `jobs.<id>.uses` reusable workflow
/// callers and rejecting schema-invalid `timeout-minutes` on `uses` jobs.
pub(super) fn validate_job_timeouts(yaml: &Value) -> Result<(), String> {
    let jobs = match yaml.get("jobs") {
        Some(Value::Object(map)) => map,
        Some(_) => return Err("Workflow 'jobs' block must be a mapping.".to_string()),
        None => return Err("Workflow is missing a 'jobs' block.".to_string()),
    };

    for (job_name, job_val) in jobs {
        let job_map = match job_val {
            Value::Object(map) => map,
            _ => return Err(format!("Job '{job_name}' must be a mapping.")),
        };

        if job_map.contains_key("uses") {
            if job_map.contains_key("timeout-minutes") {
                return Err(format!(
                    "Job '{job_name}' calls a reusable workflow via 'uses' and must not specify 'timeout-minutes'."
                ));
            }
            continue;
        }

        match job_map.get("timeout-minutes") {
            Some(val @ Value::Number(_)) => {
                let max_minutes = max_timeout_for_runs_on(job_map.get("runs-on"));
                validate_timeout_number(job_name, val, max_minutes)?;
            }
            Some(Value::String(expr)) if parse_matrix_expression(expr).is_some() => {
                let field = parse_matrix_expression(expr).unwrap_or_default();
                validate_matrix_timeout(job_name, job_map, field)?;
            }
            Some(_) => {
                return Err(format!(
                    "Job '{job_name}' timeout-minutes must be a positive integer."
                ));
            }
            None => {
                return Err(format!(
                    "Job '{job_name}' is missing a 'timeout-minutes' specification."
                ));
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::validate_job_timeouts;
    use serde_json::Value;

    fn check(yaml_str: &str) -> Result<(), String> {
        let yaml: Value = serde_saphyr::from_str(yaml_str).unwrap();
        validate_job_timeouts(&yaml)
    }

    #[test]
    fn test_windows_runner_allows_up_to_90_minutes_while_non_windows_stays_at_60() {
        assert!(
            check("jobs:\n  win:\n    runs-on: windows-latest\n    timeout-minutes: 75\n").is_ok()
        );
        assert!(
            check("jobs:\n  win:\n    runs-on: windows-latest\n    timeout-minutes: 90\n").is_ok()
        );
        let win_err =
            check("jobs:\n  win:\n    runs-on: windows-latest\n    timeout-minutes: 91\n")
                .unwrap_err();
        assert!(
            win_err.contains("90") && win_err.contains("win"),
            "err: {win_err}"
        );

        let linux_err =
            check("jobs:\n  lin:\n    runs-on: ubuntu-latest\n    timeout-minutes: 61\n")
                .unwrap_err();
        assert!(
            linux_err.contains("60") && linux_err.contains("lin"),
            "err: {linux_err}"
        );

        let mac_err = check("jobs:\n  mac:\n    runs-on: macos-latest\n    timeout-minutes: 61\n")
            .unwrap_err();
        assert!(
            mac_err.contains("60") && mac_err.contains("mac"),
            "err: {mac_err}"
        );
    }

    #[test]
    fn test_matrix_timeout_validates_per_platform_include_entries() {
        let valid = "\
jobs:
  build-desktop:
    runs-on: ${{ matrix.os }}
    timeout-minutes: ${{ matrix.timeout_minutes }}
    strategy:
      matrix:
        include:
          - { os: windows-latest, timeout_minutes: 75 }
          - { os: macos-latest, timeout_minutes: 60 }
";
        assert_eq!(check(valid), Ok(()));

        let mac_too_high = "\
jobs:
  build-desktop:
    runs-on: ${{ matrix.os }}
    timeout-minutes: ${{ matrix.timeout_minutes }}
    strategy:
      matrix:
        include:
          - { os: windows-latest, timeout_minutes: 75 }
          - { os: macos-latest, timeout_minutes: 61 }
";
        let err = check(mac_too_high).unwrap_err();
        assert!(err.contains("60") && err.contains("61"), "err: {err}");

        let missing_field = "\
jobs:
  build-desktop:
    runs-on: ${{ matrix.os }}
    timeout-minutes: ${{ matrix.timeout_minutes }}
    strategy:
      matrix:
        include:
          - { os: windows-latest, timeout_minutes: 75 }
          - { os: macos-latest }
";
        let err = check(missing_field).unwrap_err();
        assert!(err.contains("missing 'timeout_minutes'"), "err: {err}");

        let extra_axis = "\
jobs:
  build-desktop:
    runs-on: ${{ matrix.os }}
    timeout-minutes: ${{ matrix.timeout_minutes }}
    strategy:
      matrix:
        os: [ubuntu-latest]
        include:
          - { os: windows-latest, timeout_minutes: 75 }
";
        let err = check(extra_axis).unwrap_err();
        assert!(err.contains("non-include axes"), "err: {err}");
    }

    #[test]
    fn test_ci_workflow_build_desktop_matrix_timeouts() {
        let ci_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(".github/workflows/ci.yml");
        let raw = std::fs::read_to_string(&ci_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", ci_path.display()));
        let yaml: Value = serde_saphyr::from_str(&raw).expect("ci.yml must parse as YAML");
        assert_eq!(validate_job_timeouts(&yaml), Ok(()));

        let job = &yaml["jobs"]["build-desktop"];
        assert_eq!(
            job["timeout-minutes"].as_str(),
            Some("${{ matrix.timeout_minutes }}")
        );
        let includes = job["strategy"]["matrix"]["include"]
            .as_array()
            .expect("build-desktop must define strategy.matrix.include");
        let timeout_for = |os: &str| {
            includes
                .iter()
                .find(|entry| entry["os"].as_str() == Some(os))
                .and_then(|entry| entry["timeout_minutes"].as_u64())
        };
        assert_eq!(timeout_for("windows-latest"), Some(75));
        assert_eq!(timeout_for("macos-latest"), Some(60));
    }
}
