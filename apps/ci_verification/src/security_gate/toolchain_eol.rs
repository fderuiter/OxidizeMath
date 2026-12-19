use crate::config::ToolchainEolConfig;
use crate::date::{SimpleDate, current_utc_date, parse_iso_date};
use std::fs;
use std::path::Path;

/// Parsed numeric `(major, minor, patch)` version tuple.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct NumericVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl NumericVersion {
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim().trim_start_matches('v');
        let mut parts = trimmed.split('.');
        let major: u32 = parts.next()?.parse().ok()?;
        let minor: u32 = match parts.next() {
            Some(m) => m.parse().ok()?,
            None => 0,
        };
        let patch: u32 = match parts.next() {
            Some(p) => p.parse().ok()?,
            None => 0,
        };
        if parts.next().is_some() {
            return None;
        }
        Some(Self {
            major,
            minor,
            patch,
        })
    }

    pub(crate) fn format_display(self) -> String {
        format!("{}.{}.{}", self.major, self.minor, self.patch)
    }
}

fn extract_min_version_from_constraint(raw: &str) -> Option<NumericVersion> {
    for part in raw.split(',') {
        let token = part.trim();
        let ver_str = token
            .strip_prefix(">=")
            .or_else(|| token.strip_prefix("=="))
            .or_else(|| token.strip_prefix("~="))
            .or_else(|| token.strip_prefix('^'))
            .or_else(|| token.strip_prefix('~'))
            .unwrap_or(token)
            .trim();
        let numeric: String = ver_str
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect();
        if let Some(ver) = NumericVersion::parse(&numeric) {
            return Some(ver);
        }
    }
    None
}

fn check_version_against_policy(
    runtime: &str,
    source_label: &str,
    actual: NumericVersion,
    min_raw: Option<&str>,
    policy: &ToolchainEolConfig,
    today: SimpleDate,
    violations: &mut Vec<String>,
) {
    if let Some(min_str) = min_raw {
        match NumericVersion::parse(min_str) {
            Some(min_ver) if actual < min_ver => {
                violations.push(format!(
                    "[!] EOL policy violation in {source_label}: {runtime} {} is below minimum supported version {min_str}",
                    actual.format_display()
                ));
            }
            None => violations.push(format!(
                "[!] Invalid min_{runtime} version `{min_str}` in [security.toolchain_eol]"
            )),
            _ => {}
        }
    }

    let candidate_keys = [
        format!("{runtime}:{}", actual.major),
        format!("{runtime}:{}.{}", actual.major, actual.minor),
        format!(
            "{runtime}:{}.{}.{}",
            actual.major, actual.minor, actual.patch
        ),
    ];
    for key in &candidate_keys {
        if let Some(eol_str) = policy.eol_dates.get(key)
            && let Ok(eol_date) = parse_iso_date(eol_str)
            && today > eol_date
        {
            violations.push(format!(
                "[!] EOL policy violation in {source_label}: {key} reached end-of-life on {eol_date} (today is {today} UTC)"
            ));
        }
    }
}

fn check_rust_toolchain(
    ws_root: &Path,
    policy: &ToolchainEolConfig,
    today: SimpleDate,
    violations: &mut Vec<String>,
) -> usize {
    let path = ws_root.join("rust-toolchain.toml");
    let Ok(content) = fs::read_to_string(&path) else {
        violations.push(format!("[!] EOL check failed: missing {}", path.display()));
        return 0;
    };
    let parsed: toml::Value = match toml::from_str(&content) {
        Ok(v) => v,
        Err(e) => {
            violations.push(format!("[!] Failed to parse rust-toolchain.toml: {e}"));
            return 0;
        }
    };
    let channel = parsed
        .get("toolchain")
        .and_then(|t| t.get("channel"))
        .and_then(toml::Value::as_str)
        .unwrap_or("");
    let Some(ver) = NumericVersion::parse(channel) else {
        violations.push(format!(
            "[!] EOL check failed: rust-toolchain.toml channel `{channel}` is not a pinned numeric version"
        ));
        return 0;
    };
    check_version_against_policy(
        "rust",
        "rust-toolchain.toml",
        ver,
        policy.min_rust.as_deref(),
        policy,
        today,
        violations,
    );
    1
}

fn check_lean_toolchain(
    ws_root: &Path,
    policy: &ToolchainEolConfig,
    today: SimpleDate,
    violations: &mut Vec<String>,
) -> usize {
    let path = ws_root.join("proofs/lean-toolchain");
    let Ok(content) = fs::read_to_string(&path) else {
        violations.push(format!("[!] EOL check failed: missing {}", path.display()));
        return 0;
    };
    let raw = content.trim();
    let ver_part = raw.rsplit(':').next().unwrap_or(raw);
    let Some(ver) = NumericVersion::parse(ver_part) else {
        violations.push(format!(
            "[!] EOL check failed: proofs/lean-toolchain `{raw}` does not contain a valid version"
        ));
        return 0;
    };
    check_version_against_policy(
        "lean",
        "proofs/lean-toolchain",
        ver,
        policy.min_lean.as_deref(),
        policy,
        today,
        violations,
    );
    1
}

fn check_python_manifest(
    ws_root: &Path,
    policy: &ToolchainEolConfig,
    today: SimpleDate,
    violations: &mut Vec<String>,
) -> usize {
    let rel = "crates/04_bindings/oxidize_py/pyproject.toml";
    let path = ws_root.join(rel);
    let Ok(content) = fs::read_to_string(&path) else {
        violations.push(format!("[!] EOL check failed: missing {}", path.display()));
        return 0;
    };
    let parsed: toml::Value = match toml::from_str(&content) {
        Ok(v) => v,
        Err(e) => {
            violations.push(format!("[!] Failed to parse {rel}: {e}"));
            return 0;
        }
    };
    let req = parsed
        .get("project")
        .and_then(|p| p.get("requires-python"))
        .and_then(toml::Value::as_str)
        .unwrap_or("");
    match extract_min_version_from_constraint(req) {
        Some(ver) => check_version_against_policy(
            "python",
            &format!("{rel} requires-python"),
            ver,
            policy.min_python.as_deref(),
            policy,
            today,
            violations,
        ),
        None => violations.push(format!(
            "[!] EOL check failed: {rel} is missing a valid `requires-python` version constraint"
        )),
    }
    if let Some(classifiers) = parsed
        .get("project")
        .and_then(|p| p.get("classifiers"))
        .and_then(toml::Value::as_array)
    {
        for cls in classifiers.iter().filter_map(toml::Value::as_str) {
            if let Some(py_ver) = cls.strip_prefix("Programming Language :: Python :: ")
                && py_ver.contains('.')
                && let Some(ver) = NumericVersion::parse(py_ver)
            {
                check_version_against_policy(
                    "python",
                    &format!("{rel} classifier `{cls}`"),
                    ver,
                    policy.min_python.as_deref(),
                    policy,
                    today,
                    violations,
                );
            }
        }
    }
    1
}

fn check_node_manifest(
    ws_root: &Path,
    policy: &ToolchainEolConfig,
    today: SimpleDate,
    violations: &mut Vec<String>,
) -> usize {
    let rel = "crates/04_bindings/oxidize_wasm/package.json";
    let path = ws_root.join(rel);
    let Ok(content) = fs::read_to_string(&path) else {
        violations.push(format!("[!] EOL check failed: missing {}", path.display()));
        return 0;
    };
    let parsed: serde_json::Value = match serde_json::from_str(&content) {
        Ok(v) => v,
        Err(e) => {
            violations.push(format!("[!] Failed to parse {rel}: {e}"));
            return 0;
        }
    };
    let node_req = parsed
        .get("engines")
        .and_then(|e| e.get("node"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    match extract_min_version_from_constraint(node_req) {
        Some(ver) => check_version_against_policy(
            "node",
            &format!("{rel} engines.node"),
            ver,
            policy.min_node.as_deref(),
            policy,
            today,
            violations,
        ),
        None => violations.push(format!(
            "[!] EOL check failed: {rel} is missing a valid `engines.node` version constraint"
        )),
    }
    1
}

fn yaml_scalar_to_string(val: &serde_json::Value) -> Option<String> {
    match val {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn check_workflow_steps(
    rel_path: &str,
    steps: &[serde_json::Value],
    policy: &ToolchainEolConfig,
    today: SimpleDate,
    violations: &mut Vec<String>,
) -> usize {
    let mut checked = 0usize;
    for step in steps {
        let Some(uses) = step.get("uses").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let (runtime, input_key, min_raw) = if uses.starts_with("actions/setup-python@") {
            ("python", "python-version", policy.min_python.as_deref())
        } else if uses.starts_with("actions/setup-node@") {
            ("node", "node-version", policy.min_node.as_deref())
        } else {
            continue;
        };
        checked += 1;
        let raw_ver = step
            .get("with")
            .and_then(|w| w.get(input_key))
            .and_then(yaml_scalar_to_string);
        match raw_ver.as_deref().and_then(NumericVersion::parse) {
            Some(ver) => check_version_against_policy(
                runtime,
                &format!("{rel_path} ({uses})"),
                ver,
                min_raw,
                policy,
                today,
                violations,
            ),
            None => violations.push(format!(
                "[!] EOL check failed: {rel_path} step `{uses}` is missing a valid numeric `{input_key}`"
            )),
        }
    }
    checked
}

fn check_workflow_runtime_pins(
    ws_root: &Path,
    policy: &ToolchainEolConfig,
    today: SimpleDate,
    violations: &mut Vec<String>,
) -> usize {
    let workflows_dir = ws_root.join(".github/workflows");
    let Ok(entries) = fs::read_dir(&workflows_dir) else {
        return 0;
    };
    let mut paths: Vec<_> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file() && matches!(p.extension().and_then(|e| e.to_str()), Some("yml" | "yaml"))
        })
        .collect();
    paths.sort();

    let mut checked = 0usize;
    for path in paths {
        let rel = path
            .strip_prefix(ws_root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(doc) = serde_saphyr::from_str::<serde_json::Value>(&content) else {
            violations.push(format!("[!] Failed to parse workflow YAML {rel}"));
            continue;
        };
        if let Some(jobs) = doc.get("jobs").and_then(serde_json::Value::as_object) {
            for job in jobs.values() {
                if let Some(steps) = job.get("steps").and_then(serde_json::Value::as_array) {
                    checked += check_workflow_steps(&rel, steps, policy, today, violations);
                }
            }
        }
    }
    checked
}

/// Enforces `[security.toolchain_eol]` offline against toolchain files, binding manifests, and workflows on a given UTC date.
pub(crate) fn check_toolchain_eol_on_date(
    ws_root: &Path,
    policy: &ToolchainEolConfig,
    today: SimpleDate,
) -> Result<usize, Vec<String>> {
    let mut violations = Vec::new();
    let mut checked = 0usize;

    if policy.min_rust.is_some() {
        checked += check_rust_toolchain(ws_root, policy, today, &mut violations);
    }
    if policy.min_lean.is_some() {
        checked += check_lean_toolchain(ws_root, policy, today, &mut violations);
    }
    if policy.min_python.is_some() {
        checked += check_python_manifest(ws_root, policy, today, &mut violations);
    }
    if policy.min_node.is_some() {
        checked += check_node_manifest(ws_root, policy, today, &mut violations);
    }
    if policy.min_python.is_some() || policy.min_node.is_some() {
        checked += check_workflow_runtime_pins(ws_root, policy, today, &mut violations);
    }

    if violations.is_empty() {
        Ok(checked)
    } else {
        Err(violations)
    }
}

/// Enforces `[security.toolchain_eol]` offline against the current UTC date.
pub(crate) fn check_toolchain_eol(
    ws_root: &Path,
    policy: &ToolchainEolConfig,
) -> Result<usize, Vec<String>> {
    check_toolchain_eol_on_date(ws_root, policy, current_utc_date())
}
