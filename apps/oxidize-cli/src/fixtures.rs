//! Deterministic golden-fixture runner for `oxidize-cli check-fixtures`.

use crate::io::{check_tolerance, load_input_payload};
use crate::solvers::{is_solver_available, run_solver};
use oxidizemath::registry::TOLERANCE_STANDARD;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::fs;
use std::path::{Path, PathBuf};

/// Schema for a golden fixture JSON specification in `apps/oxidize-cli/fixtures/`.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct GoldenFixture {
    pub(crate) name: String,
    pub(crate) solver: String,
    #[serde(default)]
    pub(crate) input: Option<Value>,
    #[serde(default)]
    pub(crate) input_file: Option<String>,
    #[serde(default = "default_fixture_tol")]
    pub(crate) tolerance: f64,
    pub(crate) expected: Map<String, Value>,
}

fn default_fixture_tol() -> f64 {
    TOLERANCE_STANDARD
}

/// Aggregated result from executing golden fixture checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FixtureReport {
    pub(crate) passed: usize,
    pub(crate) skipped: usize,
    pub(crate) failed: Vec<String>,
}

/// Resolves the default `apps/oxidize-cli/fixtures` directory when `--dir` is omitted.
pub(crate) fn resolve_fixtures_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(dir) = explicit {
        return dir.to_path_buf();
    }
    for candidate in [
        PathBuf::from("apps/oxidize-cli/fixtures"),
        PathBuf::from("fixtures"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures"),
    ] {
        if candidate.is_dir() {
            return candidate;
        }
    }
    PathBuf::from("apps/oxidize-cli/fixtures")
}

/// Discovers and validates all `.json` golden fixtures under `dir`.
pub(crate) fn run_fixtures(
    dir: &Path,
    solver_filter: Option<&str>,
) -> Result<FixtureReport, String> {
    if !dir.is_dir() {
        return Err(format!(
            "Fixtures directory `{}` does not exist",
            dir.display()
        ));
    }
    let mut files = collect_fixture_files(dir)?;
    files.sort();
    if files.is_empty() {
        return Err(format!(
            "No `.json` fixture files found in `{}`",
            dir.display()
        ));
    }

    let mut report = FixtureReport {
        passed: 0,
        skipped: 0,
        failed: Vec::new(),
    };
    for file in files {
        evaluate_fixture_file(&file, dir, solver_filter, &mut report);
    }
    Ok(report)
}

fn collect_fixture_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("Failed reading fixtures dir `{}`: {e}", dir.display()))?;
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("json") {
            files.push(path);
        }
    }
    Ok(files)
}

fn evaluate_fixture_file(
    file: &Path,
    base_dir: &Path,
    solver_filter: Option<&str>,
    report: &mut FixtureReport,
) {
    let raw = match fs::read_to_string(file) {
        Ok(s) => s,
        Err(e) => {
            report
                .failed
                .push(format!("{}: read error: {e}", file.display()));
            return;
        }
    };
    let fixture: GoldenFixture = match serde_json::from_str(&raw) {
        Ok(f) => f,
        Err(e) => {
            report
                .failed
                .push(format!("{}: parse error: {e}", file.display()));
            return;
        }
    };
    if let Some(filter) = solver_filter
        && fixture.solver != filter
    {
        return;
    }
    if !is_solver_available(&fixture.solver) {
        println!(
            "  [SKIP] {} (solver `{}` requires its Cargo feature)",
            fixture.name, fixture.solver
        );
        report.skipped += 1;
        return;
    }
    if let Err(err) = check_single_fixture(&fixture, base_dir) {
        eprintln!("  [FAIL] {}: {err}", fixture.name);
        report.failed.push(format!("{}: {err}", fixture.name));
    } else {
        println!("  [PASS] {} ({})", fixture.name, fixture.solver);
        report.passed += 1;
    }
}

fn check_single_fixture(fixture: &GoldenFixture, base_dir: &Path) -> Result<(), String> {
    let tol = check_tolerance("fixture.tolerance", fixture.tolerance)?;
    let payload = if let Some(rel) = &fixture.input_file {
        load_input_payload(&base_dir.join(rel))?
    } else {
        fixture.input.clone().unwrap_or(Value::Object(Map::new()))
    };
    let out = run_solver(&fixture.solver, &payload)?;
    for (key, expected_val) in &fixture.expected {
        let actual_val = out.metrics.get(key).ok_or_else(|| {
            format!(
                "Missing expected metric `{key}` in output of `{}`",
                fixture.solver
            )
        })?;
        compare_json_values(key, actual_val, expected_val, tol)?;
    }
    Ok(())
}

fn compare_json_values(
    key: &str,
    actual: &Value,
    expected: &Value,
    tol: f64,
) -> Result<(), String> {
    match (actual, expected) {
        (Value::Number(a), Value::Number(e)) => {
            let av = a
                .as_f64()
                .ok_or_else(|| format!("Non-f64 actual `{key}`"))?;
            let ev = e
                .as_f64()
                .ok_or_else(|| format!("Non-f64 expected `{key}`"))?;
            let diff = (av - ev).abs();
            if !diff.is_finite() || diff > tol {
                return Err(format!(
                    "Metric `{key}` mismatch: actual={av}, expected={ev}, |diff|={diff:.3e} > tol={tol:.3e}"
                ));
            }
            Ok(())
        }
        (Value::Array(aa), Value::Array(ea)) if aa.len() == ea.len() => {
            for (idx, (av, ev)) in aa.iter().zip(ea.iter()).enumerate() {
                compare_json_values(&format!("{key}[{idx}]"), av, ev, tol)?;
            }
            Ok(())
        }
        _ if actual == expected => Ok(()),
        _ => Err(format!(
            "Metric `{key}` mismatch: actual={actual}, expected={expected}"
        )),
    }
}
