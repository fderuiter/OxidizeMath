#![doc = include_str!("../README.md")]

mod calibrate;
mod cli;
mod export;
mod fixtures;
mod io;
mod solvers;
mod verify;

#[cfg(test)]
mod contract_tests;
#[cfg(test)]
mod export_calibrate_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod verify_tests;

use cli::{CliCommand, OutputFormat, parse_args, usage_text};
use io::{format_solver_output, load_input_payload, write_output};
use oxidizemath::prelude::{MaturityTier, TheoryDescribable};
use serde_json::{Map, Value};
use solvers::{describe_solver, run_solver, solver_catalog};
use std::path::Path;
use std::process::exit;
use verify::run_offline_verification;

pub(crate) fn summary_banner() -> String {
    let fit_tier = oxidizemath::fit::FitModel::Linear.maturity_tier();
    format!(
        "oxidize-cli v{} (core fit kernel tier: {fit_tier:?})\n\
         Subcommands: list-solvers | describe | run | calibrate | export | check-fixtures | verify-certificate\n\
         Run domain demos via: cargo run --package oxidize-cli --features <domain> --example <name>\n\
         See apps/oxidize-cli/examples/README.md for all 32 registered examples.",
        env!("CARGO_PKG_VERSION")
    )
}

fn execute_command(cmd: CliCommand) -> Result<(), String> {
    match cmd {
        CliCommand::Banner => {
            println!("{}", summary_banner());
            debug_assert_eq!(
                oxidizemath::fit::FitModel::Linear.maturity_tier(),
                MaturityTier::Validated
            );
            Ok(())
        }
        CliCommand::Help => {
            println!("{}", usage_text());
            Ok(())
        }
        CliCommand::Version => {
            println!("oxidize-cli {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        CliCommand::ListSolvers { format } => handle_list_solvers(format),
        CliCommand::Describe { solver, format } => handle_describe(&solver, format),
        CliCommand::Run {
            solver,
            input,
            output,
            format,
        } => handle_run(&solver, input.as_deref(), output.as_deref(), format),
        CliCommand::Calibrate {
            target,
            input,
            output,
            format,
        } => calibrate::handle_calibrate(&target, &input, output.as_deref(), format),
        CliCommand::Export {
            kind,
            input,
            output,
            format,
        } => export::handle_export(&kind, input.as_deref(), output.as_deref(), format),
        CliCommand::CheckFixtures { dir, solver } => {
            handle_check_fixtures(dir.as_deref(), solver.as_deref())
        }
        CliCommand::VerifyCertificate {
            report_path,
            manifest,
            sums,
            base_dir,
            expected_pk,
        } => handle_verify_report(
            report_path.as_deref(),
            manifest.as_deref(),
            sums.as_deref(),
            base_dir.as_deref(),
            expected_pk.as_deref(),
        ),
    }
}

fn handle_run(
    solver: &str,
    input: Option<&Path>,
    output: Option<&Path>,
    format: OutputFormat,
) -> Result<(), String> {
    let payload = match input {
        Some(path) => load_input_payload(path)?,
        None => Value::Object(Map::new()),
    };
    let result = run_solver(solver, &payload)?;
    let rendered = format_solver_output(&result, format)?;
    write_output(output, &rendered)
}

fn handle_verify_report(
    report_path: Option<&Path>,
    manifest: Option<&Path>,
    sums: Option<&Path>,
    base_dir: Option<&Path>,
    expected_pk: Option<&str>,
) -> Result<(), String> {
    let summary = run_offline_verification(report_path, manifest, sums, base_dir, expected_pk)?;
    let verified_count = summary.verified_reports;
    let manifest_count = summary.checked_manifest_files;
    let checksum_count = summary.verified_checksum_files;
    println!(
        "Offline verification passed: {verified_count} certificate(s), {manifest_count} manifest(s), {checksum_count} SHA-256 file(s)."
    );
    Ok(())
}

fn handle_describe(solver: &str, format: OutputFormat) -> Result<(), String> {
    let schema = describe_solver(solver)?;
    if format == OutputFormat::Json {
        let json_str = serde_json::to_string_pretty(&schema)
            .map_err(|e| format!("Failed serializing solver schema: {e}"))?;
        println!("{json_str}");
        return Ok(());
    }
    let feature = match (schema.required_feature, schema.available) {
        (None, _) => "core".to_string(),
        (Some(feat), true) => feat.to_string(),
        (Some(feat), false) => format!("--features {feat}"),
    };
    let status = if schema.available {
        "enabled"
    } else {
        "disabled"
    };
    println!("Solver:      {}", schema.id);
    println!("Tier:        {}", schema.tier);
    println!("Crate:       {}", schema.crate_name);
    println!("Status:      {status} ({feature})");
    println!("Outputs:     {}", schema.outputs);
    println!("Description: {}\n", schema.description);
    println!(
        "{:<20} {:<16} {:<26} DESCRIPTION",
        "PARAMETER", "TYPE", "DEFAULT"
    );
    for param in schema.parameters {
        println!(
            "{:<20} {:<16} {:<26} {}",
            param.name, param.param_type, param.default, param.description
        );
    }
    println!(
        "\nExample:\n  printf '%s\\n' '{}' | oxidize-cli run --solver {} --input -",
        schema.example_json, schema.id
    );
    Ok(())
}

fn handle_check_fixtures(dir: Option<&Path>, solver: Option<&str>) -> Result<(), String> {
    let resolved = fixtures::resolve_fixtures_dir(dir);
    let report = fixtures::run_fixtures(&resolved, solver)?;
    println!(
        "Golden fixtures: {} passed, {} skipped, {} failed.",
        report.passed,
        report.skipped,
        report.failed.len()
    );
    if report.failed.is_empty() {
        Ok(())
    } else {
        Err(report.failed.join("\n"))
    }
}

fn handle_list_solvers(format: OutputFormat) -> Result<(), String> {
    let catalog = solver_catalog();
    if format == OutputFormat::Json {
        let json_str = serde_json::to_string_pretty(&catalog)
            .map_err(|e| format!("Failed serializing solver catalog: {e}"))?;
        println!("{json_str}");
        return Ok(());
    }
    println!(
        "{:<24} {:<12} {:<20} {:<10} {:<24} DESCRIPTION",
        "SOLVER", "TIER", "CRATE", "STATUS", "FEATURE"
    );
    for entry in catalog {
        let status = if entry.available {
            "enabled"
        } else {
            "disabled"
        };
        let feature = match (entry.required_feature, entry.available) {
            (None, _) => "core".to_string(),
            (Some(feat), true) => feat.to_string(),
            (Some(feat), false) => format!("--features {feat}"),
        };
        println!(
            "{:<24} {:<12} {:<20} {:<10} {:<24} {}",
            entry.id, entry.tier, entry.crate_name, status, feature, entry.description
        );
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = match parse_args(&args) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("Error: {err}");
            exit(2);
        }
    };
    if let Err(err) = execute_command(cmd) {
        eprintln!("Error: {err}");
        exit(1);
    }
}
