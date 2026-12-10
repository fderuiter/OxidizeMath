#![doc = include_str!("../README.md")]

mod cli;
mod fixtures;
mod io;
mod solvers;
mod verify;

#[cfg(test)]
mod tests;

use cli::{CliCommand, OutputFormat, parse_args, usage_text};
use io::{format_solver_output, load_input_payload, write_output};
use oxidizemath::prelude::{MaturityTier, TheoryDescribable};
use serde_json::{Map, Value};
use solvers::{run_solver, solver_catalog};
use std::process::exit;
use verify::run_offline_verification;

pub(crate) fn summary_banner() -> String {
    let fit_tier = oxidizemath::fit::FitModel::Linear.maturity_tier();
    format!(
        "oxidize-cli v{} (core fit kernel tier: {fit_tier:?})\n\
         Subcommands: list-solvers | run | check-fixtures | verify-certificate\n\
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
        CliCommand::ListSolvers { format } => handle_list_solvers(format),
        CliCommand::Run {
            solver,
            input,
            output,
            format,
        } => {
            let payload = match input.as_deref() {
                Some(path) => load_input_payload(path)?,
                None => Value::Object(Map::new()),
            };
            let result = run_solver(&solver, &payload)?;
            let rendered = format_solver_output(&result, format)?;
            write_output(output.as_deref(), &rendered)
        }
        CliCommand::CheckFixtures { dir, solver } => {
            handle_check_fixtures(dir.as_deref(), solver.as_deref())
        }
        CliCommand::VerifyCertificate {
            cert,
            manifest,
            sums,
            base_dir,
            public_key,
        } => {
            let summary = run_offline_verification(
                cert.as_deref(),
                manifest.as_deref(),
                sums.as_deref(),
                base_dir.as_deref(),
                public_key.as_deref(),
            )?;
            println!(
                "Offline verification passed: {} certificate(s), {} manifest(s), {} SHA-256 file(s).",
                summary.checked_certificates,
                summary.checked_manifest_files,
                summary.verified_checksum_files
            );
            Ok(())
        }
    }
}

fn handle_check_fixtures(
    dir: Option<&std::path::Path>,
    solver: Option<&str>,
) -> Result<(), String> {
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
        "{:<24} {:<12} {:<20} {:<10} DESCRIPTION",
        "SOLVER", "TIER", "CRATE", "STATUS"
    );
    for entry in catalog {
        let status = if entry.available {
            "enabled"
        } else {
            "feature"
        };
        println!(
            "{:<24} {:<12} {:<20} {:<10} {}",
            entry.id, entry.tier, entry.crate_name, status, entry.description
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
