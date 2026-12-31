//! Hand-rolled `std::env::args` parser for `oxidize-cli` subcommands (zero `clap` dependency).

use std::path::PathBuf;

/// Output serialization format for `oxidize-cli run`, `calibrate`, `export`, and `list-solvers`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OutputFormat {
    Json,
    Csv,
    Obj,
    Text,
    Wgsl,
    Wav,
}

/// Parsed top-level CLI subcommand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CliCommand {
    Banner,
    Help,
    Version,
    ListSolvers {
        format: OutputFormat,
    },
    Describe {
        solver: String,
        format: OutputFormat,
    },
    Run {
        solver: String,
        input: Option<PathBuf>,
        output: Option<PathBuf>,
        format: OutputFormat,
    },
    Calibrate {
        target: String,
        input: PathBuf,
        output: Option<PathBuf>,
        format: OutputFormat,
    },
    Export {
        kind: String,
        input: Option<PathBuf>,
        output: Option<PathBuf>,
        format: Option<OutputFormat>,
    },
    CheckFixtures {
        dir: Option<PathBuf>,
        solver: Option<String>,
    },
    VerifyCertificate {
        report_path: Option<PathBuf>,
        manifest: Option<PathBuf>,
        sums: Option<PathBuf>,
        base_dir: Option<PathBuf>,
        expected_pk: Option<String>,
    },
}

/// Parses command-line arguments (excluding `argv[0]`) into a [`CliCommand`].
pub(crate) fn parse_args(args: &[String]) -> Result<CliCommand, String> {
    let Some(first) = args.first().map(String::as_str) else {
        return Ok(CliCommand::Banner);
    };
    match first {
        "-h" | "--help" | "help" => Ok(CliCommand::Help),
        "-V" | "--version" => Ok(CliCommand::Version),
        "list-solvers" => parse_list_solvers(&args[1..]),
        "describe" => parse_describe(&args[1..]),
        "run" => parse_run(&args[1..]),
        "calibrate" => parse_calibrate(&args[1..]),
        "export" => parse_export(&args[1..]),
        "check-fixtures" => parse_check_fixtures(&args[1..]),
        "verify-certificate" => parse_verify_report_args(&args[1..]),
        other => Err(format!(
            "Unknown subcommand `{other}`. Run `oxidize-cli --help` for usage."
        )),
    }
}

fn next_value<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str, String> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("Missing value for `{flag}`"))
}

fn parse_format(raw: &str) -> Result<OutputFormat, String> {
    match raw.to_ascii_lowercase().as_str() {
        "json" => Ok(OutputFormat::Json),
        "csv" => Ok(OutputFormat::Csv),
        "obj" => Ok(OutputFormat::Obj),
        "text" => Ok(OutputFormat::Text),
        "wgsl" => Ok(OutputFormat::Wgsl),
        "wav" => Ok(OutputFormat::Wav),
        other => Err(format!(
            "Unsupported format `{other}` (expected json, csv, obj, text, wgsl, or wav)"
        )),
    }
}

fn parse_list_solvers(args: &[String]) -> Result<CliCommand, String> {
    let mut format = OutputFormat::Text;
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--format" | "-f" => format = parse_format(next_value(args, &mut idx, "--format")?)?,
            "-h" | "--help" => return Ok(CliCommand::Help),
            other => return Err(format!("Unexpected flag `{other}` for `list-solvers`")),
        }
        idx += 1;
    }
    Ok(CliCommand::ListSolvers { format })
}

fn parse_describe(args: &[String]) -> Result<CliCommand, String> {
    let mut solver = None;
    let mut format = OutputFormat::Text;
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--solver" | "-s" => solver = Some(next_value(args, &mut idx, "--solver")?.to_string()),
            "--format" | "-f" => format = parse_format(next_value(args, &mut idx, "--format")?)?,
            "-h" | "--help" => return Ok(CliCommand::Help),
            other if !other.starts_with('-') && solver.is_none() => {
                solver = Some(other.to_string());
            }
            other => return Err(format!("Unexpected flag `{other}` for `describe`")),
        }
        idx += 1;
    }
    if !matches!(format, OutputFormat::Text | OutputFormat::Json) {
        return Err("`describe` only supports `--format text` or `--format json`".to_string());
    }
    let solver =
        solver.ok_or_else(|| "Missing required `<solver>` or `--solver <id>`".to_string())?;
    Ok(CliCommand::Describe { solver, format })
}

fn parse_run(args: &[String]) -> Result<CliCommand, String> {
    let mut solver = None;
    let mut input = None;
    let mut output = None;
    let mut format = OutputFormat::Json;
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--solver" | "-s" => solver = Some(next_value(args, &mut idx, "--solver")?.to_string()),
            "--input" | "-i" => input = Some(PathBuf::from(next_value(args, &mut idx, "--input")?)),
            "--output" | "-o" => {
                output = Some(PathBuf::from(next_value(args, &mut idx, "--output")?))
            }
            "--format" | "-f" => format = parse_format(next_value(args, &mut idx, "--format")?)?,
            "-h" | "--help" => return Ok(CliCommand::Help),
            other => return Err(format!("Unexpected flag `{other}` for `run`")),
        }
        idx += 1;
    }
    let solver = solver.ok_or_else(|| "Missing required `--solver <id>` flag".to_string())?;
    Ok(CliCommand::Run {
        solver,
        input,
        output,
        format,
    })
}

fn parse_calibrate(args: &[String]) -> Result<CliCommand, String> {
    let mut target = None;
    let mut input = None;
    let mut output = None;
    let mut format = OutputFormat::Json;
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--target" | "-t" => target = Some(next_value(args, &mut idx, "--target")?.to_string()),
            "--input" | "-i" => input = Some(PathBuf::from(next_value(args, &mut idx, "--input")?)),
            "--output" | "-o" => {
                output = Some(PathBuf::from(next_value(args, &mut idx, "--output")?))
            }
            "--format" | "-f" => format = parse_format(next_value(args, &mut idx, "--format")?)?,
            "-h" | "--help" => return Ok(CliCommand::Help),
            other => return Err(format!("Unexpected flag `{other}` for `calibrate`")),
        }
        idx += 1;
    }
    let target = target.ok_or_else(|| "Missing required `--target <id>` flag".to_string())?;
    let input = input.ok_or_else(|| "Missing required `--input <file|->` flag".to_string())?;
    Ok(CliCommand::Calibrate {
        target,
        input,
        output,
        format,
    })
}

/// Resolves the effective [`OutputFormat`] for an `export --kind <kind>` invocation
/// and rejects unsupported explicit `--format` combinations.
pub(crate) fn resolve_export_format(
    kind: &str,
    format: Option<OutputFormat>,
) -> Result<OutputFormat, String> {
    match kind {
        "table" | "actuarial-audit" | "waterfall" => match format.unwrap_or(OutputFormat::Csv) {
            fmt @ (OutputFormat::Csv | OutputFormat::Json) => Ok(fmt),
            other => Err(format!(
                "Export kind `{kind}` only supports `--format csv` or `--format json` (got {other:?})"
            )),
        },
        "shader-domain-coloring" | "shader-fractal" | "shader-pde-compute" => {
            match format.unwrap_or(OutputFormat::Wgsl) {
                OutputFormat::Wgsl => Ok(OutputFormat::Wgsl),
                other => Err(format!(
                    "Export kind `{kind}` only supports `--format wgsl` (got {other:?})"
                )),
            }
        }
        "wav-sine" => match format.unwrap_or(OutputFormat::Wav) {
            OutputFormat::Wav => Ok(OutputFormat::Wav),
            other => Err(format!(
                "Export kind `{kind}` only supports `--format wav` (got {other:?})"
            )),
        },
        other => Err(format!(
            "Unknown export kind `{other}`. Supported: table, shader-domain-coloring, shader-fractal, shader-pde-compute, wav-sine, actuarial-audit, waterfall"
        )),
    }
}

fn parse_export(args: &[String]) -> Result<CliCommand, String> {
    let mut kind = None;
    let mut input = None;
    let mut output = None;
    let mut format = None;
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--kind" | "-k" => kind = Some(next_value(args, &mut idx, "--kind")?.to_string()),
            "--input" | "-i" => input = Some(PathBuf::from(next_value(args, &mut idx, "--input")?)),
            "--output" | "-o" => {
                output = Some(PathBuf::from(next_value(args, &mut idx, "--output")?))
            }
            "--format" | "-f" => {
                format = Some(parse_format(next_value(args, &mut idx, "--format")?)?)
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            other => return Err(format!("Unexpected flag `{other}` for `export`")),
        }
        idx += 1;
    }
    let kind = kind.ok_or_else(|| "Missing required `--kind <id>` flag".to_string())?;
    let _ = resolve_export_format(&kind, format)?;
    Ok(CliCommand::Export {
        kind,
        input,
        output,
        format,
    })
}

fn parse_check_fixtures(args: &[String]) -> Result<CliCommand, String> {
    let mut dir = None;
    let mut solver = None;
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--dir" | "-d" => dir = Some(PathBuf::from(next_value(args, &mut idx, "--dir")?)),
            "--solver" | "-s" => solver = Some(next_value(args, &mut idx, "--solver")?.to_string()),
            "-h" | "--help" => return Ok(CliCommand::Help),
            other => return Err(format!("Unexpected flag `{other}` for `check-fixtures`")),
        }
        idx += 1;
    }
    Ok(CliCommand::CheckFixtures { dir, solver })
}

fn parse_verify_report_args(args: &[String]) -> Result<CliCommand, String> {
    let mut report_path = None;
    let mut manifest = None;
    let mut sums = None;
    let mut base_dir = None;
    let mut expected_pk = None;
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--cert" | "-c" => {
                report_path = Some(PathBuf::from(next_value(args, &mut idx, "--cert")?))
            }
            "--manifest" | "-m" => {
                manifest = Some(PathBuf::from(next_value(args, &mut idx, "--manifest")?))
            }
            "--sums" => sums = Some(PathBuf::from(next_value(args, &mut idx, "--sums")?)),
            "--base-dir" => {
                base_dir = Some(PathBuf::from(next_value(args, &mut idx, "--base-dir")?))
            }
            "--public-key" => {
                expected_pk = Some(
                    next_value(args, &mut idx, "--public-key")?
                        .trim()
                        .to_ascii_lowercase(),
                );
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            other => {
                return Err(format!(
                    "Unexpected flag `{other}` for `verify-certificate`"
                ));
            }
        }
        idx += 1;
    }
    if report_path.is_none() && manifest.is_none() && sums.is_none() {
        return Err(
            "Provide at least one of `--cert <path>`, `--manifest <path>`, or `--sums <path>`"
                .to_string(),
        );
    }
    Ok(CliCommand::VerifyCertificate {
        report_path,
        manifest,
        sums,
        base_dir,
        expected_pk,
    })
}

/// Returns human-readable usage documentation for `oxidize-cli`.
pub(crate) fn usage_text() -> &'static str {
    "Usage: oxidize-cli <command> [options]\n\n\
     Commands:\n\
       list-solvers [--format text|json]\n\
       describe [--solver] <id> [--format text|json]\n\
       run --solver <id> [--input <file.json|file.csv|->] [--output <file>] [--format json|csv|obj]\n\
       calibrate --target <battery|survival|win-ratio|composite-win-ratio|portfolio|glicko2|loss-triangle> --input <file|-> [--output <file>] [--format json|csv]\n\
       export --kind <table|shader-domain-coloring|shader-fractal|shader-pde-compute|wav-sine|actuarial-audit|waterfall> [--input <file|->] [--output <file>] [--format csv|json|wgsl|wav]\n\
       check-fixtures [--dir <fixtures_dir>] [--solver <id>]\n\
       verify-certificate [--cert <Verification_Certificate.json>] [--manifest <traceability_manifest.json>] [--sums <SHA256SUMS>] [--base-dir <dir>] [--public-key <64-hex>]\n\
       --version | -V\n\
       --help | -h"
}
