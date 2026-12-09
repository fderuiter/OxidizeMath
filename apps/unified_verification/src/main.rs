#![doc = include_str!("../README.md")]
use std::env;
mod alloc_audit;
mod api_drift;
mod ast_helpers;
mod ast_visitor;
mod batch;
mod dag_gate;
mod doc_audit;
mod domain_coverage;
mod entropy_guard;
mod error_contracts;
mod manifest_cache;
mod maturity;
mod opt_out_scope;
mod policy_audit;
mod profile;
mod pyramid_cli;
mod records;
mod release_tag;
mod report;
mod security_gate;
mod staged_traceability;
mod suite_cli;
mod utils;
mod vulnerabilities;
mod wasm_coverage;
mod whitelist;
mod workflow_linter;
pub(crate) use suite_cli::*;
use utils::{check_file_lengths, check_staged_duplicates};

#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_ALLOC: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[cfg(test)]
/// Test mutex to synchronize tests that modify process working directory.
pub static DIR_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) use ast_helpers::with_workspace_ast_cache;

fn run_check_profiles_cli() {
    let (_, members) = oxidize_traceability::workspace::get_workspace_members();
    let member_refs: Vec<&str> = members.iter().map(String::as_str).collect();
    if !profile::check_profiles(&member_refs, false) {
        std::process::exit(1);
    }
}

fn run_policy_audit_cli(args: &[String]) {
    let targets = if args.is_empty() {
        oxidize_traceability::workspace::get_workspace_members().1
    } else {
        args.to_vec()
    };
    let member_refs: Vec<&str> = targets.iter().map(String::as_str).collect();
    if !policy_audit::run_policy_audit(&member_refs) {
        std::process::exit(1);
    }
}

fn run_check_entropy_cli(args: &[String]) {
    let debt = entropy_guard::check_entropy(args);
    let has_debt = !debt.is_empty();
    for d in debt {
        println!("{}", d);
    }
    if has_debt {
        std::process::exit(1);
    }
}

fn run_check_file_lengths_cli(args: &[String]) {
    let targets = if args.is_empty() {
        let members = oxidize_traceability::workspace::get_workspace_members().1;
        utils::default_file_length_targets(&members)
    } else {
        args.to_vec()
    };
    let debt = check_file_lengths(&targets);
    let has_debt = !debt.is_empty();
    for d in debt {
        println!("{}", d);
    }
    if has_debt {
        std::process::exit(1);
    }
}

fn parse_check_certificate_opts(
    args: &[String],
) -> Result<report::certificate::CheckCertificateOptions, String> {
    let mut saw_check = false;
    let mut saw_write = false;
    let mut output_cert = None;
    let mut update_trust = false;
    let mut idx = 0usize;
    while idx < args.len() {
        let arg = args[idx].as_str();
        match arg {
            "--check" => saw_check = true,
            "--write" => saw_write = true,
            "--update-trust" | "--write-trust" => update_trust = true,
            "--output-cert" => {
                idx += 1;
                let Some(next) = args.get(idx) else {
                    return Err("Missing value for --output-cert <path>".to_string());
                };
                output_cert = Some(suite_cli::parse_non_empty_cert_path(next)?);
            }
            _ if arg.starts_with("--output-cert=") => {
                output_cert = Some(suite_cli::parse_non_empty_cert_path(
                    &arg["--output-cert=".len()..],
                )?);
            }
            _ => {
                return Err(
                    "Usage: unified_verification check-certificate [--check | --write] [--output-cert <path>] [--write-trust | --update-trust]"
                        .to_string(),
                );
            }
        }
        idx += 1;
    }
    if saw_write && saw_check {
        return Err("Cannot combine `--write` with `--check` in `check-certificate`".to_string());
    }
    let mode = if saw_write {
        report::ReportMode::Write
    } else {
        report::ReportMode::Check
    };
    Ok(report::certificate::CheckCertificateOptions {
        mode,
        output_cert,
        update_trust,
        skip_redundant_static_debt: false,
    })
}

fn run_check_certificate_cli(args: &[String]) -> bool {
    let opts = match parse_check_certificate_opts(args) {
        Ok(opts) => opts,
        Err(err) => {
            eprintln!("Error: {err}");
            return false;
        }
    };
    let _root_guard = manifest_cache::WorkspaceRootGuard::enter();
    let (_, members) = manifest_cache::discover_workspace();
    let mut cache = oxidize_traceability::traceability::AstCache::with_workspace_disk_cache();
    report::certificate::sync_ast_certificate_with_cache(&members, &opts, &mut cache)
}

fn run_pyramid_cli_entry(cmd: &str, args: &[String]) -> bool {
    let update_trust = args
        .iter()
        .any(|a| a == "--update-trust" || a == "--write-trust");
    let write_cert = args.iter().any(|a| a == "--write-certificate");
    let mut ok = pyramid_cli::dispatch_pyramid_cmd_with_trust(cmd, update_trust);
    if ok && cmd == "verify-pyramid" && write_cert {
        ok = run_check_certificate_cli(&["--write".to_string()]);
    }
    ok
}

fn exit_if_failed(passed: bool) {
    if !passed {
        std::process::exit(1);
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: unified_verification <command>");
        std::process::exit(1);
    }
    match args[1].as_str() {
        "verify-records" => exit_if_failed(records::verify_records(&args[2..])),
        "traceability" => exit_if_failed(batch::run_traceability_in_process(&args[2..])),
        "batch-ast" | "check-ast-batch" => exit_if_failed(batch::run_batch_ast()),
        "batch-static" => exit_if_failed(batch::run_batch_static(&args[2..])),
        "batch-staged" | "lint-staged" => exit_if_failed(batch::run_batch_staged()),
        "check-dag" => exit_if_failed(dag_gate::run_check_dag_cli()),
        "verify-suite" => verify_suite(&args[2..]),
        "check-certificate" => exit_if_failed(run_check_certificate_cli(&args[2..])),
        "sign-certificate" => exit_if_failed(report::signing::sign_certificate_cli(&args[2..])),
        "verify-certificate" => exit_if_failed(report::signing::verify_certificate_cli(&args[2..])),
        "regenerate-baseline" => api_drift::regenerate_baseline_with_args(&args[2..]),
        "check-api-drift" => exit_if_failed(api_drift::check_api_drift()),
        "check-maturity" => exit_if_failed(maturity::check_maturity(&args[2..])),
        "check-duplicates" => exit_if_failed(ast_visitor::run_clone_detector()),
        "check-profiles" => run_check_profiles_cli(),
        "check-release-tag" => exit_if_failed(release_tag::run_check_release_tag_cli(&args[2..])),
        "check-staged-duplicates" => check_staged_duplicates(),
        "test-policy-audit" => run_policy_audit_cli(&args[2..]),
        "check-entropy" => run_check_entropy_cli(&args[2..]),
        "check-security" => exit_if_failed(security_gate::run_check_security_cli(&args[2..])),
        "check-vulnerabilities" => exit_if_failed(vulnerabilities::check_osv_vulnerabilities()),
        "check-file-lengths" => run_check_file_lengths_cli(&args[2..]),
        "lint-workflows" => exit_if_failed(workflow_linter::lint_workflows()),
        "check-docs" => exit_if_failed(doc_audit::run_doc_audit(&args[2..])),
        "list-examples" => exit_if_failed(doc_audit::list_registered_examples_cli()),
        cmd if pyramid_cli::is_pyramid_command(cmd) => {
            exit_if_failed(run_pyramid_cli_entry(cmd, &args[2..]));
        }
        _ => {
            eprintln!("Unknown command: {}", args[1]);
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
#[path = "main_tests.rs"]
mod tests;
