#![doc = include_str!("../README.md")]
use std::env;
mod alloc_audit;
mod api_drift;
mod ast_helpers;
mod ast_visitor;
mod batch;
mod dag_gate;
mod doc_audit;
mod entropy_guard;
mod error_contracts;
mod manifest_cache;
mod maturity;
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
    let (_, members) = oxidize_core::workspace::get_workspace_members();
    let member_refs: Vec<&str> = members.iter().map(String::as_str).collect();
    if !profile::check_profiles(&member_refs, false) {
        std::process::exit(1);
    }
}

fn run_policy_audit_cli(args: &[String]) {
    let targets = if args.is_empty() {
        oxidize_core::workspace::get_workspace_members().1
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
        oxidize_core::workspace::get_workspace_members().1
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

fn parse_check_certificate_mode(args: &[String]) -> Result<report::ReportMode, String> {
    let mut saw_check = false;
    let mut saw_strict = false;
    let mut saw_write = false;
    for arg in args {
        match arg.as_str() {
            "--check" => saw_check = true,
            "--strict-parity" | "--strict-certificate" => saw_strict = true,
            "--write" | "--write-tracked" => saw_write = true,
            _ => {
                return Err(
                    "Usage: unified_verification check-certificate [--check | --strict-parity | --write]"
                        .to_string(),
                );
            }
        }
    }
    if saw_write && (saw_check || saw_strict) {
        return Err(
            "Cannot combine `--write` with `--check` or `--strict-parity` in `check-certificate`"
                .to_string(),
        );
    }
    if saw_write {
        Ok(report::ReportMode::Write)
    } else if saw_strict {
        Ok(report::ReportMode::StrictParity)
    } else {
        Ok(report::ReportMode::Check)
    }
}

fn run_check_certificate_cli(args: &[String]) -> bool {
    let mode = match parse_check_certificate_mode(args) {
        Ok(mode) => mode,
        Err(err) => {
            eprintln!("Error: {err}");
            return false;
        }
    };
    let _root_guard = manifest_cache::WorkspaceRootGuard::enter();
    let (_, members) = manifest_cache::discover_workspace();
    let mut cache = oxidize_core::traceability::AstCache::new();
    report::certificate::sync_ast_certificate_with_cache(&members, mode, &mut cache)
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
        "merge-certificate" => {
            exit_if_failed(report::certificate::run_merge_certificate_cli(&args[2..]))
        }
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
            let mut ok = pyramid_cli::dispatch_pyramid_cmd(cmd);
            if ok && cmd == "verify-pyramid" && args[2..].iter().any(|a| a == "--write-certificate")
            {
                ok = run_check_certificate_cli(&["--write".to_string()]);
            }
            exit_if_failed(ok);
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
