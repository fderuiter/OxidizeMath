#![doc = include_str!("../README.md")]
//! Workspace verification library for OxidizeMath.
//!
//! Exposes explicit-path [`WorkspaceContext`] entrypoints for all static, AST,
//! DAG, profile, policy, entropy, and certificate verification gates without
//! mutating process-global working directory state.
//!
//! # Examples
//!
//! ```rust
//! let ctx = unified_verification::WorkspaceContext::from_root(".");
//! assert_eq!(ctx.root(), std::path::Path::new("."));
//! ```

pub(crate) mod alloc_audit;
pub(crate) mod api_drift;
pub(crate) mod ast_helpers;
pub(crate) mod ast_visitor;
pub(crate) mod batch;
pub(crate) mod dag_gate;
pub(crate) mod doc_audit;
pub(crate) mod domain_coverage;
pub(crate) mod entropy_guard;
pub(crate) mod error_contracts;
pub(crate) mod manifest_cache;
pub(crate) mod maturity;
pub(crate) mod opt_out_scope;
pub(crate) mod policy_audit;
pub(crate) mod profile;
pub(crate) mod pyramid_cli;
pub(crate) mod records;
pub(crate) mod release_tag;
pub(crate) mod report;
pub(crate) mod security_gate;
pub(crate) mod staged_traceability;
pub(crate) mod suite_cli;
pub(crate) mod utils;
pub(crate) mod vulnerabilities;
pub(crate) mod wasm_coverage;
pub(crate) mod whitelist;
pub(crate) mod workflow_linter;

pub use manifest_cache::WorkspaceContext;
pub(crate) use suite_cli::*;
use utils::{check_file_lengths, check_staged_duplicates};

#[cfg(all(test, not(target_arch = "wasm32")))]
#[global_allocator]
static TEST_ALLOC: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[cfg(test)]
pub(crate) use ast_helpers::with_workspace_ast_cache;

pub(crate) fn workspace_ast_cache(
    no_ast_cache: bool,
) -> oxidize_traceability::traceability::AstCache {
    if no_ast_cache {
        oxidize_traceability::traceability::AstCache::new()
    } else {
        oxidize_traceability::traceability::AstCache::with_workspace_disk_cache()
    }
}

pub(crate) fn strip_no_ast_cache_flag(args: &[String]) -> (bool, Vec<String>) {
    let mut no_ast_cache = false;
    let mut filtered = Vec::with_capacity(args.len());
    for arg in args {
        if arg == "--no-ast-cache" {
            no_ast_cache = true;
        } else {
            filtered.push(arg.clone());
        }
    }
    (no_ast_cache, filtered)
}

fn run_check_profiles_cli(ctx: &WorkspaceContext) -> bool {
    let member_refs: Vec<&str> = ctx.members().iter().map(String::as_str).collect();
    profile::check_profiles_in_dir(ctx.root(), &member_refs, false)
}

fn run_policy_audit_cli(ctx: &WorkspaceContext, args: &[String]) -> bool {
    let targets = if args.is_empty() {
        ctx.members().to_vec()
    } else {
        args.to_vec()
    };
    let member_refs: Vec<&str> = targets.iter().map(String::as_str).collect();
    policy_audit::run_policy_audit_in_dir(ctx.root(), &member_refs)
}

fn run_check_entropy_cli(ctx: &WorkspaceContext, args: &[String]) -> bool {
    let debt = entropy_guard::check_entropy_in_dir(ctx.root(), args);
    let has_debt = !debt.is_empty();
    for d in debt {
        println!("{d}");
    }
    !has_debt
}

fn run_check_file_lengths_cli(ctx: &WorkspaceContext, args: &[String]) -> bool {
    let targets = if args.is_empty() {
        utils::default_file_length_targets(ctx.members())
    } else {
        args.to_vec()
    };
    let debt = check_file_lengths(&targets);
    let has_debt = !debt.is_empty();
    for d in debt {
        println!("{d}");
    }
    !has_debt
}

pub(crate) fn parse_check_certificate_opts(
    args: &[String],
) -> Result<report::certificate::CheckCertificateOptions, String> {
    let mut saw_check = false;
    let mut saw_write = false;
    let mut output_cert = None;
    let mut update_trust = false;
    let mut allow_local_dev = false;
    let mut idx = 0usize;
    while idx < args.len() {
        let arg = args[idx].as_str();
        match arg {
            "--check" => saw_check = true,
            "--write" => saw_write = true,
            "--update-trust" | "--write-trust" => update_trust = true,
            "--allow-local-dev" => allow_local_dev = true,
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
                    "Usage: unified_verification check-certificate [--check | --write] [--output-cert <path>] [--write-trust | --update-trust] [--allow-local-dev]"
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
        allow_local_dev,
    })
}

fn run_check_certificate_cli_with_cache_opt(
    ctx: &WorkspaceContext,
    args: &[String],
    no_ast_cache: bool,
) -> bool {
    let (flag_bypass, filtered) = strip_no_ast_cache_flag(args);
    let opts = match parse_check_certificate_opts(&filtered) {
        Ok(opts) => opts,
        Err(err) => {
            eprintln!("Error: {err}");
            return false;
        }
    };
    let mut cache = workspace_ast_cache(no_ast_cache || flag_bypass);
    report::certificate::sync_ast_certificate_with_cache(ctx.members(), &opts, &mut cache)
}

/// Runs `check-certificate` against an explicit [`WorkspaceContext`].
pub fn run_check_certificate_cli(ctx: &WorkspaceContext, args: &[String]) -> bool {
    run_check_certificate_cli_with_cache_opt(ctx, args, false)
}

fn run_pyramid_cli_entry(
    ctx: &WorkspaceContext,
    cmd: &str,
    args: &[String],
    no_ast_cache: bool,
) -> bool {
    let update_trust = args
        .iter()
        .any(|a| a == "--update-trust" || a == "--write-trust");
    let write_cert = args.iter().any(|a| a == "--write-certificate");
    let mut ok = pyramid_cli::dispatch_pyramid_cmd_with_trust(cmd, update_trust);
    if ok && cmd == "verify-pyramid" && write_cert {
        ok = run_check_certificate_cli_with_cache_opt(ctx, &["--write".to_string()], no_ast_cache);
    }
    ok
}

/// Dispatches a `unified_verification` CLI command against an explicit [`WorkspaceContext`].
pub fn dispatch_cli_in_workspace(ctx: &WorkspaceContext, args: &[String]) -> bool {
    let (no_ast_cache, tail) = if args.len() > 1 {
        strip_no_ast_cache_flag(&args[1..])
    } else {
        (false, Vec::new())
    };
    let Some(cmd) = tail.first().map(String::as_str) else {
        eprintln!("Usage: unified_verification <command>");
        return false;
    };
    let sub_args = &tail[1..];
    match cmd {
        "verify-records" => records::verify_records(sub_args),
        "traceability" => batch::run_traceability_in_process_opt(sub_args, no_ast_cache),
        "batch-ast" | "check-ast-batch" => batch::run_batch_ast_opt(no_ast_cache),
        "batch-static" => batch::run_batch_static_opt(sub_args, no_ast_cache),
        "batch-staged" | "lint-staged" => batch::run_batch_staged_opt(no_ast_cache),
        "check-dag" => dag_gate::check_dag_in_dir(ctx.root()),
        "verify-suite" => verify_suite_opt(sub_args, no_ast_cache),
        "check-certificate" => {
            run_check_certificate_cli_with_cache_opt(ctx, sub_args, no_ast_cache)
        }
        "sign-certificate" => report::signing::sign_certificate_cli(sub_args),
        "verify-certificate" => report::signing::verify_certificate_cli(sub_args),
        "regenerate-baseline" => {
            api_drift::regenerate_baseline_with_args(sub_args);
            true
        }
        "check-api-drift" => api_drift::check_api_drift(),
        "check-maturity" => maturity::check_maturity_opt(sub_args, no_ast_cache),
        "check-duplicates" => ast_visitor::run_clone_detector(),
        "check-profiles" => run_check_profiles_cli(ctx),
        "check-release-tag" => release_tag::run_check_release_tag_cli(sub_args),
        "check-staged-duplicates" => {
            check_staged_duplicates();
            true
        }
        "test-policy-audit" => run_policy_audit_cli(ctx, sub_args),
        "check-entropy" => run_check_entropy_cli(ctx, sub_args),
        "check-security" => security_gate::run_check_security_cli(sub_args),
        "check-vulnerabilities" => vulnerabilities::check_osv_vulnerabilities(),
        "check-file-lengths" => run_check_file_lengths_cli(ctx, sub_args),
        "lint-workflows" => workflow_linter::lint_workflows(),
        "check-docs" => doc_audit::run_doc_audit(sub_args),
        "list-examples" => doc_audit::list_registered_examples_cli(),
        cmd if pyramid_cli::is_pyramid_command(cmd) => {
            run_pyramid_cli_entry(ctx, cmd, sub_args, no_ast_cache)
        }
        _ => {
            eprintln!("Unknown command: {cmd}");
            false
        }
    }
}

#[cfg(test)]
#[path = "main_tests.rs"]
mod tests;
