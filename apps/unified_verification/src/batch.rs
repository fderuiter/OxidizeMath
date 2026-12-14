mod whitelist_diff;

#[cfg(test)]
pub(crate) use whitelist_diff::select_touched_policy_members;
pub(crate) use whitelist_diff::select_touched_policy_members_scoped;

use oxidize_traceability::traceability::AstCache;
use std::path::Path;
use std::process::Command;

fn print_debt_items(debt: Vec<String>) -> bool {
    let passed = debt.is_empty();
    for item in debt {
        println!("{}", item);
    }
    passed
}

pub fn run_traceability_with_cache(auto_fix: bool, cache: &mut AstCache) -> bool {
    match oxidize_traceability::traceability::run_workspace_traceability_with_cache(auto_fix, cache)
    {
        Ok(passed) => passed,
        Err(err) => {
            eprintln!("Error scanning repository: {}", err);
            false
        }
    }
}

pub fn run_traceability_in_process_opt(args: &[String], no_ast_cache: bool) -> bool {
    let (flag_bypass, filtered) = crate::strip_no_ast_cache_flag(args);
    let auto_fix = filtered.iter().any(|arg| arg == "--auto-fix");
    let mut cache = crate::workspace_ast_cache(no_ast_cache || flag_bypass);
    run_traceability_with_cache(auto_fix, &mut cache)
}

pub fn run_batch_ast_with_cache(members: &[String], cache: &mut AstCache) -> bool {
    let mut manifest_cache = crate::manifest_cache::ManifestCache::new();
    run_batch_ast_with_caches(members, cache, &mut manifest_cache)
}

pub(crate) fn run_batch_ast_with_caches(
    members: &[String],
    cache: &mut AstCache,
    manifest_cache: &mut crate::manifest_cache::ManifestCache,
) -> bool {
    println!("=== Running Single-Pass AST Verification Batch ===");
    let mut passed = true;

    if !crate::ast_visitor::run_clone_detector_with_cache(cache) {
        passed = false;
    }
    if !crate::api_drift::check_api_drift_with_cache(cache) {
        passed = false;
    }
    if !crate::error_contracts::check_error_contracts_with_cache(cache) {
        passed = false;
    }
    if !print_debt_items(crate::entropy_guard::check_entropy_with_cache(&[], cache)) {
        passed = false;
    }
    let member_refs: Vec<&str> = members.iter().map(String::as_str).collect();
    if !crate::policy_audit::run_policy_audit_with_caches(&member_refs, cache, manifest_cache) {
        passed = false;
    }
    if !crate::alloc_audit::run_alloc_audit_with_cache(members, cache) {
        passed = false;
    }
    if !run_traceability_with_cache(false, cache) {
        passed = false;
    }
    if !crate::maturity::check_maturity_with_cache(cache) {
        passed = false;
    }

    println!(
        "Single-pass AST batch finished ({} unique Rust files parsed).",
        cache.parse_calls()
    );
    passed
}

pub fn run_batch_ast_opt(no_ast_cache: bool) -> bool {
    let (workspace_root, members) = crate::manifest_cache::discover_workspace();
    let mut cache = crate::workspace_ast_cache(no_ast_cache);
    let math_violations = crate::doc_audit::math_contracts::audit_math_contracts_with_cache(
        &workspace_root,
        &members,
        &mut cache,
    );
    for v in &math_violations {
        eprintln!("[!] {v}");
    }
    let batch_ok = run_batch_ast_with_cache(&members, &mut cache);
    math_violations.is_empty() && batch_ok
}

pub fn run_batch_static_opt(args: &[String], no_ast_cache: bool) -> bool {
    let (flag_bypass, filtered) = crate::strip_no_ast_cache_flag(args);
    let mut cache = crate::workspace_ast_cache(no_ast_cache || flag_bypass);
    let mut manifest_cache = crate::manifest_cache::ManifestCache::new();
    run_batch_static_with_caches(&filtered, &mut cache, &mut manifest_cache)
}

pub(crate) fn run_batch_static_with_caches(
    args: &[String],
    cache: &mut AstCache,
    manifest_cache: &mut crate::manifest_cache::ManifestCache,
) -> bool {
    println!("=== Running Batched Static Verification Suite ===");
    let (root, members) = crate::manifest_cache::discover_workspace();
    let member_refs: Vec<&str> = members.iter().map(String::as_str).collect();
    let mut passed = true;

    println!("\n--- Static Gate 1: Cargo Profile Verification ---");
    passed &= crate::profile::check_profiles_with_cache(&member_refs, false, manifest_cache);

    println!("\n--- Static Gate 2: Architectural Decision Records ---");
    passed &= crate::records::verify_records(args);

    println!("\n--- Static Gate 3: File Length Constraints ---");
    let length_targets = crate::utils::default_file_length_targets(&members);
    passed &= print_debt_items(crate::utils::check_file_lengths_with_cache(
        &length_targets,
        cache,
    ));

    println!("\n--- Static Gate 4: CI Workflow Linting ---");
    passed &= ci_verification::workflow_linter::lint_workflows();

    println!("\n--- Static Gate 5: Crate Documentation Audit ---");
    passed &= crate::doc_audit::run_doc_audit_for_members_with_cache(&members, &[], cache);

    println!("\n--- Static Gate 6: Single-Pass AST Checks ---");
    passed &= run_batch_ast_with_caches(&members, cache, manifest_cache);

    println!("\n--- Static Gate 7: Declarative Trust & Quality Floors ---");
    passed &= crate::report::certificate::check_ast_floors_after_static_gates(&members, cache);

    println!("\n--- Static Gate 8: Workspace Tier DAG & Feature Isolation ---");
    passed &= crate::dag_gate::check_dag_in_dir(&root);

    println!("\n--- Static Gate 9: Tier 3 Domain Verification Coverage ---");
    passed &= crate::domain_coverage::check_domain_coverage_in_dir(&root);

    passed
}

fn git_cached_paths(extra_args: &[&str]) -> Vec<String> {
    let mut args = vec![
        "-c",
        "core.quotepath=false",
        "diff",
        "--cached",
        "--no-renames",
        "--name-only",
    ];
    args.extend_from_slice(extra_args);
    let Ok(output) = Command::new("git").args(&args).output() else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|l| l.trim().replace('\\', "/"))
        .filter(|l| !l.is_empty())
        .collect()
}

fn resolve_staged_paths(repo_dir: &Path, rel_paths: &[String]) -> Vec<String> {
    rel_paths
        .iter()
        .map(|p| {
            crate::manifest_cache::resolve_workspace_path_from(repo_dir, p)
                .to_string_lossy()
                .into_owned()
        })
        .collect()
}

fn run_staged_policy_and_md_fences(
    repo_dir: &Path,
    all_staged: &[String],
    existing_staged: &[String],
    workspace_members: &[String],
    escalate: bool,
    cache: &mut AstCache,
    manifest_cache: &mut crate::manifest_cache::ManifestCache,
) -> bool {
    let mut passed = true;
    let touched_members = if escalate {
        workspace_members.to_vec()
    } else {
        select_touched_policy_members_scoped(all_staged, workspace_members)
    };
    if !touched_members.is_empty() {
        let member_refs: Vec<&str> = touched_members.iter().map(String::as_str).collect();
        let resolved_existing = resolve_staged_paths(repo_dir, existing_staged);
        let policy_ok = if escalate {
            let wl = crate::manifest_cache::resolve_workspace_path_from(
                repo_dir,
                crate::whitelist::WHITELIST_FILE_NAME,
            );
            crate::policy_audit::run_policy_audit_in_dir_with_whitelist_and_caches(
                repo_dir,
                &member_refs,
                &wl,
                cache,
                manifest_cache,
            )
        } else {
            crate::policy_audit::staged_member::run_staged_policy_audit_with_caches(
                &member_refs,
                &resolved_existing,
                cache,
                manifest_cache,
            )
        };
        passed &= policy_ok;
    }

    if !escalate {
        let staged_md = resolve_staged_paths(
            repo_dir,
            &existing_staged
                .iter()
                .filter(|p| p.ends_with(".md"))
                .cloned()
                .collect::<Vec<_>>(),
        );
        if !staged_md.is_empty() && !crate::policy_audit::audit_staged_markdown_fences(&staged_md) {
            passed = false;
        }
    }
    passed
}

struct StagedGateInput<'a> {
    repo_dir: &'a Path,
    all_staged: &'a [String],
    existing_staged: &'a [String],
    workspace_members: &'a [String],
    escalate: bool,
    traceability_scoped: bool,
}

fn run_staged_ast_and_policy_gates(
    input: &StagedGateInput<'_>,
    cache: &mut AstCache,
    manifest_cache: &mut crate::manifest_cache::ManifestCache,
) -> bool {
    let mut passed = true;

    if !input.workspace_members.is_empty() {
        let resolved_existing = resolve_staged_paths(input.repo_dir, input.existing_staged);
        let clones_ok = if input.escalate {
            crate::ast_visitor::run_clone_detector_with_cache(cache)
        } else {
            crate::ast_visitor::run_clone_detector_for_files_with_cache(&resolved_existing, cache)
        };
        passed &= clones_ok;
        let trace_paths: Vec<String> = if input.traceability_scoped {
            input
                .all_staged
                .iter()
                .filter(|p| p.as_str() != whitelist_diff::TRACEABILITY_FILE_NAME)
                .cloned()
                .collect()
        } else {
            input.all_staged.to_vec()
        };
        let trace_ok =
            if crate::staged_traceability::requires_full_traceability(&trace_paths, input.escalate)
            {
                run_traceability_with_cache(false, cache)
            } else {
                crate::staged_traceability::run_staged_traceability_in_dir_with_cache(
                    input.repo_dir,
                    input.existing_staged,
                    input.workspace_members,
                    cache,
                )
            };
        passed &= trace_ok;
    }

    let resolved_entropy = resolve_staged_paths(input.repo_dir, input.existing_staged);
    let entropy_targets: &[String] = if input.escalate {
        &[]
    } else {
        &resolved_entropy
    };
    if ((input.escalate && !input.workspace_members.is_empty())
        || !input.existing_staged.is_empty())
        && !print_debt_items(crate::entropy_guard::check_entropy_in_dir_with_cache(
            input.repo_dir,
            entropy_targets,
            cache,
        ))
    {
        passed = false;
    }
    passed
        && run_staged_policy_and_md_fences(
            input.repo_dir,
            input.all_staged,
            input.existing_staged,
            input.workspace_members,
            input.escalate,
            cache,
            manifest_cache,
        )
}

fn run_staged_profile_and_length_gates(
    input: &StagedGateInput<'_>,
    touched_members: &[String],
    cache: &mut AstCache,
    manifest_cache: &mut crate::manifest_cache::ManifestCache,
) -> bool {
    let mut passed = true;
    let readme_staged = input.all_staged.iter().any(|p| p == "README.md");
    if !input.workspace_members.is_empty()
        && (input.escalate || !touched_members.is_empty() || readme_staged)
    {
        let profile_targets = if input.escalate {
            input.workspace_members
        } else {
            touched_members
        };
        let member_refs: Vec<&str> = profile_targets.iter().map(String::as_str).collect();
        if !crate::profile::check_profiles_in_dir_with_cache(
            input.repo_dir,
            &member_refs,
            false,
            manifest_cache,
        ) {
            passed = false;
        }
    }

    let raw_length_targets: Vec<String> = if input.escalate {
        crate::utils::default_file_length_targets(input.workspace_members)
    } else {
        input
            .existing_staged
            .iter()
            .filter(|p| crate::utils::is_file_length_tracked_path(p))
            .cloned()
            .collect()
    };
    let length_targets = resolve_staged_paths(input.repo_dir, &raw_length_targets);
    if !length_targets.is_empty() {
        let warn_at = if input.escalate {
            usize::MAX
        } else {
            crate::utils::FILE_LENGTH_WARN_LINES
        };
        let (violations, warnings) = crate::utils::check_file_lengths_with_warnings_and_cache(
            &length_targets,
            warn_at,
            cache,
        );
        for w in warnings {
            println!("{w}");
        }
        if !print_debt_items(violations) {
            passed = false;
        }
    }
    passed
}

fn check_staged_trust_and_floors(
    repo_dir: &Path,
    all_staged: &[String],
    workspace_members: &[String],
    run_full_cert: bool,
    cache: &mut AstCache,
) -> bool {
    let trust_path = repo_dir.join(crate::report::trust::TRUST_FILE_NAME);
    if repo_dir != Path::new(".") || workspace_members.is_empty() || !trust_path.is_file() {
        return true;
    }
    if run_full_cert {
        return crate::report::certificate::check_ast_certificate_parity_with_cache(
            workspace_members,
            cache,
        );
    }
    if all_staged.iter().any(|p| p.ends_with(".rs"))
        && let Err(errs) = crate::report::trust::load_trust_manifest(&trust_path)
    {
        for err in errs {
            eprintln!("[!] {err}");
        }
        return false;
    }
    true
}

pub(crate) fn run_batch_staged_for_paths_in_dir(
    repo_dir: &Path,
    all_staged: &[String],
    existing_staged: &[String],
    workspace_members: &[String],
    cache: &mut AstCache,
) -> bool {
    if all_staged.is_empty() {
        return true;
    }

    let mut passed = crate::records::verify_records_in_dir_opts(repo_dir, None, None, true);
    let scope = whitelist_diff::classify_staged_scope(repo_dir, all_staged, workspace_members);
    let mut mcache = crate::manifest_cache::ManifestCache::new();

    if !workspace_members.is_empty() && !crate::dag_gate::check_dag_in_dir(repo_dir) {
        passed = false;
    }
    let gate_input = StagedGateInput {
        repo_dir,
        all_staged,
        existing_staged,
        workspace_members,
        escalate: scope.escalate,
        traceability_scoped: scope.traceability_scoped,
    };
    if !run_staged_profile_and_length_gates(&gate_input, &scope.touched_members, cache, &mut mcache)
    {
        passed = false;
    }
    if !workspace_members.is_empty() {
        let doc_ok = if scope.escalate {
            crate::doc_audit::run_doc_audit_in_base(repo_dir, workspace_members, &[], cache)
        } else {
            crate::doc_audit::run_staged_doc_audit(
                repo_dir,
                &scope.touched_members,
                all_staged,
                existing_staged,
                workspace_members,
                cache,
            )
        };
        passed &= doc_ok;
    }
    if !run_staged_ast_and_policy_gates(&gate_input, cache, &mut mcache) {
        passed = false;
    }
    if !check_staged_trust_and_floors(
        repo_dir,
        all_staged,
        workspace_members,
        scope.escalate || scope.whitelist_full,
        cache,
    ) {
        passed = false;
    }
    if repo_dir == Path::new(".") {
        crate::utils::check_staged_duplicates();
    }
    passed
}

pub(crate) fn run_batch_staged_for_paths(
    all_staged: &[String],
    existing_staged: &[String],
    workspace_members: &[String],
    cache: &mut AstCache,
) -> bool {
    let root = crate::manifest_cache::workspace_root_dir();
    run_batch_staged_for_paths_in_dir(&root, all_staged, existing_staged, workspace_members, cache)
}

pub fn run_batch_staged_opt(no_ast_cache: bool) -> bool {
    let (_, members) = crate::manifest_cache::discover_workspace();
    let all_staged = git_cached_paths(&[]);
    let existing_staged: Vec<String> = git_cached_paths(&["--diff-filter=ACMRT"])
        .into_iter()
        .filter(|p| Path::new(p).is_file())
        .collect();
    let mut cache = crate::workspace_ast_cache(no_ast_cache);
    run_batch_staged_for_paths(&all_staged, &existing_staged, &members, &mut cache)
}

#[cfg(test)]
mod script_length_tests;
#[cfg(test)]
mod tests;
