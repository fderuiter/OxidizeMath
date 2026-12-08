mod whitelist_diff;

#[cfg(test)]
pub(crate) use whitelist_diff::select_touched_policy_members;
pub(crate) use whitelist_diff::{
    is_root_escalation_path, print_debt_items, select_touched_members,
    select_touched_policy_members_scoped,
};
pub use whitelist_diff::{run_traceability_in_process, run_traceability_with_cache};

use oxidize_traceability::traceability::AstCache;
use std::path::Path;
use std::process::Command;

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
    let member_refs: Vec<&str> = members.iter().map(String::as_str).collect();
    let mut passed = true;
    passed &= crate::ast_visitor::run_clone_detector_with_cache(cache);
    passed &= crate::api_drift::check_api_drift_with_cache(cache);
    passed &= crate::error_contracts::check_error_contracts_with_cache(cache);
    passed &= run_traceability_with_cache(false, cache);
    passed &= crate::maturity::check_maturity_with_cache(cache);
    passed &= print_debt_items(crate::entropy_guard::check_entropy_with_cache(&[], cache));
    passed &=
        crate::policy_audit::run_policy_audit_with_caches(&member_refs, cache, manifest_cache);
    passed &= crate::alloc_audit::run_alloc_audit_with_cache(members, cache);
    println!(
        "Single-pass AST batch finished ({} unique Rust files parsed).",
        cache.parse_calls()
    );
    passed
}

pub fn run_batch_ast() -> bool {
    let (workspace_root, members) = crate::manifest_cache::discover_workspace();
    let mut cache = AstCache::new();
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

pub fn run_batch_static(args: &[String]) -> bool {
    let mut cache = AstCache::new();
    let mut manifest_cache = crate::manifest_cache::ManifestCache::new();
    run_batch_static_with_caches(args, &mut cache, &mut manifest_cache)
}

pub(crate) fn run_batch_static_with_caches(
    args: &[String],
    cache: &mut AstCache,
    manifest_cache: &mut crate::manifest_cache::ManifestCache,
) -> bool {
    println!("=== Running Batched Static Verification Suite ===");
    let (workspace_root, members) = crate::manifest_cache::discover_workspace();
    let member_refs: Vec<&str> = members.iter().map(String::as_str).collect();
    let mut passed = true;

    println!("\n--- Static Gate 1: Cargo Profile Verification ---");
    if !crate::profile::check_profiles_in_dir_with_cache(
        &workspace_root,
        &member_refs,
        false,
        manifest_cache,
    ) {
        passed = false;
    }

    println!("\n--- Static Gate 2: Architectural Decision Records ---");
    if !crate::records::verify_records_in_dir_opts(
        &workspace_root,
        args.first().map(String::as_str),
        args.get(1).map(String::as_str),
        false,
    ) {
        passed = false;
    }

    println!("\n--- Static Gate 3: File Length Constraints ---");
    let resolved_members: Vec<String> = members
        .iter()
        .map(|m| crate::whitelist::lossy_slash_path(&workspace_root.join(m)))
        .collect();
    if !print_debt_items(crate::utils::check_file_lengths(&resolved_members)) {
        passed = false;
    }

    println!("\n--- Static Gate 4: CI Workflow Linting ---");
    if !crate::workflow_linter::lint_workflows() {
        passed = false;
    }

    println!("\n--- Static Gate 5: Crate Documentation Audit ---");
    if !crate::doc_audit::run_doc_audit_in_base(&workspace_root, &members, &[], cache) {
        passed = false;
    }

    println!("\n--- Static Gate 6: Single-Pass AST Checks ---");
    if !run_batch_ast_with_caches(&members, cache, manifest_cache) {
        passed = false;
    }

    println!("\n--- Static Gate 7: Declarative Trust & Quality Floors ---");
    if !crate::report::certificate::check_ast_floors_after_static_gates(&members, cache) {
        passed = false;
    }

    println!("\n--- Static Gate 8: Workspace Tier DAG & Feature Isolation ---");
    if !crate::dag_gate::check_dag_in_dir(&workspace_root) {
        passed = false;
    }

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
        let policy_ok = if escalate {
            crate::policy_audit::run_policy_audit_in_dir_with_caches(
                repo_dir,
                &member_refs,
                cache,
                manifest_cache,
            )
        } else {
            let resolved_members: Vec<String> = touched_members
                .iter()
                .map(|m| crate::whitelist::lossy_slash_path(&repo_dir.join(m)))
                .collect();
            let resolved_refs: Vec<&str> = resolved_members.iter().map(String::as_str).collect();
            let resolved_staged: Vec<String> = existing_staged
                .iter()
                .map(|p| crate::whitelist::lossy_slash_path(&repo_dir.join(p)))
                .collect();
            crate::policy_audit::staged_member::run_staged_policy_audit_with_caches(
                &resolved_refs,
                &resolved_staged,
                cache,
                manifest_cache,
            )
        };
        if !policy_ok {
            passed = false;
        }
    }

    if !escalate {
        let staged_md: Vec<String> = existing_staged
            .iter()
            .filter(|p| p.ends_with(".md"))
            .cloned()
            .collect();
        if !staged_md.is_empty()
            && !crate::policy_audit::audit_staged_markdown_fences_in_dir(repo_dir, &staged_md)
        {
            passed = false;
        }
    }
    passed
}

fn run_staged_ast_and_policy_gates(
    repo_dir: &Path,
    all_staged: &[String],
    existing_staged: &[String],
    workspace_members: &[String],
    escalate: bool,
    cache: &mut AstCache,
    manifest_cache: &mut crate::manifest_cache::ManifestCache,
) -> bool {
    let mut passed = true;

    if !workspace_members.is_empty() {
        let resolved_staged: Vec<String> = existing_staged
            .iter()
            .map(|p| crate::whitelist::lossy_slash_path(&repo_dir.join(p)))
            .collect();
        let clones_ok = if escalate {
            crate::ast_visitor::run_clone_detector_with_cache(cache)
        } else {
            crate::ast_visitor::run_clone_detector_for_files_with_cache(&resolved_staged, cache)
        };
        if !clones_ok {
            passed = false;
        }
        let trace_ok =
            if crate::staged_traceability::requires_full_traceability(all_staged, escalate) {
                run_traceability_with_cache(false, cache)
            } else {
                crate::staged_traceability::run_staged_traceability_in_dir_with_cache(
                    repo_dir,
                    existing_staged,
                    workspace_members,
                    cache,
                )
            };
        if !trace_ok {
            passed = false;
        }
    }

    let entropy_targets: &[String] = if escalate { &[] } else { existing_staged };
    if ((escalate && !workspace_members.is_empty()) || !existing_staged.is_empty())
        && !print_debt_items(crate::entropy_guard::check_entropy_in_dir_with_cache(
            repo_dir,
            entropy_targets,
            cache,
        ))
    {
        passed = false;
    }

    if !run_staged_policy_and_md_fences(
        repo_dir,
        all_staged,
        existing_staged,
        workspace_members,
        escalate,
        cache,
        manifest_cache,
    ) {
        passed = false;
    }

    passed
}

fn run_staged_profile_and_length_gates(
    repo_dir: &Path,
    all_staged: &[String],
    existing_staged: &[String],
    workspace_members: &[String],
    touched_members: &[String],
    escalate: bool,
    manifest_cache: &mut crate::manifest_cache::ManifestCache,
) -> bool {
    let mut passed = true;
    let readme_staged = all_staged.iter().any(|p| p == "README.md");
    if !workspace_members.is_empty() && (escalate || !touched_members.is_empty() || readme_staged) {
        let profile_targets = if escalate {
            workspace_members
        } else {
            touched_members
        };
        let member_refs: Vec<&str> = profile_targets.iter().map(String::as_str).collect();
        if !crate::profile::check_profiles_in_dir_with_cache(
            repo_dir,
            &member_refs,
            false,
            manifest_cache,
        ) {
            passed = false;
        }
    }

    let length_targets: Vec<String> = if escalate {
        workspace_members
            .iter()
            .map(|p| crate::whitelist::lossy_slash_path(&repo_dir.join(p)))
            .collect()
    } else {
        existing_staged
            .iter()
            .filter(|p| {
                p.ends_with(".rs")
                    || p.ends_with(".js")
                    || p.ends_with(".html")
                    || p.ends_with(".css")
            })
            .map(|p| crate::whitelist::lossy_slash_path(&repo_dir.join(p)))
            .collect()
    };
    if !length_targets.is_empty() {
        let warn_at = if escalate {
            usize::MAX
        } else {
            crate::utils::FILE_LENGTH_WARN_LINES
        };
        let (violations, warnings) =
            crate::utils::check_file_lengths_with_warnings(&length_targets, warn_at);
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

fn compute_staged_scope(
    repo_dir: &Path,
    all_staged: &[String],
    workspace_members: &[String],
) -> (bool, bool, Vec<String>) {
    let whitelist_staged = all_staged
        .iter()
        .any(|p| p == crate::whitelist::WHITELIST_FILE_NAME);
    let whitelist_debt_only =
        whitelist_staged && whitelist_diff::is_staged_whitelist_debt_only(repo_dir);
    let escalate = all_staged.iter().any(|p| {
        !(p == crate::whitelist::WHITELIST_FILE_NAME && whitelist_debt_only)
            && is_root_escalation_path(p)
    });
    let touched = if escalate {
        workspace_members.to_vec()
    } else {
        let non_wl: Vec<String> = all_staged
            .iter()
            .filter(|p| p.as_str() != crate::whitelist::WHITELIST_FILE_NAME)
            .cloned()
            .collect();
        select_touched_members(&non_wl, workspace_members)
    };
    (whitelist_staged, escalate, touched)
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
    let (whitelist_staged, escalate, touched) =
        compute_staged_scope(repo_dir, all_staged, workspace_members);
    let mut mcache = crate::manifest_cache::ManifestCache::new();

    if !workspace_members.is_empty() && !crate::dag_gate::check_dag_in_dir(repo_dir) {
        passed = false;
    }
    if !run_staged_profile_and_length_gates(
        repo_dir,
        all_staged,
        existing_staged,
        workspace_members,
        &touched,
        escalate,
        &mut mcache,
    ) {
        passed = false;
    }
    if !workspace_members.is_empty() {
        passed &= if escalate {
            crate::doc_audit::run_doc_audit_in_base(repo_dir, workspace_members, &[], cache)
        } else {
            crate::doc_audit::run_staged_doc_audit(
                repo_dir,
                &touched,
                all_staged,
                existing_staged,
                workspace_members,
                cache,
            )
        };
    }
    passed &= run_staged_ast_and_policy_gates(
        repo_dir,
        all_staged,
        existing_staged,
        workspace_members,
        escalate,
        cache,
        &mut mcache,
    );
    passed &= check_staged_trust_and_floors(
        repo_dir,
        all_staged,
        workspace_members,
        escalate || whitelist_staged,
        cache,
    );
    if repo_dir == Path::new(".") {
        crate::utils::check_staged_duplicates();
    }
    passed
}

pub fn run_batch_staged() -> bool {
    let (workspace_root, members) = crate::manifest_cache::discover_workspace();
    let all_staged = git_cached_paths(&[]);
    let existing_staged: Vec<String> = git_cached_paths(&["--diff-filter=ACMRT"])
        .into_iter()
        .filter(|p| workspace_root.join(p).is_file())
        .collect();
    let mut cache = AstCache::new();
    run_batch_staged_for_paths_in_dir(
        &workspace_root,
        &all_staged,
        &existing_staged,
        &members,
        &mut cache,
    )
}

#[cfg(test)]
mod tests;
