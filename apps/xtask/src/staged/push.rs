use super::git::run_git_lines;
use super::graph::{expand_reverse_dependents, is_root_config_escalation, load_workspace_crates};
use super::{
    WorkspaceCrate, build_host_clippy_args, build_wasm_clippy_args, select_direct_touched_crates,
};
use crate::external_lints::{
    is_ci_biome_js_target, run_js_lint_in_dir, run_workflows_external_in_dir,
};
use crate::gates::{
    CARGO_DOC_ARGS, HOST_CLIPPY_ARGS, WASM_CLIPPY_ARGS, branch_records_base_sha_in_dir,
    run_cmd_in_dir_with_env, run_verification, run_verification_with_args,
    run_verification_with_env, workspace_root,
};
use std::collections::BTreeSet;
use std::io::{IsTerminal, Read};
use std::path::Path;
use std::process::{Command, exit};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PushRefUpdate {
    pub local_ref: String,
    pub local_oid: String,
    pub remote_ref: String,
    pub remote_oid: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PushLintPlan {
    pub full_workspace: bool,
    pub host_clippy_packages: Vec<String>,
    pub host_clippy_args: Option<Vec<String>>,
    pub wasm_clippy_args: Option<Vec<String>>,
    pub doctest_packages: Vec<String>,
    pub doctest_args: Option<Vec<String>>,
    pub rustdoc_args: Option<Vec<String>>,
    pub run_markdown_doctest_policy: bool,
    pub run_full_traceability: bool,
    pub run_js_lint: bool,
    pub run_workflows_external: bool,
}

fn build_doctest_args(packages: &[String]) -> Option<Vec<String>> {
    if packages.is_empty() {
        return None;
    }
    let mut args = vec!["test".to_string(), "--doc".to_string()];
    for pkg in packages {
        args.push("-p".to_string());
        args.push(pkg.clone());
    }
    args.push("--all-features".to_string());
    Some(args)
}

fn build_rustdoc_args(packages: &[String]) -> Option<Vec<String>> {
    if packages.is_empty() {
        return None;
    }
    let mut args = vec!["doc".to_string()];
    for pkg in packages {
        args.push("-p".to_string());
        args.push(pkg.clone());
    }
    args.push("--no-deps".to_string());
    args.push("--all-features".to_string());
    Some(args)
}

fn select_library_doctest_packages<'a>(
    crates: impl IntoIterator<Item = &'a WorkspaceCrate>,
) -> Vec<String> {
    crates
        .into_iter()
        .filter(|c| c.has_lib && !c.dir.starts_with("apps/"))
        .map(|c| c.package_name.clone())
        .collect()
}

fn is_zero_oid(oid: &str) -> bool {
    !oid.is_empty() && oid.chars().all(|c| c == '0')
}

pub(crate) fn parse_pre_push_stdin(input: &str) -> Vec<PushRefUpdate> {
    let mut updates = Vec::new();
    for line in input.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 4 {
            updates.push(PushRefUpdate {
                local_ref: parts[0].to_string(),
                local_oid: parts[1].to_string(),
                remote_ref: parts[2].to_string(),
                remote_oid: parts[3].to_string(),
            });
        }
    }
    updates
}

pub(super) fn git_lines_in(repo_root: &Path, args: &[&str]) -> Result<Vec<String>, String> {
    run_git_lines(repo_root, args)
}

fn git_commit_exists(repo_root: &Path, rev: &str) -> bool {
    let spec = format!("{rev}^{{commit}}");
    Command::new("git")
        .current_dir(repo_root)
        .args([
            "--no-optional-locks",
            "rev-parse",
            "--verify",
            "--quiet",
            &spec,
        ])
        .status()
        .is_ok_and(|s| s.success())
}

fn find_branch_base_for_commit(
    repo_root: &Path,
    commit_oid: &str,
) -> Result<Option<String>, String> {
    for candidate in ["@{upstream}", "origin/main", "main"] {
        if !git_commit_exists(repo_root, candidate) {
            continue;
        }
        let lines = git_lines_in(
            repo_root,
            &["--no-optional-locks", "merge-base", commit_oid, candidate],
        )?;
        if let Some(base) = lines.into_iter().next() {
            return Ok(Some(base));
        }
    }
    Ok(None)
}

fn collect_paths_for_hook_updates(
    repo_root: &Path,
    updates: &[PushRefUpdate],
) -> Result<Vec<String>, String> {
    let mut paths = BTreeSet::new();
    for upd in updates {
        if is_zero_oid(&upd.local_oid) {
            continue;
        }
        let base_oid =
            if !is_zero_oid(&upd.remote_oid) && git_commit_exists(repo_root, &upd.remote_oid) {
                Some(upd.remote_oid.clone())
            } else {
                find_branch_base_for_commit(repo_root, &upd.local_oid)?
            };
        let diff_args: Vec<String> = match base_oid {
            Some(base) => vec![
                "--no-optional-locks".into(),
                "-c".into(),
                "core.quotepath=false".into(),
                "diff".into(),
                "--name-only".into(),
                format!("{base}...{}", upd.local_oid),
            ],
            None => vec![
                "--no-optional-locks".into(),
                "-c".into(),
                "core.quotepath=false".into(),
                "diff-tree".into(),
                "--no-commit-id".into(),
                "--name-only".into(),
                "-r".into(),
                "--root".into(),
                upd.local_oid.clone(),
            ],
        };
        let arg_refs: Vec<&str> = diff_args.iter().map(String::as_str).collect();
        paths.extend(git_lines_in(repo_root, &arg_refs)?);
    }
    Ok(paths.into_iter().collect())
}

fn collect_paths_for_cli_push(repo_root: &Path) -> Result<Vec<String>, String> {
    let mut paths = BTreeSet::new();
    if let Some(base) = find_branch_base_for_commit(repo_root, "HEAD")? {
        let range = format!("{base}...HEAD");
        paths.extend(git_lines_in(
            repo_root,
            &[
                "--no-optional-locks",
                "-c",
                "core.quotepath=false",
                "diff",
                "--name-only",
                &range,
            ],
        )?);
    }
    paths.extend(git_lines_in(
        repo_root,
        &[
            "--no-optional-locks",
            "-c",
            "core.quotepath=false",
            "diff",
            "--cached",
            "--name-only",
        ],
    )?);
    paths.extend(git_lines_in(
        repo_root,
        &[
            "--no-optional-locks",
            "-c",
            "core.quotepath=false",
            "diff",
            "--name-only",
        ],
    )?);
    Ok(paths.into_iter().collect())
}

pub(crate) fn build_push_plan(changed_paths: &[String], crates: &[WorkspaceCrate]) -> PushLintPlan {
    let full_workspace = changed_paths.iter().any(|p| is_root_config_escalation(p));
    if full_workspace {
        let doctest_packages = select_library_doctest_packages(crates.iter());
        let doctest_args = build_doctest_args(&doctest_packages);
        return PushLintPlan {
            full_workspace: true,
            host_clippy_packages: crates.iter().map(|c| c.package_name.clone()).collect(),
            host_clippy_args: Some(HOST_CLIPPY_ARGS.iter().map(|s| (*s).to_string()).collect()),
            wasm_clippy_args: Some(WASM_CLIPPY_ARGS.iter().map(|s| (*s).to_string()).collect()),
            doctest_packages,
            doctest_args,
            rustdoc_args: Some(CARGO_DOC_ARGS.iter().map(|s| (*s).to_string()).collect()),
            run_markdown_doctest_policy: true,
            run_full_traceability: true,
            run_js_lint: true,
            run_workflows_external: true,
        };
    }

    let direct_crates = select_direct_touched_crates(changed_paths, crates);
    let doctest_packages = select_library_doctest_packages(direct_crates.iter().copied());
    let doctest_args = build_doctest_args(&doctest_packages);
    let affected_crates = expand_reverse_dependents(&direct_crates, crates);
    let host_clippy_packages: Vec<String> = affected_crates
        .iter()
        .map(|c| c.package_name.clone())
        .collect();
    let host_clippy_args = build_host_clippy_args(&host_clippy_packages);
    let rustdoc_args = build_rustdoc_args(&host_clippy_packages);
    let touched_web: Vec<&WorkspaceCrate> =
        affected_crates.into_iter().filter(|c| c.is_web).collect();
    let run_markdown_doctest_policy = changed_paths.iter().any(|p| p.ends_with(".md"));
    let run_js_lint = changed_paths
        .iter()
        .any(|p| is_ci_biome_js_target(p) || p == "biome.json" || p == "scripts/ci/lint_js.sh");
    let run_workflows_external = changed_paths
        .iter()
        .any(|p| p.starts_with(".github/") || p == "scripts/ci/lint_workflows_external.sh");

    PushLintPlan {
        full_workspace: false,
        host_clippy_packages,
        host_clippy_args,
        wasm_clippy_args: build_wasm_clippy_args(&touched_web),
        doctest_packages,
        doctest_args,
        rustdoc_args,
        run_markdown_doctest_policy,
        run_full_traceability: true,
        run_js_lint,
        run_workflows_external,
    }
}

fn read_hook_updates() -> Vec<PushRefUpdate> {
    if let Ok(raw) = std::env::var("PRE_PUSH_REFS") {
        return parse_pre_push_stdin(&raw);
    }
    let stdin = std::io::stdin();
    if stdin.is_terminal() {
        return Vec::new();
    }
    let mut buf = String::new();
    let _ = stdin.lock().read_to_string(&mut buf);
    parse_pre_push_stdin(&buf)
}

fn run_optional_cargo_step_with_env(
    banner: &str,
    args: Option<&[String]>,
    repo_root: &Path,
    envs: &[(&str, &str)],
) {
    if let Some(cmd_args) = args {
        println!("\n--- {banner} ---");
        let refs: Vec<&str> = cmd_args.iter().map(String::as_str).collect();
        run_cmd_in_dir_with_env("cargo", &refs, repo_root, envs);
    }
}

fn run_optional_cargo_step(banner: &str, args: Option<&[String]>, repo_root: &Path) {
    run_optional_cargo_step_with_env(banner, args, repo_root, &[]);
}

fn run_push_cargo_gates(plan: &PushLintPlan, repo_root: &Path) {
    run_optional_cargo_step(
        "Pre-Push Reverse-Dependent Clippy Lints (Host)",
        plan.host_clippy_args.as_deref(),
        repo_root,
    );
    run_optional_cargo_step(
        "Pre-Push Reverse-Dependent Clippy Lints (WebAssembly)",
        plan.wasm_clippy_args.as_deref(),
        repo_root,
    );
    run_optional_cargo_step_with_env(
        "Pre-Push Scoped Rustdoc Verification",
        plan.rustdoc_args.as_deref(),
        repo_root,
        &[("RUSTDOCFLAGS", "-D warnings")],
    );
    run_optional_cargo_step(
        "Pre-Push Scoped Library Doctests",
        plan.doctest_args.as_deref(),
        repo_root,
    );
}

fn run_full_traceability_gates(repo_root: &Path) {
    println!("\n--- Pre-Push Architectural Decision Records Verification ---");
    let raw_base = std::env::var("BASE_SHA").ok();
    if let Some(base_sha) = branch_records_base_sha_in_dir(repo_root, raw_base.as_deref()) {
        run_verification_with_env(
            "verify-records",
            &[],
            &[("BASE_SHA", base_sha.as_str()), ("HEAD_SHA", "HEAD")],
        );
    } else {
        run_verification("verify-records");
    }

    println!("\n--- Pre-Push Full Workspace Traceability Verification ---");
    run_verification("traceability");

    println!("\n--- Pre-Push Declarative Trust & Quality Floors Verification ---");
    run_verification("check-certificate");
}

fn run_push_external_lints(plan: &PushLintPlan, repo_root: &Path) {
    if plan.run_js_lint {
        println!("\n--- Pre-Push Browser & Contract JavaScript Linting (biome) ---");
        run_js_lint_in_dir(repo_root);
    }
    if plan.run_workflows_external {
        println!("\n--- Pre-Push External CI Workflow Linting (actionlint & zizmor) ---");
        run_workflows_external_in_dir(repo_root);
    }
}

pub fn lint_push(args: &[String]) {
    println!("=== Running Offline Pre-Push Verification Suite ===");
    let repo_root = workspace_root();
    let hook_mode = args.iter().any(|a| a == "--hook");

    let changed_paths = if hook_mode {
        let updates = read_hook_updates();
        let non_deleted: Vec<_> = updates
            .iter()
            .filter(|u| !is_zero_oid(&u.local_oid))
            .collect();
        if non_deleted.is_empty() {
            println!("No pushed branch updates detected; skipping lint-push.");
            return;
        }
        collect_paths_for_hook_updates(&repo_root, &updates)
    } else {
        collect_paths_for_cli_push(&repo_root)
    }
    .unwrap_or_else(|err| {
        eprintln!("Failed to determine pushed Git changes: {err}");
        exit(1);
    });

    let crates = load_workspace_crates(&repo_root);
    let plan = build_push_plan(&changed_paths, &crates);
    run_push_external_lints(&plan, &repo_root);
    run_push_cargo_gates(&plan, &repo_root);

    if plan.run_markdown_doctest_policy {
        println!("\n--- Pre-Push Workspace Markdown Doctest Policy Audit ---");
        let md_dir = crates
            .iter()
            .find(|c| c.package_name == "markdown_tests")
            .map(|c| c.dir.as_str())
            .unwrap_or("crates/04_bindings/markdown_tests");
        run_verification_with_args("test-policy-audit", &[md_dir]);
    }

    if plan.run_full_traceability {
        run_full_traceability_gates(&repo_root);
    }

    println!("\n=== Pre-Push Verification Passed Successfully ===");
}
