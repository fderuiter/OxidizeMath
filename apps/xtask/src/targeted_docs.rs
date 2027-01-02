//! Dynamic discovery and targeted rustdoc/doctest verification for docs-only PRs.

use crate::gates::{resolve_workspace_root, run_cmd_in_dir_with_env, run_cmd_in_path};
use crate::markdown_links::{collect_rs_files, extract_rs_doc_include_paths};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path};
use std::process::exit;

/// Package name for the generated Markdown doctest harness crate.
pub(crate) const MARKDOWN_TESTS_PACKAGE: &str = "markdown_tests";

/// Lexically resolves `include_path` relative to `source_dir` inside `workspace_root`
/// and returns `true` when the resolved workspace-relative path starts with `docs/`.
fn resolves_under_docs(workspace_root: &Path, source_dir: &Path, include_path: &str) -> bool {
    let Ok(rel_dir) = source_dir.strip_prefix(workspace_root) else {
        return false;
    };
    let normalized_inc = include_path.replace('\\', "/");
    let joined = rel_dir.join(normalized_inc);
    let mut stack: Vec<String> = Vec::new();
    for component in joined.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if stack.pop().is_none() {
                    return false;
                }
            }
            Component::Normal(seg) => stack.push(seg.to_string_lossy().into_owned()),
            Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    stack.first().is_some_and(|first| first == "docs")
}

fn crate_embeds_docs_file(workspace_root: &Path, member_dir: &Path) -> Result<bool, String> {
    let src_dir = member_dir.join("src");
    if !src_dir.is_dir() {
        return Ok(false);
    }
    let mut rs_files = Vec::new();
    collect_rs_files(&src_dir, &mut rs_files);
    rs_files.sort();
    for rs_file in rs_files {
        let content = fs::read_to_string(&rs_file)
            .map_err(|e| format!("Failed to read {}: {e}", rs_file.display()))?;
        let parent = rs_file.parent().unwrap_or(&src_dir);
        for inc in extract_rs_doc_include_paths(&content) {
            if resolves_under_docs(workspace_root, parent, &inc) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Dynamically discovers every workspace crate (excluding `markdown_tests`) whose `src/`
/// embeds at least one `docs/` file via `#[doc = include_str!(...)]` or `#![doc = include_str!(...)]`.
pub(crate) fn discover_docs_embedding_crates(workspace_root: &Path) -> Result<Vec<String>, String> {
    let root_manifest = workspace_root.join("Cargo.toml");
    let root_toml = fs::read_to_string(&root_manifest)
        .map_err(|e| format!("Failed to read {}: {e}", root_manifest.display()))?;
    let members = workspace_manifest::parse_workspace_members_std(&root_toml)
        .map_err(|e| format!("Failed to parse workspace members: {e}"))?;

    let mut discovered = BTreeSet::new();
    for member in members {
        let member_dir = workspace_root.join(&member);
        let manifest_path = member_dir.join("Cargo.toml");
        let manifest_src = fs::read_to_string(&manifest_path)
            .map_err(|e| format!("Failed to read {}: {e}", manifest_path.display()))?;
        let Some(package_name) = workspace_manifest::parse_package_name_std(&manifest_src) else {
            return Err(format!(
                "Missing [package].name in {}",
                manifest_path.display()
            ));
        };
        if package_name == MARKDOWN_TESTS_PACKAGE {
            continue;
        }
        if crate_embeds_docs_file(workspace_root, &member_dir)? {
            discovered.insert(package_name);
        }
    }
    Ok(discovered.into_iter().collect())
}

/// Builds the `cargo doc` argument list for discovered snippet-embedding crates and `markdown_tests`.
pub(crate) fn build_targeted_doc_args(crates: &[String]) -> Vec<String> {
    let mut args = vec![
        "doc".to_string(),
        "--no-deps".to_string(),
        "--all-features".to_string(),
    ];
    for pkg in crates {
        args.push("-p".to_string());
        args.push(pkg.clone());
    }
    args.push("-p".to_string());
    args.push(MARKDOWN_TESTS_PACKAGE.to_string());
    args
}

/// Builds the `cargo test --doc` argument list for discovered snippet-embedding crates.
pub(crate) fn build_targeted_doctest_args(crates: &[String]) -> Vec<String> {
    let mut args = vec![
        "test".to_string(),
        "--doc".to_string(),
        "--all-features".to_string(),
    ];
    for pkg in crates {
        args.push("-p".to_string());
        args.push(pkg.clone());
    }
    args
}

/// Discovers all workspace crates embedding `docs/` files via `#[doc = include_str!(...)]`
/// and runs `-D warnings` rustdoc plus doctests for those crates and `markdown_tests`.
pub fn check_targeted_docs() {
    println!("=== Check Targeted Docs & Doctests (Docs-Only Gate) ===");
    let ws_root = resolve_workspace_root();
    let discovered = discover_docs_embedding_crates(&ws_root).unwrap_or_else(|err| {
        eprintln!("Error: {err}");
        exit(1);
    });
    println!(
        "Discovered {} crate(s) embedding docs/ via #[doc = include_str!(...)]: {}",
        discovered.len(),
        discovered.join(", ")
    );

    println!("\n--- Step 1: Rustdoc (-D warnings) for Targeted Crates & markdown_tests ---");
    let doc_args = build_targeted_doc_args(&discovered);
    let doc_arg_refs: Vec<&str> = doc_args.iter().map(String::as_str).collect();
    run_cmd_in_dir_with_env(
        "cargo",
        &doc_arg_refs,
        &ws_root,
        &[("RUSTDOCFLAGS", "-D warnings")],
    );

    if !discovered.is_empty() {
        println!("\n--- Step 2: Doctests for Snippet-Embedding Crates ---");
        let doctest_args = build_targeted_doctest_args(&discovered);
        let doctest_arg_refs: Vec<&str> = doctest_args.iter().map(String::as_str).collect();
        run_cmd_in_path("cargo", &doctest_arg_refs, &ws_root);
    }

    println!("\n--- Step 3: Markdown Doctests (markdown_tests) ---");
    run_cmd_in_path(
        "cargo",
        &["test", "--doc", "-p", MARKDOWN_TESTS_PACKAGE],
        &ws_root,
    );

    println!("\n=== All Targeted Docs & Doctests Passed ===");
}

#[cfg(test)]
#[path = "targeted_docs_tests.rs"]
mod tests;
