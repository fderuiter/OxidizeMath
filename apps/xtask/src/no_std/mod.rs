//! Dynamic `#![no_std]` crate discovery, isolated feature-leg auditing, bare-metal
//! allocator-free binary probing, and unification-safe batched verification.

mod discover;
mod graph;
mod probe;
mod runner;

use discover::{BARE_METAL_TARGET, NoStdCrateSpec, discover_no_std_crates};
pub use runner::{CheckNoStdOptions, DocScope};

use crate::gates::resolve_workspace_root;
use std::process::exit;

/// Parses CLI arguments for `xtask check-no-std`.
pub fn parse_check_no_std_args(args: &[String]) -> Result<CheckNoStdOptions, String> {
    let mut opts = CheckNoStdOptions::default();
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "-p" | "--package" => {
                let Some(pkg) = args.get(idx + 1) else {
                    return Err(format!("Missing package name after `{}`", args[idx]));
                };
                opts.package_filters.push(pkg.clone());
                idx += 2;
            }
            "--skip-std-default-docs" => {
                opts.skip_std_default_docs = true;
                opts.doc_scope = DocScope::NoDefaultBoundaryOnly;
                idx += 1;
            }
            "--minimal-docs" => {
                opts.doc_scope = DocScope::NoDefaultBoundaryOnly;
                idx += 1;
            }
            other => {
                return Err(format!(
                    "Unknown check-no-std flag `{other}` (expected `-p <pkg>`, `--package <pkg>`, `--skip-std-default-docs`, or `--minimal-docs`)"
                ));
            }
        }
    }
    Ok(opts)
}

fn select_crates<'a>(
    discovered: &'a [NoStdCrateSpec],
    filters: &[String],
) -> Result<Vec<&'a NoStdCrateSpec>, String> {
    if filters.is_empty() {
        return Ok(discovered.iter().collect());
    }
    for wanted in filters {
        if !discovered.iter().any(|c| &c.package_name == wanted) {
            return Err(format!(
                "Package `{wanted}` is not a discovered #![no_std] crate"
            ));
        }
    }
    Ok(discovered
        .iter()
        .filter(|c| filters.contains(&c.package_name))
        .collect())
}

/// Discovers all `#![no_std]` workspace crates and verifies feature-graph isolation,
/// bare-metal `thumbv7em-none-eabihf` compilation + allocator-free probing, rustdoc,
/// and unification-safe batched host tests.
pub fn check_no_std(args: &[String]) {
    println!("=== Check #![no_std] Crates & Bare-Metal Target ({BARE_METAL_TARGET}) ===");
    let opts = parse_check_no_std_args(args).unwrap_or_else(|err| {
        eprintln!("Error: {err}");
        exit(1);
    });
    let ws_root = resolve_workspace_root();
    let discovered = discover_no_std_crates(&ws_root).unwrap_or_else(|err| {
        eprintln!("Error: {err}");
        exit(1);
    });
    if discovered.is_empty() {
        eprintln!("Error: No #![no_std] crates discovered in workspace");
        exit(1);
    }
    let selected = select_crates(&discovered, &opts.package_filters).unwrap_or_else(|err| {
        eprintln!("Error: {err}");
        exit(1);
    });

    let names: Vec<&str> = selected.iter().map(|c| c.package_name.as_str()).collect();
    println!(
        "Discovered {} #![no_std] crate(s): {}",
        selected.len(),
        names.join(", ")
    );
    if let Err(err) = runner::run_all_checks(&ws_root, &selected, opts.effective_doc_scope()) {
        eprintln!("Error: {err}");
        exit(1);
    }
    println!("\n=== All #![no_std] & Bare-Metal Checks Passed ===");
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod synthetic_tests;
