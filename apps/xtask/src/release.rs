mod updaters;

use crate::gates::workspace_root;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::exit;
use updaters::{
    update_json_version, update_member_release_path_deps, update_r_description_version,
    update_readme_pins, update_toml_section_version, validate_release_version,
};
use workspace_manifest::{
    ReleaseRole, discover_workspace_packages_std, parse_workspace_members_std,
};

struct CliOptions {
    version: String,
    check: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct PlannedWrite {
    pub(crate) rel_path: String,
    pub(crate) abs_path: PathBuf,
    pub(crate) next_content: String,
    pub(crate) changed: bool,
}

fn print_usage() {
    println!("Usage: xtask prepare-release --version <X.Y.Z> [--check]");
    println!("  --version <X.Y.Z>  Target SemVer release version (without leading 'v')");
    println!("  --check            Dry-run parity check; exits nonzero if any file differs");
}

fn parse_args(args: &[String]) -> Result<CliOptions, String> {
    let mut version: Option<String> = None;
    let mut check = false;
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "-h" | "--help" => {
                print_usage();
                exit(0);
            }
            "--check" => check = true,
            "--version" if idx + 1 < args.len() => {
                version = Some(args[idx + 1].clone());
                idx += 1;
            }
            arg if arg.starts_with("--version=") => {
                version = Some(arg["--version=".len()..].to_string());
            }
            other => {
                return Err(format!(
                    "Unknown argument '{other}' for prepare-release (expected --version <X.Y.Z> [--check])"
                ));
            }
        }
        idx += 1;
    }
    let ver = version.ok_or_else(|| {
        "Missing required --version <X.Y.Z> argument for prepare-release".to_string()
    })?;
    validate_release_version(&ver)?;
    Ok(CliOptions {
        version: ver,
        check,
    })
}

fn push_planned(
    plans: &mut Vec<PlannedWrite>,
    root: &Path,
    rel_path: &str,
    transform: impl FnOnce(&str) -> Result<String, String>,
) -> Result<(), String> {
    let abs_path = root.join(rel_path);
    let current =
        fs::read_to_string(&abs_path).map_err(|e| format!("Failed to read {rel_path}: {e}"))?;
    let next_content = transform(&current)?;
    let changed = next_content != current;
    plans.push(PlannedWrite {
        rel_path: rel_path.to_string(),
        abs_path,
        next_content,
        changed,
    });
    Ok(())
}

fn collect_release_crate_names(root: &Path) -> BTreeSet<String> {
    discover_workspace_packages_std(root)
        .unwrap_or_default()
        .into_iter()
        .filter(|pkg| pkg.metadata.release_role == Some(ReleaseRole::Release))
        .map(|pkg| pkg.package_name)
        .collect()
}

fn plan_member_manifest_updates(
    root: &Path,
    new_version: &str,
    plans: &mut Vec<PlannedWrite>,
) -> Result<(), String> {
    let release_names = collect_release_crate_names(root);
    if release_names.is_empty() {
        return Ok(());
    }
    let root_cargo = fs::read_to_string(root.join("Cargo.toml"))
        .map_err(|e| format!("Failed to read Cargo.toml: {e}"))?;
    let members = parse_workspace_members_std(&root_cargo).unwrap_or_default();
    for member in members {
        let rel = format!("{member}/Cargo.toml");
        let abs = root.join(&rel);
        if !abs.is_file() {
            continue;
        }
        let current = fs::read_to_string(&abs).map_err(|e| format!("Failed to read {rel}: {e}"))?;
        let next = update_member_release_path_deps(&current, &release_names, new_version);
        if next != current {
            plans.push(PlannedWrite {
                rel_path: rel,
                abs_path: abs,
                next_content: next,
                changed: true,
            });
        }
    }
    Ok(())
}

fn plan_polyglot_updates(
    root: &Path,
    new_version: &str,
    plans: &mut Vec<PlannedWrite>,
) -> Result<(), String> {
    push_planned(
        plans,
        root,
        "crates/04_bindings/oxidize_wasm/package.json",
        |raw| {
            update_json_version(
                raw,
                new_version,
                "crates/04_bindings/oxidize_wasm/package.json",
            )
        },
    )?;
    push_planned(
        plans,
        root,
        "crates/04_bindings/oxidize_py/pyproject.toml",
        |raw| {
            update_toml_section_version(
                raw,
                Some("[project]"),
                new_version,
                "crates/04_bindings/oxidize_py/pyproject.toml",
            )
        },
    )?;
    if root
        .join("bindings/julia/OxidizeMath.jl/Project.toml")
        .is_file()
    {
        push_planned(
            plans,
            root,
            "bindings/julia/OxidizeMath.jl/Project.toml",
            |raw| {
                update_toml_section_version(
                    raw,
                    None,
                    new_version,
                    "bindings/julia/OxidizeMath.jl/Project.toml",
                )
            },
        )?;
    }
    push_planned(plans, root, "bindings/r/oxidizemath/DESCRIPTION", |raw| {
        update_r_description_version(raw, new_version, "bindings/r/oxidizemath/DESCRIPTION")
    })
}

pub(crate) fn plan_release_updates(
    root: &Path,
    new_version: &str,
) -> Result<Vec<PlannedWrite>, String> {
    validate_release_version(new_version)?;
    let mut plans = Vec::new();
    push_planned(&mut plans, root, "Cargo.toml", |raw| {
        update_toml_section_version(raw, Some("[workspace.package]"), new_version, "Cargo.toml")
    })?;
    plan_polyglot_updates(root, new_version, &mut plans)?;
    push_planned(&mut plans, root, "README.md", |raw| {
        update_readme_pins(raw, new_version, true, "README.md")
    })?;
    push_planned(
        &mut plans,
        root,
        "crates/04_bindings/oxidizemath/README.md",
        |raw| {
            update_readme_pins(
                raw,
                new_version,
                false,
                "crates/04_bindings/oxidizemath/README.md",
            )
        },
    )?;
    plan_member_manifest_updates(root, new_version, &mut plans)?;
    Ok(plans)
}

pub(crate) fn run_prepare_release_in_dir(
    root: &Path,
    new_version: &str,
    check: bool,
) -> Result<Vec<String>, String> {
    let plans = plan_release_updates(root, new_version)?;
    let changed_paths: Vec<String> = plans
        .iter()
        .filter(|p| p.changed)
        .map(|p| p.rel_path.clone())
        .collect();
    if check {
        if !changed_paths.is_empty() {
            return Err(format!(
                "Release version parity check failed for {new_version}; out-of-sync files:\n  - {}",
                changed_paths.join("\n  - ")
            ));
        }
        return Ok(Vec::new());
    }
    for plan in &plans {
        if plan.changed {
            fs::write(&plan.abs_path, &plan.next_content)
                .map_err(|e| format!("Failed to write {}: {e}", plan.rel_path))?;
        }
    }
    Ok(changed_paths)
}

pub(crate) fn prepare_release(args: &[String]) {
    let opts = parse_args(args).unwrap_or_else(|err| {
        eprintln!("Error: {err}");
        exit(1);
    });
    let root = workspace_root();
    match run_prepare_release_in_dir(&root, &opts.version, opts.check) {
        Ok(changed) if opts.check => {
            println!(
                "[+] Verified release version parity across all manifests and READMEs for {}",
                opts.version
            );
            let _ = changed;
        }
        Ok(changed) => {
            if changed.is_empty() {
                println!(
                    "[+] All release manifests and READMEs already match {}",
                    opts.version
                );
            } else {
                println!(
                    "[+] Atomically updated {} file(s) to release version {}:",
                    changed.len(),
                    opts.version
                );
                for path in changed {
                    println!("    - {path}");
                }
            }
        }
        Err(err) => {
            eprintln!("[!] {err}");
            exit(1);
        }
    }
}

#[cfg(test)]
mod tests;
