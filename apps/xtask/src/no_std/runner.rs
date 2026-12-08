//! Batched execution planner and runner for `xtask check-no-std`.

use super::discover::{FeatureLeg, LeakPolicy, NoStdCrateSpec, feature_legs_for_crate};
use super::graph::{
    FeatureFingerprint, audit_normal_graph, parse_feature_fingerprint,
    plan_unification_safe_batches, run_cargo_tree,
};
use super::probe::run_bare_metal_batch;
use crate::gates::run_cmd_in_dir_with_env;
use std::collections::BTreeMap;
use std::path::Path;

/// Runtime options controlling `xtask check-no-std` execution.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckNoStdOptions {
    /// Optional `-p` / `--package` filter list (empty checks all discovered `#![no_std]` crates).
    pub package_filters: Vec<String>,
    /// Skip redundant `cargo doc` and doctest runs on `std` default legs (already covered by
    /// workspace `--all-features` doc/doctest gates in `lint-all` and CI `pre-flight`).
    pub skip_std_default_docs: bool,
}

#[derive(Clone, Debug)]
struct LegGroup<'a> {
    label: &'static str,
    cargo_args: Vec<&'static str>,
    bare_metal_compatible: bool,
    audit_policy: Option<LeakPolicy>,
    is_std_default: bool,
    crates: Vec<&'a NoStdCrateSpec>,
}

fn leg_group_key(leg: &FeatureLeg) -> (&'static str, bool) {
    (leg.label, leg.is_std_default)
}

fn collect_leg_groups<'a>(selected: &[&'a NoStdCrateSpec]) -> Vec<LegGroup<'a>> {
    let mut order: Vec<(&'static str, bool)> = Vec::new();
    let mut map: BTreeMap<(&'static str, bool), LegGroup<'a>> = BTreeMap::new();

    for &spec in selected {
        for leg in feature_legs_for_crate(spec) {
            if leg.skip_duplicate_build {
                continue;
            }
            let key = leg_group_key(&leg);
            let group = map.entry(key).or_insert_with(|| {
                order.push(key);
                LegGroup {
                    label: leg.label,
                    cargo_args: leg.cargo_args,
                    bare_metal_compatible: leg.bare_metal_compatible,
                    audit_policy: leg.audit_policy,
                    is_std_default: leg.is_std_default,
                    crates: Vec::new(),
                }
            });
            group.crates.push(spec);
        }
    }
    order
        .into_iter()
        .filter_map(|key| map.remove(&key))
        .collect()
}

fn audit_skipped_default_legs(ws_root: &Path, selected: &[&NoStdCrateSpec]) -> Result<(), String> {
    for &spec in selected {
        for leg in feature_legs_for_crate(spec) {
            if leg.skip_duplicate_build && leg.audit_policy.is_some() {
                let _ = audit_normal_graph(
                    ws_root,
                    &spec.package_name,
                    leg.label,
                    &leg.cargo_args,
                    leg.audit_policy,
                )?;
            }
        }
    }
    Ok(())
}

fn run_doc_batch(ws_root: &Path, batch_pkgs: &[String], cargo_args: &[&str]) {
    let mut doc_args = vec!["doc", "--no-deps"];
    for pkg in batch_pkgs {
        doc_args.push("-p");
        doc_args.push(pkg.as_str());
    }
    doc_args.extend_from_slice(cargo_args);
    run_cmd_in_dir_with_env(
        "cargo",
        &doc_args,
        ws_root,
        &[("RUSTDOCFLAGS", "-D warnings")],
    );
}

fn run_test_batch(
    ws_root: &Path,
    batch_specs: &[&NoStdCrateSpec],
    cargo_args: &[&str],
    skip_doctests: bool,
) {
    let has_any_bins = batch_specs.iter().any(|s| s.has_bins);
    if !skip_doctests && !has_any_bins {
        let mut test_args = vec!["test"];
        for spec in batch_specs {
            test_args.push("-p");
            test_args.push(spec.package_name.as_str());
        }
        test_args.extend_from_slice(cargo_args);
        run_cmd_in_dir_with_env("cargo", &test_args, ws_root, &[]);
        return;
    }

    let mut lib_test_args = vec!["test"];
    for spec in batch_specs {
        lib_test_args.push("-p");
        lib_test_args.push(spec.package_name.as_str());
    }
    lib_test_args.extend_from_slice(&["--lib", "--tests"]);
    lib_test_args.extend_from_slice(cargo_args);
    run_cmd_in_dir_with_env("cargo", &lib_test_args, ws_root, &[]);

    if !skip_doctests {
        let mut doctest_args = vec!["test", "--doc"];
        for spec in batch_specs {
            doctest_args.push("-p");
            doctest_args.push(spec.package_name.as_str());
        }
        doctest_args.extend_from_slice(cargo_args);
        run_cmd_in_dir_with_env("cargo", &doctest_args, ws_root, &[]);
    }
}

fn run_leg_group(
    ws_root: &Path,
    group: &LegGroup<'_>,
    skip_std_default_docs: bool,
) -> Result<(), String> {
    println!(
        "\n--- Checking leg `{}` ({} crate(s)) ---",
        group.label,
        group.crates.len()
    );
    let spec_by_name: BTreeMap<&str, &NoStdCrateSpec> = group
        .crates
        .iter()
        .map(|&s| (s.package_name.as_str(), s))
        .collect();

    let mut normal_entries: Vec<(String, FeatureFingerprint)> = Vec::new();
    let mut dev_entries: Vec<(String, FeatureFingerprint)> = Vec::new();
    for &spec in &group.crates {
        let norm_fp = audit_normal_graph(
            ws_root,
            &spec.package_name,
            group.label,
            &group.cargo_args,
            group.audit_policy,
        )?;
        let dev_stdout =
            run_cargo_tree(ws_root, &spec.package_name, "normal,dev", &group.cargo_args)?;
        normal_entries.push((spec.package_name.clone(), norm_fp));
        dev_entries.push((
            spec.package_name.clone(),
            parse_feature_fingerprint(&dev_stdout),
        ));
    }

    let normal_batches = plan_unification_safe_batches(&normal_entries);
    let test_batches = plan_unification_safe_batches(&dev_entries);
    let skip_docs = group.is_std_default && skip_std_default_docs;
    let require_probe = group
        .audit_policy
        .is_some_and(LeakPolicy::requires_allocator_free_probe);

    if group.bare_metal_compatible {
        for batch in &normal_batches {
            let specs: Vec<&NoStdCrateSpec> =
                batch.iter().map(|p| spec_by_name[p.as_str()]).collect();
            run_bare_metal_batch(
                ws_root,
                &specs,
                group.label,
                &group.cargo_args,
                require_probe,
            )?;
        }
    }
    if !skip_docs {
        for batch in &normal_batches {
            run_doc_batch(ws_root, batch, &group.cargo_args);
        }
    }
    for batch in &test_batches {
        let specs: Vec<&NoStdCrateSpec> = batch.iter().map(|p| spec_by_name[p.as_str()]).collect();
        run_test_batch(ws_root, &specs, &group.cargo_args, skip_docs);
    }
    Ok(())
}

/// Executes full graph auditing, bare-metal probing, batched docs, and batched tests.
pub fn run_all_checks(
    ws_root: &Path,
    selected: &[&NoStdCrateSpec],
    skip_std_default_docs: bool,
) -> Result<(), String> {
    audit_skipped_default_legs(ws_root, selected)?;
    for group in collect_leg_groups(selected) {
        run_leg_group(ws_root, &group, skip_std_default_docs)?;
    }
    Ok(())
}
