//! Batched execution planner and runner for `xtask check-no-std`.

use super::discover::{FeatureLeg, LeakPolicy, NoStdCrateSpec, feature_legs_for_crate};
use super::graph::{
    FeatureFingerprint, audit_normal_graph, default_parallelism, parse_feature_fingerprint,
    plan_unification_safe_batches, run_bounded_parallel, run_cargo_tree,
};
use super::probe::run_bare_metal_batch;
use crate::gates::run_cmd_in_dir_with_env;
use std::collections::BTreeMap;
use std::path::Path;

/// Documentation and doctest execution scope for `xtask check-no-std`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DocScope {
    /// Run `cargo doc` and doctests across every active feature leg.
    #[default]
    AllLegs,
    /// Run `cargo doc` and doctests only on the strict `no-default-features` boundary leg.
    NoDefaultBoundaryOnly,
}

/// Runtime options controlling `xtask check-no-std` execution.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckNoStdOptions {
    /// Optional `-p` / `--package` filter list (empty checks all discovered `#![no_std]` crates).
    pub package_filters: Vec<String>,
    /// Skip redundant `cargo doc` and doctest runs outside the `no-default-features` boundary leg
    /// (already covered by workspace `--all-features` doc/doctest gates in `lint-all` and CI `pre-flight`).
    pub skip_std_default_docs: bool,
    /// Controls whether rustdoc and doctests run across all active legs or only `no-default-features`.
    pub doc_scope: DocScope,
}

impl CheckNoStdOptions {
    /// Returns the effective [`DocScope`], treating `skip_std_default_docs` as
    /// [`DocScope::NoDefaultBoundaryOnly`].
    #[must_use]
    pub fn effective_doc_scope(&self) -> DocScope {
        if self.skip_std_default_docs || self.doc_scope == DocScope::NoDefaultBoundaryOnly {
            DocScope::NoDefaultBoundaryOnly
        } else {
            DocScope::AllLegs
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LegGroup<'a> {
    pub(crate) label: &'static str,
    pub(crate) cargo_args: Vec<&'static str>,
    pub(crate) bare_metal_compatible: bool,
    pub(crate) audit_policy: Option<LeakPolicy>,
    pub(crate) crates: Vec<&'a NoStdCrateSpec>,
}

/// Deterministic graph-audit fingerprints collected for a single [`LegGroup`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LegGroupAudit {
    pub(crate) normal_entries: Vec<(String, FeatureFingerprint)>,
    pub(crate) dev_entries: Vec<(String, FeatureFingerprint)>,
}

/// Resolved execution plan for a single [`LegGroup`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LegExecutionPlan {
    pub(crate) label: &'static str,
    pub(crate) normal_batches: Vec<Vec<String>>,
    pub(crate) test_batches: Vec<Vec<String>>,
    pub(crate) run_bare_metal: bool,
    pub(crate) require_probe: bool,
    pub(crate) run_docs: bool,
    pub(crate) run_doctests: bool,
}

/// Returns `true` when rustdoc and doctests should run for `leg_label` under `doc_scope`.
#[must_use]
pub(crate) fn should_run_docs_for_leg(leg_label: &str, doc_scope: DocScope) -> bool {
    match doc_scope {
        DocScope::AllLegs => true,
        DocScope::NoDefaultBoundaryOnly => leg_label == "no-default-features",
    }
}

fn leg_group_key(leg: &FeatureLeg) -> (&'static str, bool) {
    (leg.label, leg.is_std_default)
}

pub(crate) fn collect_leg_groups<'a>(selected: &[&'a NoStdCrateSpec]) -> Vec<LegGroup<'a>> {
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

#[derive(Clone, Copy)]
enum TreeTaskKind {
    Normal {
        group_idx: Option<usize>,
        policy: Option<LeakPolicy>,
    },
    Dev {
        group_idx: usize,
    },
}

struct TreeTask<'a> {
    package_name: &'a str,
    leg_label: &'static str,
    cargo_args: Vec<&'static str>,
    kind: TreeTaskKind,
}

fn build_tree_tasks<'a>(
    selected: &[&'a NoStdCrateSpec],
    groups: &[LegGroup<'a>],
) -> Vec<TreeTask<'a>> {
    let mut tasks = Vec::new();
    // Crates with `default_is_empty` have an identical feature graph to `no-default-features`
    // and reuse its normal graph audit. Only non-empty skipped default legs need a separate task.
    for &spec in selected {
        if spec.default_is_empty {
            continue;
        }
        for leg in feature_legs_for_crate(spec) {
            if leg.skip_duplicate_build && leg.audit_policy.is_some() {
                tasks.push(TreeTask {
                    package_name: &spec.package_name,
                    leg_label: leg.label,
                    cargo_args: leg.cargo_args,
                    kind: TreeTaskKind::Normal {
                        group_idx: None,
                        policy: leg.audit_policy,
                    },
                });
            }
        }
    }

    for (group_idx, group) in groups.iter().enumerate() {
        for &spec in &group.crates {
            tasks.push(TreeTask {
                package_name: &spec.package_name,
                leg_label: group.label,
                cargo_args: group.cargo_args.clone(),
                kind: TreeTaskKind::Normal {
                    group_idx: Some(group_idx),
                    policy: group.audit_policy,
                },
            });
            tasks.push(TreeTask {
                package_name: &spec.package_name,
                leg_label: group.label,
                cargo_args: group.cargo_args.clone(),
                kind: TreeTaskKind::Dev { group_idx },
            });
        }
    }
    tasks
}

fn execute_tree_task(ws_root: &Path, task: &TreeTask<'_>) -> Result<FeatureFingerprint, String> {
    match task.kind {
        TreeTaskKind::Normal { policy, .. } => audit_normal_graph(
            ws_root,
            task.package_name,
            task.leg_label,
            &task.cargo_args,
            policy,
        ),
        TreeTaskKind::Dev { .. } => {
            let stdout =
                run_cargo_tree(ws_root, task.package_name, "normal,dev", &task.cargo_args)?;
            Ok(parse_feature_fingerprint(&stdout))
        }
    }
}

/// Audits all leg groups (and any non-empty skipped default legs) concurrently using
/// bounded scoped threads, returning per-group fingerprints in deterministic crate order.
pub(crate) fn audit_all_leg_groups(
    ws_root: &Path,
    selected: &[&NoStdCrateSpec],
    groups: &[LegGroup<'_>],
    max_workers: usize,
) -> Result<Vec<LegGroupAudit>, String> {
    let tasks = build_tree_tasks(selected, groups);
    let results =
        run_bounded_parallel(&tasks, max_workers, |task| execute_tree_task(ws_root, task))?;

    let mut audits: Vec<LegGroupAudit> = groups
        .iter()
        .map(|g| LegGroupAudit {
            normal_entries: Vec::with_capacity(g.crates.len()),
            dev_entries: Vec::with_capacity(g.crates.len()),
        })
        .collect();

    for (task, fingerprint) in tasks.iter().zip(results) {
        match task.kind {
            TreeTaskKind::Normal {
                group_idx: Some(idx),
                ..
            } => {
                audits[idx]
                    .normal_entries
                    .push((task.package_name.to_string(), fingerprint));
            }
            TreeTaskKind::Dev { group_idx: idx } => {
                audits[idx]
                    .dev_entries
                    .push((task.package_name.to_string(), fingerprint));
            }
            TreeTaskKind::Normal {
                group_idx: None, ..
            } => {}
        }
    }
    Ok(audits)
}

#[must_use]
pub(crate) fn plan_leg_execution(
    group: &LegGroup<'_>,
    audit: &LegGroupAudit,
    doc_scope: DocScope,
) -> LegExecutionPlan {
    let run_docs = should_run_docs_for_leg(group.label, doc_scope);
    LegExecutionPlan {
        label: group.label,
        normal_batches: plan_unification_safe_batches(&audit.normal_entries),
        test_batches: plan_unification_safe_batches(&audit.dev_entries),
        run_bare_metal: group.bare_metal_compatible,
        require_probe: group
            .audit_policy
            .is_some_and(LeakPolicy::requires_allocator_free_probe),
        run_docs,
        run_doctests: run_docs,
    }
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
    audit: &LegGroupAudit,
    doc_scope: DocScope,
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
    let plan = plan_leg_execution(group, audit, doc_scope);

    if plan.run_bare_metal {
        for batch in &plan.normal_batches {
            let specs: Vec<&NoStdCrateSpec> =
                batch.iter().map(|p| spec_by_name[p.as_str()]).collect();
            run_bare_metal_batch(
                ws_root,
                &specs,
                group.label,
                &group.cargo_args,
                plan.require_probe,
            )?;
        }
    }
    if plan.run_docs {
        for batch in &plan.normal_batches {
            run_doc_batch(ws_root, batch, &group.cargo_args);
        }
    }
    for batch in &plan.test_batches {
        let specs: Vec<&NoStdCrateSpec> = batch.iter().map(|p| spec_by_name[p.as_str()]).collect();
        run_test_batch(ws_root, &specs, &group.cargo_args, !plan.run_doctests);
    }
    Ok(())
}

/// Executes parallel graph auditing, bare-metal probing, batched docs, and batched tests.
pub fn run_all_checks(
    ws_root: &Path,
    selected: &[&NoStdCrateSpec],
    doc_scope: DocScope,
) -> Result<(), String> {
    let groups = collect_leg_groups(selected);
    let max_workers = default_parallelism();
    let audits = audit_all_leg_groups(ws_root, selected, &groups, max_workers)?;
    for (group, audit) in groups.iter().zip(&audits) {
        run_leg_group(ws_root, group, audit, doc_scope)?;
    }
    Ok(())
}
