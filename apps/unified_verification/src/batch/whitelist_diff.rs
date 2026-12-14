use std::collections::BTreeSet;
use std::path::Path;
use workspace_manifest::{
    ConfigDiffScope, WorkspaceCrate, classify_staged_config_diff, expand_reverse_dependents,
    load_workspace_crates,
};

pub(crate) const TRACEABILITY_FILE_NAME: &str = "traceability.toml";

pub(crate) struct StagedConfigClassification {
    pub(crate) escalate: bool,
    pub(crate) whitelist_full: bool,
    pub(crate) traceability_scoped: bool,
    pub(crate) touched_members: Vec<String>,
}

pub(crate) fn is_root_escalation_path(path: &str) -> bool {
    workspace_manifest::is_root_escalation_path(path)
}

fn expand_scoped_member_dirs(
    scoped_pkgs: &BTreeSet<String>,
    crates: &[WorkspaceCrate],
) -> BTreeSet<String> {
    if scoped_pkgs.is_empty() {
        return BTreeSet::new();
    }
    let direct: Vec<&WorkspaceCrate> = crates
        .iter()
        .filter(|c| scoped_pkgs.contains(&c.package_name))
        .collect();
    expand_reverse_dependents(&direct, crates)
        .into_iter()
        .map(|c| c.dir.clone())
        .collect()
}

fn classify_config_file(
    staged: bool,
    repo_dir: &Path,
    file_name: &str,
    crates: &[WorkspaceCrate],
) -> ConfigDiffScope {
    if staged {
        classify_staged_config_diff(repo_dir, repo_dir, file_name, crates)
    } else {
        ConfigDiffScope::Noop
    }
}

fn collect_crate_debt_dirs(all_staged: &[String]) -> BTreeSet<String> {
    let debt_suffix = format!("/{}", crate::whitelist::CRATE_DEBT_FILE_NAME);
    all_staged
        .iter()
        .filter_map(|p| p.strip_suffix(debt_suffix.as_str()).map(str::to_string))
        .collect()
}

pub(crate) fn classify_staged_scope(
    repo_dir: &Path,
    all_staged: &[String],
    workspace_members: &[String],
) -> StagedConfigClassification {
    let wl_name = crate::whitelist::WHITELIST_FILE_NAME;
    let whitelist_staged = all_staged.iter().any(|p| p == wl_name);
    let traceability_staged = all_staged.iter().any(|p| p == TRACEABILITY_FILE_NAME);
    let crate_debt_dirs = collect_crate_debt_dirs(all_staged);
    let crates = if whitelist_staged || traceability_staged || !crate_debt_dirs.is_empty() {
        load_workspace_crates(repo_dir)
    } else {
        Vec::new()
    };

    let wl_scope = classify_config_file(whitelist_staged, repo_dir, wl_name, &crates);
    let tr_scope = classify_config_file(
        traceability_staged,
        repo_dir,
        TRACEABILITY_FILE_NAME,
        &crates,
    );
    let whitelist_full = whitelist_staged && wl_scope.is_full_workspace();
    let traceability_full = traceability_staged && tr_scope.is_full_workspace();
    let other_root_escalation = all_staged
        .iter()
        .any(|p| p != wl_name && p != TRACEABILITY_FILE_NAME && is_root_escalation_path(p));

    if whitelist_full || traceability_full || other_root_escalation {
        return StagedConfigClassification {
            escalate: true,
            whitelist_full,
            traceability_scoped: false,
            touched_members: workspace_members.to_vec(),
        };
    }

    let mut scoped_pkgs: BTreeSet<String> = crates
        .iter()
        .filter(|c| crate_debt_dirs.contains(c.dir.as_str()))
        .map(|c| c.package_name.clone())
        .collect();
    for scope in [wl_scope, tr_scope] {
        if let ConfigDiffScope::Scoped(pkgs) = scope {
            scoped_pkgs.extend(pkgs);
        }
    }
    let non_cfg: Vec<String> = all_staged
        .iter()
        .filter(|p| p.as_str() != wl_name && p.as_str() != TRACEABILITY_FILE_NAME)
        .cloned()
        .collect();
    let mut touched_set: BTreeSet<String> = select_touched_members(&non_cfg, workspace_members)
        .into_iter()
        .collect();
    touched_set.extend(expand_scoped_member_dirs(&scoped_pkgs, &crates));

    StagedConfigClassification {
        escalate: false,
        whitelist_full,
        traceability_scoped: traceability_staged && !traceability_full,
        touched_members: workspace_members
            .iter()
            .filter(|m| touched_set.contains(m.as_str()))
            .cloned()
            .collect(),
    }
}

pub(crate) fn select_touched_members(
    all_staged: &[String],
    workspace_members: &[String],
) -> Vec<String> {
    if all_staged.iter().any(|p| is_root_escalation_path(p)) {
        return workspace_members.to_vec();
    }
    let mut touched = Vec::new();
    for member in workspace_members {
        let prefix = format!("{member}/");
        let manifest = format!("{member}/Cargo.toml");
        if all_staged
            .iter()
            .any(|p| p == &manifest || p.starts_with(&prefix))
        {
            touched.push(member.clone());
        }
    }
    touched
}

pub(crate) fn select_touched_policy_members_scoped(
    all_staged: &[String],
    workspace_members: &[String],
) -> Vec<String> {
    let mut touched = Vec::new();
    for member in workspace_members {
        let prefix = format!("{member}/");
        let manifest = format!("{member}/Cargo.toml");
        let debt_manifest = format!("{member}/{}", crate::whitelist::CRATE_DEBT_FILE_NAME);
        let is_touched = all_staged.iter().any(|p| {
            p == &manifest
                || p == &debt_manifest
                || (p.starts_with(&prefix)
                    && (p.ends_with(".rs") || p.ends_with(".md") || p.ends_with("/Cargo.toml")))
        });
        if is_touched {
            touched.push(member.clone());
        }
    }
    touched
}

#[cfg(test)]
pub(crate) fn select_touched_policy_members(
    all_staged: &[String],
    workspace_members: &[String],
) -> Vec<String> {
    if all_staged.iter().any(|p| is_root_escalation_path(p)) {
        return workspace_members.to_vec();
    }
    select_touched_policy_members_scoped(all_staged, workspace_members)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::process::Command;

    fn run_git(dir: &Path, args: &[&str]) {
        let out = Command::new("git")
            .args(args)
            .current_dir(dir)
            .output()
            .expect("git command should run");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn seed_scoped_git_workspace(name: &str) -> std::path::PathBuf {
        let dir = crate::utils::test_utils::create_temp_test_dir(name);
        fs::write(
            dir.join("Cargo.toml"),
            "[workspace]\nmembers = [\"crates/03_domains/domain_geology\", \"crates/03_domains/domain_other\", \"crates/04_bindings/oxidizemath\"]\n",
        )
        .unwrap();
        for (rel, pkg, dep, fmod) in [
            (
                "crates/03_domains/domain_geology",
                "domain_geology",
                "",
                "facade_role = \"domain\"\nfacade_module = \"geology\"\n",
            ),
            (
                "crates/03_domains/domain_other",
                "domain_other",
                "",
                "facade_role = \"domain\"\nfacade_module = \"other\"\n",
            ),
            (
                "crates/04_bindings/oxidizemath",
                "oxidizemath",
                "[dependencies]\ndomain_geology = { path = \"../../03_domains/domain_geology\" }\n",
                "facade_role = \"facade\"\n",
            ),
        ] {
            let member = dir.join(rel);
            fs::create_dir_all(member.join("src")).unwrap();
            fs::write(member.join("src/lib.rs"), "").unwrap();
            fs::write(
                member.join("Cargo.toml"),
                format!(
                    "[package]\nname = \"{pkg}\"\nversion = \"0.1.0\"\n{dep}[package.metadata.oxidize]\n{fmod}"
                ),
            )
            .unwrap();
        }
        fs::write(
            dir.join("verification_whitelist.toml"),
            "[doc_verification.min_src_doctests]\n\"domain_geology\" = 1\n\n[verify_suite]\nmin_total_assertion_density = 0.65\n",
        )
        .unwrap();
        fs::write(
            dir.join("traceability.toml"),
            "[links]\nother = \"spec:other\"\n\n[semver_lock]\ncertified_baseline_version = \"0.5.0\"\n\n[modules]\nother = \"Validated\"\n",
        )
        .unwrap();
        run_git(&dir, &["init"]);
        run_git(&dir, &["config", "user.email", "test@oxidizemath.local"]);
        run_git(&dir, &["config", "user.name", "Test"]);
        run_git(&dir, &["add", "."]);
        run_git(&dir, &["commit", "-m", "init"]);
        dir
    }

    #[test]
    fn classify_staged_scope_scopes_doctest_and_additive_traceability_and_escalates_global_policy()
    {
        let dir = seed_scoped_git_workspace("batch_whitelist_scoped");
        let members = vec![
            "crates/03_domains/domain_geology".to_string(),
            "crates/03_domains/domain_other".to_string(),
            "crates/04_bindings/oxidizemath".to_string(),
        ];

        fs::write(
            dir.join("verification_whitelist.toml"),
            "[doc_verification.min_src_doctests]\n\"domain_geology\" = 2\n\n[verify_suite]\nmin_total_assertion_density = 0.65\n",
        )
        .unwrap();
        run_git(&dir, &["add", "verification_whitelist.toml"]);
        let wl =
            classify_staged_scope(&dir, &["verification_whitelist.toml".to_string()], &members);
        assert!(!wl.escalate);
        assert!(!wl.whitelist_full);
        assert_eq!(
            wl.touched_members,
            vec![
                "crates/03_domains/domain_geology".to_string(),
                "crates/04_bindings/oxidizemath".to_string(),
            ]
        );

        fs::write(
            dir.join("traceability.toml"),
            "[links]\nother = \"spec:other\"\ngeology = \"spec:geology\"\n\n[semver_lock]\ncertified_baseline_version = \"0.5.0\"\n\n[modules]\nother = \"Validated\"\ngeology = \"Validated\"\n",
        )
        .unwrap();
        run_git(&dir, &["add", "traceability.toml"]);
        let tr = classify_staged_scope(&dir, &["traceability.toml".to_string()], &members);
        assert!(!tr.escalate);
        assert!(tr.traceability_scoped);
        assert_eq!(
            tr.touched_members,
            vec![
                "crates/03_domains/domain_geology".to_string(),
                "crates/04_bindings/oxidizemath".to_string(),
            ]
        );

        fs::write(
            dir.join("verification_whitelist.toml"),
            "[doc_verification.min_src_doctests]\n\"domain_geology\" = 2\n\n[verify_suite]\nmin_total_assertion_density = 0.70\n",
        )
        .unwrap();
        run_git(&dir, &["add", "verification_whitelist.toml"]);
        let esc =
            classify_staged_scope(&dir, &["verification_whitelist.toml".to_string()], &members);
        assert!(esc.escalate);
        assert!(esc.whitelist_full);
        assert_eq!(esc.touched_members, members);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn classify_staged_scope_scopes_per_crate_verification_debt_to_reverse_dependents() {
        let dir = seed_scoped_git_workspace("batch_crate_debt_scoped");
        let members = vec![
            "crates/03_domains/domain_geology".to_string(),
            "crates/03_domains/domain_other".to_string(),
            "crates/04_bindings/oxidizemath".to_string(),
        ];
        let crate_debt = "crates/03_domains/domain_geology/verification_debt.toml".to_string();
        fs::write(
            dir.join(&crate_debt),
            "[doc_verification.min_src_doctests]\n\"domain_geology\" = 2\n",
        )
        .unwrap();
        let cd = classify_staged_scope(&dir, std::slice::from_ref(&crate_debt), &members);
        assert!(!cd.escalate);
        assert!(!cd.whitelist_full);
        assert_eq!(
            cd.touched_members,
            vec![
                "crates/03_domains/domain_geology".to_string(),
                "crates/04_bindings/oxidizemath".to_string(),
            ]
        );
        assert_eq!(
            select_touched_policy_members_scoped(std::slice::from_ref(&crate_debt), &members),
            vec!["crates/03_domains/domain_geology".to_string()]
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
