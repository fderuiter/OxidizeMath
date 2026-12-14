use super::WorkspaceCrate;
use std::collections::BTreeSet;
use std::path::Path;
use workspace_manifest::{ConfigDiffScope, classify_staged_config_diff};

pub(crate) fn is_root_config_escalation(path: &str) -> bool {
    workspace_manifest::is_root_escalation_path(path)
}

/// Classifies staged root config edits against `HEAD`, returning `(full_workspace, scoped_packages)`.
///
/// Fails closed to `(true, empty)` whenever `git show` fails, a global policy section changes,
/// or any non-scoped root escalation path is staged.
pub(crate) fn classify_staged_root_configs(
    repo_root: &Path,
    snapshot_dir: &Path,
    all_staged: &[String],
    crates: &[WorkspaceCrate],
) -> (bool, BTreeSet<String>) {
    let mut scoped = BTreeSet::new();
    for path in all_staged {
        if let Some(crate_dir) = path.strip_suffix("/verification_debt.toml")
            && let Some(krate) = crates.iter().find(|c| c.dir == crate_dir)
        {
            scoped.insert(krate.package_name.clone());
            continue;
        }
        if !is_root_config_escalation(path) {
            continue;
        }
        if matches!(
            path.as_str(),
            "verification_whitelist.toml" | "traceability.toml"
        ) {
            match classify_staged_config_diff(repo_root, snapshot_dir, path, crates) {
                ConfigDiffScope::Noop => {}
                ConfigDiffScope::Scoped(pkgs) => scoped.extend(pkgs),
                ConfigDiffScope::FullWorkspace => return (true, BTreeSet::new()),
            }
        } else {
            return (true, BTreeSet::new());
        }
    }
    (false, scoped)
}

#[cfg(test)]
pub(crate) fn parse_workspace_members(root_manifest: &str) -> Vec<String> {
    workspace_manifest::parse_workspace_members_std(root_manifest).unwrap_or_default()
}

pub(crate) fn load_workspace_crates(root: &Path) -> Vec<WorkspaceCrate> {
    workspace_manifest::load_workspace_crates(root)
}

pub(crate) fn expand_reverse_dependents<'a>(
    direct: &[&'a WorkspaceCrate],
    crates: &'a [WorkspaceCrate],
) -> Vec<&'a WorkspaceCrate> {
    workspace_manifest::expand_reverse_dependents(direct, crates)
}
