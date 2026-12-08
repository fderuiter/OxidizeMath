use super::WorkspaceCrate;
use std::path::Path;

pub(crate) fn is_root_config_escalation(path: &str) -> bool {
    workspace_manifest::is_root_escalation_path(path)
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
