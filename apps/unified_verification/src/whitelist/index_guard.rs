use serde::Deserialize;
use std::path::Path;

use super::{PathMatchOptions, path_matches_lossy};

/// Scoped exemptions for the 2D-index AST swap guard loaded from `[index_guard]`.
#[derive(Deserialize, Debug, Clone, Default, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct IndexGuardConfig {
    /// Audited intentional column-major, transposed, or symmetry indexing call sites.
    #[serde(default, alias = "exceptions")]
    pub exemptions: Vec<IndexGuardExemption>,
}

/// Scoped exemption allowing an intentional inverted-looking 2D index call in a specific function.
#[derive(Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct IndexGuardExemption {
    /// Workspace-relative file path (e.g., `crates/02_engines/engine_symbolic/src/poly/resultant.rs`).
    pub file: String,
    /// Exact function name containing the intentional indexing pattern.
    pub function: String,
    /// Mandatory justification explaining why the call site is intentionally exempt.
    pub reason: String,
}

impl IndexGuardExemption {
    /// Returns `true` when `path` and `fn_name` match this scoped exemption entry.
    pub(crate) fn matches(&self, path: &Path, fn_name: Option<&str>) -> bool {
        let Some(actual_fn) = fn_name else {
            return false;
        };
        if actual_fn != self.function.trim() {
            return false;
        }
        let opts = PathMatchOptions {
            trim_dot_slash: true,
            require_non_empty: true,
            match_file_name: false,
        };
        path_matches_lossy(path, self.file.trim(), opts)
    }
}

pub(crate) fn validate_index_guard_config(
    cfg: &IndexGuardConfig,
    path: &Path,
) -> Result<(), String> {
    for entry in &cfg.exemptions {
        if entry.file.trim().is_empty()
            || entry.function.trim().is_empty()
            || entry.reason.trim().is_empty()
        {
            return Err(format!(
                "Invalid [[index_guard.exemptions]] entry in {}: file, function, and reason must be non-empty",
                path.display()
            ));
        }
    }
    Ok(())
}
