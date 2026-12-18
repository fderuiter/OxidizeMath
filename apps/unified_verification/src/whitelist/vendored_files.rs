use super::{
    PathMatchOptions, VerificationWhitelist, WHITELIST_FILE_NAME, find_whitelist_path,
    load_whitelist_strict, path_matches_lossy,
};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

const VENDORED_FILE_MATCH_OPTS: PathMatchOptions = PathMatchOptions {
    trim_dot_slash: true,
    require_non_empty: true,
    match_file_name: false,
};

type WhitelistCacheKey = (PathBuf, Option<SystemTime>);

pub(crate) fn validate_vendored_files_config(
    vendored_files: &std::collections::BTreeMap<String, Vec<String>>,
    path: &Path,
) -> Result<(), String> {
    for (krate, files) in vendored_files {
        if krate.trim().is_empty() || files.iter().any(|f| f.trim().is_empty()) {
            return Err(format!(
                "Invalid [vendored_files] entry `{krate}` in {}: crate name and file paths must be non-empty",
                path.display()
            ));
        }
    }
    Ok(())
}

impl VerificationWhitelist {
    /// Returns `true` when `path` matches an explicit file listed in `[vendored_files]`.
    pub(crate) fn is_vendored_file(&self, path: &Path) -> bool {
        self.vendored_files.iter().any(|(pkg, files)| {
            files.iter().any(|rel| {
                let pattern = format!(
                    "{pkg}:{}",
                    rel.trim_start_matches("./").trim_start_matches('/')
                );
                path_matches_lossy(path, &pattern, VENDORED_FILE_MATCH_OPTS)
            })
        })
    }
}

fn cached_vendored_whitelist(wl_path: &Path) -> Option<VerificationWhitelist> {
    static CACHE: OnceLock<Mutex<HashMap<WhitelistCacheKey, VerificationWhitelist>>> =
        OnceLock::new();
    let mtime = fs::metadata(wl_path).and_then(|m| m.modified()).ok();
    let key = (wl_path.to_path_buf(), mtime);
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(wl) = guard.get(&key)
    {
        return Some(wl.clone());
    }
    let parsed = load_whitelist_strict(Some(wl_path), &[] as &[&str]).ok()?;
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, parsed.clone());
    }
    Some(parsed)
}

/// Checks whether `path` is explicitly listed in `[vendored_files]` for `ws_root`.
pub(crate) fn is_vendored_file_in_root(ws_root: &Path, path: &Path) -> bool {
    let candidate = ws_root.join(WHITELIST_FILE_NAME);
    let wl_path = if candidate.is_file() {
        Some(candidate)
    } else {
        find_whitelist_path()
    };
    wl_path
        .and_then(|p| cached_vendored_whitelist(&p))
        .is_some_and(|wl| wl.is_vendored_file(path))
}

/// Checks whether `path` is explicitly listed in `[vendored_files]` for its enclosing workspace.
pub(crate) fn is_vendored_file_for_path(path: &Path) -> bool {
    let mut cur = path.parent();
    while let Some(dir) = cur {
        let candidate = dir.join(WHITELIST_FILE_NAME);
        if candidate.is_file() {
            return cached_vendored_whitelist(&candidate)
                .is_some_and(|wl| wl.is_vendored_file(path));
        }
        cur = dir.parent();
    }
    let ws_root = oxidize_traceability::workspace::find_workspace_root_from(path)
        .unwrap_or_else(crate::manifest_cache::workspace_root_dir);
    is_vendored_file_in_root(&ws_root, path)
}
