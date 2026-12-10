use super::{
    DEFAULT_SCAN_PATHS, DEFAULT_TARGET_EXTENSIONS, EntropyGuardConfig, load_whitelist_config,
    scan_paths_internal_with_cache,
};
use std::path::Path;

pub fn check_entropy_in_dir_with_cache(
    ws_root: &Path,
    members: &[String],
    cache: &mut oxidize_traceability::traceability::AstCache,
) -> Vec<String> {
    println!("Running Entropy Guard and Secrets Scanner...");
    let wl = crate::manifest_cache::resolve_workspace_path_from(
        ws_root,
        crate::whitelist::WHITELIST_FILE_NAME,
    );
    let config = if wl.exists() {
        match load_whitelist_config(Some(&wl)) {
            Ok(cfg) => cfg,
            Err(err) => {
                eprintln!("[!] {}", err);
                return vec![format!("Entropy Guard Configuration Error: {}", err)];
            }
        }
    } else {
        EntropyGuardConfig::default()
    };
    let raw_targets: Vec<String> = if !members.is_empty() {
        members.to_vec()
    } else {
        config
            .scan_paths
            .as_ref()
            .filter(|p| !p.is_empty())
            .cloned()
            .unwrap_or_else(|| {
                DEFAULT_SCAN_PATHS
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect()
            })
    };
    let scan_targets: Vec<String> = raw_targets
        .into_iter()
        .map(|t| {
            crate::manifest_cache::resolve_workspace_path_from(ws_root, &t)
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    let target_extensions: Vec<String> = config
        .target_extensions
        .as_ref()
        .filter(|exts| !exts.is_empty())
        .cloned()
        .unwrap_or_else(|| {
            DEFAULT_TARGET_EXTENSIONS
                .iter()
                .map(|s| (*s).to_string())
                .collect()
        });
    scan_paths_internal_with_cache(
        &scan_targets,
        &target_extensions,
        &config.allowlist.unwrap_or_default(),
        cache,
    )
}
