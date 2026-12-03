use super::ApiItem;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub(crate) const FORMAT_VERSION: u32 = 2;
pub(crate) const SHARDS_DIR_NAME: &str = "api_baseline";

/// Compact v2 index stored in `api_baseline.json` pointing to per-crate shard files.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct BaselineManifest {
    pub format_version: u32,
    pub shards_dir: String,
    pub crates: Vec<String>,
}

/// Derives a deterministic crate shard key from a baseline map key.
pub(crate) fn shard_key_for_entry(entry_key: &str) -> String {
    let raw = if let Some((pkg, _)) = entry_key.split_once(':') {
        pkg.trim()
    } else {
        let norm = entry_key.trim().trim_start_matches("./");
        let without_crates = norm.strip_prefix("crates/").unwrap_or(norm);
        if let Some((before_src, _)) = without_crates.split_once("/src/") {
            before_src.rsplit('/').next().unwrap_or(before_src)
        } else {
            without_crates.split('/').next().unwrap_or(without_crates)
        }
    };
    let sanitized: String = raw
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    if sanitized.is_empty() {
        "workspace".to_string()
    } else {
        sanitized
    }
}

fn resolve_shards_dir(manifest_path: &Path, dir_name: &str) -> Result<PathBuf, String> {
    let trimmed = dir_name.trim();
    if trimmed.is_empty() || trimmed.contains("..") || trimmed.contains(['/', '\\']) {
        return Err(format!(
            "Invalid shards_dir '{dir_name}' in {}",
            manifest_path.display()
        ));
    }
    let parent = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    Ok(parent.join(trimmed))
}

fn prune_stale_shards(shards_dir: &Path, active_crates: &BTreeSet<String>) -> Result<(), String> {
    let entries = fs::read_dir(shards_dir)
        .map_err(|err| format!("Failed to read {}: {err}", shards_dir.display()))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if !active_crates.contains(stem) {
            fs::remove_file(&path)
                .map_err(|err| format!("Failed to remove stale shard {}: {err}", path.display()))?;
        }
    }
    Ok(())
}

/// Writes per-crate JSON shards under `api_baseline/` and updates the v2 manifest at `manifest_path`.
pub(crate) fn write_sharded_baseline(
    manifest_path: &Path,
    apis: &BTreeMap<String, Vec<ApiItem>>,
) -> Result<(), Vec<String>> {
    let mut grouped: BTreeMap<String, BTreeMap<String, Vec<ApiItem>>> = BTreeMap::new();
    for (entry_key, items) in apis {
        grouped
            .entry(shard_key_for_entry(entry_key))
            .or_default()
            .insert(entry_key.clone(), items.clone());
    }
    let shards_dir = resolve_shards_dir(manifest_path, SHARDS_DIR_NAME).map_err(|e| vec![e])?;
    fs::create_dir_all(&shards_dir)
        .map_err(|err| vec![format!("Failed to create {}: {err}", shards_dir.display())])?;

    let mut active = BTreeSet::new();
    for (krate, shard_map) in &grouped {
        active.insert(krate.clone());
        let shard_path = shards_dir.join(format!("{krate}.json"));
        let shard_json = serde_json::to_string_pretty(shard_map)
            .map_err(|err| vec![format!("Failed to serialize shard {krate}: {err}")])?;
        fs::write(&shard_path, format!("{shard_json}\n"))
            .map_err(|err| vec![format!("Failed to write {}: {err}", shard_path.display())])?;
    }
    prune_stale_shards(&shards_dir, &active).map_err(|e| vec![e])?;

    let manifest = BaselineManifest {
        format_version: FORMAT_VERSION,
        shards_dir: SHARDS_DIR_NAME.to_string(),
        crates: active.into_iter().collect(),
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|err| vec![format!("Failed to serialize baseline manifest: {err}")])?;
    if let Some(parent) = manifest_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(manifest_path, format!("{manifest_json}\n")).map_err(|err| {
        vec![format!(
            "Failed to write {}: {err}",
            manifest_path.display()
        )]
    })?;
    Ok(())
}

fn load_single_shard(
    shards_dir: &Path,
    krate: &str,
    out: &mut BTreeMap<String, Vec<ApiItem>>,
) -> Result<(), String> {
    let shard_path = shards_dir.join(format!("{krate}.json"));
    let raw = fs::read_to_string(&shard_path).map_err(|err| {
        format!(
            "Missing or unreadable API baseline shard {}: {err}",
            shard_path.display()
        )
    })?;
    let parsed: BTreeMap<String, Vec<ApiItem>> = serde_json::from_str(&raw).map_err(|err| {
        format!(
            "Malformed API baseline shard {}: {err}",
            shard_path.display()
        )
    })?;
    for (entry_key, items) in parsed {
        let owner = shard_key_for_entry(&entry_key);
        if owner != krate {
            return Err(format!(
                "Shard {} contains mismatched entry '{}' (expected crate '{}')",
                shard_path.display(),
                entry_key,
                owner
            ));
        }
        out.insert(entry_key, items);
    }
    Ok(())
}

fn check_unlisted_shards(shards_dir: &Path, listed: &BTreeSet<String>, errors: &mut Vec<String>) {
    let Ok(entries) = fs::read_dir(shards_dir) else {
        errors.push(format!(
            "API baseline shards directory {} does not exist or cannot be read",
            shards_dir.display()
        ));
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if !listed.contains(stem) {
            errors.push(format!(
                "Unlisted orphan API baseline shard {} is absent from api_baseline.json manifest",
                path.display()
            ));
        }
    }
}

fn load_v2_strict(
    manifest_path: &Path,
    manifest: &BaselineManifest,
) -> Result<BTreeMap<String, Vec<ApiItem>>, Vec<String>> {
    if manifest.format_version != FORMAT_VERSION {
        return Err(vec![format!(
            "Unsupported format_version {} in {} (expected {FORMAT_VERSION})",
            manifest.format_version,
            manifest_path.display()
        )]);
    }
    let shards_dir =
        resolve_shards_dir(manifest_path, &manifest.shards_dir).map_err(|e| vec![e])?;
    let mut errors = Vec::new();
    let mut merged = BTreeMap::new();
    let mut listed = BTreeSet::new();
    for krate in &manifest.crates {
        if !listed.insert(krate.clone()) {
            errors.push(format!(
                "Duplicate crate '{krate}' in {}",
                manifest_path.display()
            ));
            continue;
        }
        if let Err(err) = load_single_shard(&shards_dir, krate, &mut merged) {
            errors.push(err);
        }
    }
    check_unlisted_shards(&shards_dir, &listed, &mut errors);
    if errors.is_empty() {
        Ok(merged)
    } else {
        Err(errors)
    }
}

/// Loads `api_baseline.json` (v2 sharded manifest or legacy v1 flat map), failing closed on corruption.
pub(crate) fn load_baseline_strict(
    manifest_path: &Path,
) -> Result<BTreeMap<String, Vec<ApiItem>>, Vec<String>> {
    let raw = fs::read_to_string(manifest_path).map_err(|err| {
        vec![format!(
            "Failed to read API baseline {}: {err}",
            manifest_path.display()
        )]
    })?;
    let val: serde_json::Value = serde_json::from_str(&raw).map_err(|err| {
        vec![format!(
            "Malformed JSON in {}: {err}",
            manifest_path.display()
        )]
    })?;
    if val.get("format_version").is_some() {
        let manifest: BaselineManifest = serde_json::from_value(val).map_err(|err| {
            vec![format!(
                "Malformed v2 manifest in {}: {err}",
                manifest_path.display()
            )]
        })?;
        return load_v2_strict(manifest_path, &manifest);
    }
    serde_json::from_value(val).map_err(|err| {
        vec![format!(
            "Malformed legacy v1 API baseline in {}: {err}",
            manifest_path.display()
        )]
    })
}

/// Best-effort loader used by `regenerate-baseline` when initializing or repairing shards.
pub(crate) fn load_baseline_lenient(manifest_path: &Path) -> BTreeMap<String, Vec<ApiItem>> {
    let Ok(raw) = fs::read_to_string(manifest_path) else {
        return BTreeMap::new();
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return BTreeMap::new();
    };
    if val.get("format_version").is_some() {
        let Ok(manifest) = serde_json::from_value::<BaselineManifest>(val) else {
            return BTreeMap::new();
        };
        let Ok(shards_dir) = resolve_shards_dir(manifest_path, &manifest.shards_dir) else {
            return BTreeMap::new();
        };
        let mut merged = BTreeMap::new();
        for krate in &manifest.crates {
            let _ = load_single_shard(&shards_dir, krate, &mut merged);
        }
        return merged;
    }
    serde_json::from_value(val).unwrap_or_default()
}
