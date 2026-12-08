use super::ApiItem;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub(crate) const SHARDS_DIR_NAME: &str = "api_baseline";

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

/// Writes per-crate JSON shards under `shards_dir` (`api_baseline/<crate>.json`) and prunes stale shards.
pub(crate) fn write_sharded_baseline(
    shards_dir: &Path,
    apis: &BTreeMap<String, Vec<ApiItem>>,
) -> Result<(), Vec<String>> {
    let mut grouped: BTreeMap<String, BTreeMap<String, Vec<ApiItem>>> = BTreeMap::new();
    for (entry_key, items) in apis {
        grouped
            .entry(shard_key_for_entry(entry_key))
            .or_default()
            .insert(entry_key.clone(), items.clone());
    }
    fs::create_dir_all(shards_dir)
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
    prune_stale_shards(shards_dir, &active).map_err(|e| vec![e])?;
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

fn check_orphan_shards(shards_dir: &Path, expected: &BTreeSet<String>, errors: &mut Vec<String>) {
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
        if !expected.contains(stem) {
            errors.push(format!(
                "Unlisted orphan API baseline shard {} does not match any discovered workspace library crate",
                path.display()
            ));
        }
    }
}

/// Loads all per-crate JSON shards under `shards_dir` against `expected_crates`, failing closed on
/// missing shards, malformed JSON, cross-crate entries, or orphan shard files.
pub(crate) fn load_baseline_shards_strict(
    shards_dir: &Path,
    expected_crates: &BTreeSet<String>,
) -> Result<BTreeMap<String, Vec<ApiItem>>, Vec<String>> {
    if !shards_dir.is_dir() {
        return Err(vec![format!(
            "API baseline shards directory {} does not exist",
            shards_dir.display()
        )]);
    }
    let mut errors = Vec::new();
    let mut merged = BTreeMap::new();
    for krate in expected_crates {
        if let Err(err) = load_single_shard(shards_dir, krate, &mut merged) {
            errors.push(err);
        }
    }
    check_orphan_shards(shards_dir, expected_crates, &mut errors);
    if errors.is_empty() {
        Ok(merged)
    } else {
        Err(errors)
    }
}

/// Best-effort loader scanning all `*.json` shards under `shards_dir` for `regenerate-baseline`.
pub(crate) fn load_baseline_shards_lenient(shards_dir: &Path) -> BTreeMap<String, Vec<ApiItem>> {
    let Ok(entries) = fs::read_dir(shards_dir) else {
        return BTreeMap::new();
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    let mut merged = BTreeMap::new();
    for path in paths {
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            let _ = load_single_shard(shards_dir, stem, &mut merged);
        }
    }
    merged
}
