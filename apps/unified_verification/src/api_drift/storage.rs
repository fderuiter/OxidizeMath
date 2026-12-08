use super::ApiItem;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub(crate) const SHARDS_DIR_NAME: &str = "api_baseline";
pub(crate) const BASELINE_FORMAT_VERSION: u32 = 3;

#[derive(Serialize, Deserialize)]
struct ShardEnvelope {
    format_version: u32,
    entries: BTreeMap<String, Vec<ApiItem>>,
}

fn sanitize_segment(raw: &str, fallback: &str) -> String {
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
        fallback.to_string()
    } else {
        sanitized
    }
}

fn split_entry_crate_and_rel(entry_key: &str) -> (&str, &str) {
    if let Some((pkg, rel)) = entry_key.split_once(':') {
        return (pkg.trim(), rel.trim());
    }
    let norm = entry_key.trim().trim_start_matches("./");
    let without_crates = norm.strip_prefix("crates/").unwrap_or(norm);
    if let Some((before_src, after_src)) = without_crates.split_once("/src/") {
        let krate = before_src.rsplit('/').next().unwrap_or(before_src);
        return (krate, after_src);
    }
    let krate = without_crates.split('/').next().unwrap_or(without_crates);
    (krate, "")
}

/// Derives a deterministic `<crate>/<submod>` shard key from a baseline map key.
pub(crate) fn shard_key_for_entry(entry_key: &str) -> String {
    let (raw_crate, raw_rel) = split_entry_crate_and_rel(entry_key);
    let krate = sanitize_segment(raw_crate, "workspace");
    let rel_after_src = raw_rel.strip_prefix("src/").unwrap_or(raw_rel);
    let segs: Vec<&str> = rel_after_src.split('/').filter(|s| !s.is_empty()).collect();
    let domain_ns = krate.strip_prefix("domain_").unwrap_or(&krate);
    let raw_submod = if segs.len() >= 2 && segs[0] == domain_ns {
        if segs[1] == "mod.rs" {
            domain_ns
        } else {
            segs[1].strip_suffix(".rs").unwrap_or(segs[1])
        }
    } else if let Some(first) = segs.first() {
        first.strip_suffix(".rs").unwrap_or(first)
    } else {
        "lib"
    };
    let submod = sanitize_segment(raw_submod, "lib");
    format!("{krate}/{submod}")
}

fn collect_json_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect_json_files_recursive(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("json") {
            out.push(path);
        }
    }
}

fn relative_shard_key(shards_dir: &Path, path: &Path) -> Option<String> {
    let rel = path.strip_prefix(shards_dir).ok()?;
    let rel_str = rel.to_string_lossy().replace('\\', "/");
    rel_str.strip_suffix(".json").map(str::to_string)
}

fn prune_empty_subdirs(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            prune_empty_subdirs(&path);
            if fs::read_dir(&path)
                .map(|mut it| it.next().is_none())
                .unwrap_or(false)
            {
                let _ = fs::remove_dir(&path);
            }
        }
    }
}

fn prune_stale_shards(shards_dir: &Path, active_shards: &BTreeSet<String>) -> Result<(), String> {
    let mut existing = Vec::new();
    collect_json_files_recursive(shards_dir, &mut existing);
    for path in existing {
        let Some(rel_key) = relative_shard_key(shards_dir, &path) else {
            continue;
        };
        if !active_shards.contains(&rel_key) {
            fs::remove_file(&path)
                .map_err(|err| format!("Failed to remove stale shard {}: {err}", path.display()))?;
        }
    }
    prune_empty_subdirs(shards_dir);
    Ok(())
}

/// Writes `format_version = 3` per-submodule JSON shards under `shards_dir`
/// (`api_baseline/<crate>/<submod>.json`) and prunes stale shards and empty directories.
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
    for (shard_key, shard_map) in grouped {
        active.insert(shard_key.clone());
        let shard_path = shards_dir.join(format!("{shard_key}.json"));
        if let Some(parent) = shard_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| vec![format!("Failed to create {}: {err}", parent.display())])?;
        }
        let envelope = ShardEnvelope {
            format_version: BASELINE_FORMAT_VERSION,
            entries: shard_map,
        };
        let shard_json = serde_json::to_string_pretty(&envelope)
            .map_err(|err| vec![format!("Failed to serialize shard {shard_key}: {err}")])?;
        fs::write(&shard_path, format!("{shard_json}\n"))
            .map_err(|err| vec![format!("Failed to write {}: {err}", shard_path.display())])?;
    }
    prune_stale_shards(shards_dir, &active).map_err(|e| vec![e])?;
    Ok(())
}

fn load_single_shard(
    shards_dir: &Path,
    shard_key: &str,
    out: &mut BTreeMap<String, Vec<ApiItem>>,
) -> Result<(), String> {
    let shard_path = shards_dir.join(format!("{shard_key}.json"));
    let raw = fs::read_to_string(&shard_path).map_err(|err| {
        format!(
            "Missing or unreadable API baseline shard {}: {err}",
            shard_path.display()
        )
    })?;
    let envelope: ShardEnvelope = serde_json::from_str(&raw).map_err(|err| {
        format!(
            "Malformed API baseline shard {} (expected format_version = {BASELINE_FORMAT_VERSION}): {err}",
            shard_path.display()
        )
    })?;
    if envelope.format_version != BASELINE_FORMAT_VERSION {
        return Err(format!(
            "Unsupported API baseline shard format_version {} in {} (expected {BASELINE_FORMAT_VERSION})",
            envelope.format_version,
            shard_path.display()
        ));
    }
    for (entry_key, items) in envelope.entries {
        let owner = shard_key_for_entry(&entry_key);
        if owner != shard_key {
            return Err(format!(
                "Shard {} contains mismatched entry '{}' (expected shard '{}')",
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
    if !shards_dir.is_dir() {
        errors.push(format!(
            "API baseline shards directory {} does not exist or cannot be read",
            shards_dir.display()
        ));
        return;
    }
    let mut paths = Vec::new();
    collect_json_files_recursive(shards_dir, &mut paths);
    for path in paths {
        let Some(rel_key) = relative_shard_key(shards_dir, &path) else {
            continue;
        };
        if !expected.contains(&rel_key) {
            errors.push(format!(
                "Unlisted orphan API baseline shard {} does not match any discovered workspace submodule",
                path.display()
            ));
        }
    }
}

/// Loads all `format_version = 3` per-submodule shards under `shards_dir` against `expected_shards`,
/// failing closed on missing shards, malformed/version-mismatched JSON, cross-shard entries, or orphans.
pub(crate) fn load_baseline_shards_strict(
    shards_dir: &Path,
    expected_shards: &BTreeSet<String>,
) -> Result<BTreeMap<String, Vec<ApiItem>>, Vec<String>> {
    if !shards_dir.is_dir() {
        return Err(vec![format!(
            "API baseline shards directory {} does not exist",
            shards_dir.display()
        )]);
    }
    let mut errors = Vec::new();
    let mut merged = BTreeMap::new();
    for shard_key in expected_shards {
        if let Err(err) = load_single_shard(shards_dir, shard_key, &mut merged) {
            errors.push(err);
        }
    }
    check_orphan_shards(shards_dir, expected_shards, &mut errors);
    if errors.is_empty() {
        Ok(merged)
    } else {
        Err(errors)
    }
}

/// Best-effort loader scanning all `*.json` shards under `shards_dir` (both v3 `<crate>/<submod>.json`
/// and legacy v2 `<crate>.json`) for `regenerate-baseline`.
pub(crate) fn load_baseline_shards_lenient(shards_dir: &Path) -> BTreeMap<String, Vec<ApiItem>> {
    let mut paths = Vec::new();
    collect_json_files_recursive(shards_dir, &mut paths);
    let mut merged = BTreeMap::new();
    for path in paths {
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        if let Ok(envelope) = serde_json::from_str::<ShardEnvelope>(&raw) {
            merged.extend(envelope.entries);
        } else if let Ok(legacy) = serde_json::from_str::<BTreeMap<String, Vec<ApiItem>>>(&raw) {
            merged.extend(legacy);
        }
    }
    merged
}
