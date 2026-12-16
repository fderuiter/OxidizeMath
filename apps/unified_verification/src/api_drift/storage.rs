use super::ApiItem;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub(crate) const SHARDS_DIR_NAME: &str = "api_baseline";
pub(crate) const BASELINE_FORMAT_VERSION: u32 = 3;

#[derive(Serialize, Deserialize)]
struct SubmoduleShardFile {
    format_version: u32,
    apis: BTreeMap<String, Vec<ApiItem>>,
}

fn sanitize_key(raw: &str, fallback: &str) -> String {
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
    sanitize_key(raw, "workspace")
}

/// Derives a deterministic `(crate_key, submod_key)` pair for `api_baseline/<crate>/<submod>.json`.
pub(crate) fn submod_key_for_entry(entry_key: &str) -> (String, String) {
    let crate_key = shard_key_for_entry(entry_key);
    let rel_after_src = if let Some((_, rel)) = entry_key.split_once(':') {
        rel.trim().trim_start_matches("./")
    } else {
        entry_key.trim().trim_start_matches("./")
    };
    let after_src = rel_after_src
        .strip_prefix("src/")
        .or_else(|| rel_after_src.split_once("/src/").map(|(_, rest)| rest))
        .unwrap_or(rel_after_src);
    let mut segs: Vec<&str> = after_src.split('/').filter(|s| !s.is_empty()).collect();
    if let Some(last) = segs.last_mut() {
        *last = last.strip_suffix(".rs").unwrap_or(last);
    }
    let domain_alias = crate_key.strip_prefix("domain_").unwrap_or(&crate_key);
    let raw_submod =
        if segs.len() >= 2 && (segs[0] == crate_key || segs[0] == domain_alias) && segs[1] != "mod"
        {
            segs[1]
        } else {
            segs.first().copied().unwrap_or("lib")
        };
    (crate_key, sanitize_key(raw_submod, "lib"))
}

fn prune_stale_shards(
    shards_dir: &Path,
    active_shards: &BTreeSet<(String, String)>,
) -> Result<(), String> {
    let active_crates: BTreeSet<&str> = active_shards.iter().map(|(c, _)| c.as_str()).collect();
    let entries = fs::read_dir(shards_dir)
        .map_err(|err| format!("Failed to read {}: {err}", shards_dir.display()))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("json") {
            fs::remove_file(&path).map_err(|err| {
                format!("Failed to remove legacy shard {}: {err}", path.display())
            })?;
            continue;
        }
        if !path.is_dir() {
            continue;
        }
        let crate_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        if !active_crates.contains(crate_name.as_str()) {
            fs::remove_dir_all(&path).map_err(|err| {
                format!("Failed to remove stale shard dir {}: {err}", path.display())
            })?;
            continue;
        }
        prune_crate_submod_dir(&path, &crate_name, active_shards)?;
    }
    Ok(())
}

fn prune_crate_submod_dir(
    crate_dir: &Path,
    crate_name: &str,
    active_shards: &BTreeSet<(String, String)>,
) -> Result<(), String> {
    let entries = fs::read_dir(crate_dir)
        .map_err(|err| format!("Failed to read {}: {err}", crate_dir.display()))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        if !active_shards.contains(&(crate_name.to_string(), stem)) {
            fs::remove_file(&path)
                .map_err(|err| format!("Failed to remove stale shard {}: {err}", path.display()))?;
        }
    }
    Ok(())
}

/// Writes `format_version = 3` per-submodule shards under `shards_dir` (`api_baseline/<crate>/<submod>.json`)
/// and prunes stale submodule shards and legacy flat `<crate>.json` files.
pub(crate) fn write_sharded_baseline(
    shards_dir: &Path,
    apis: &BTreeMap<String, Vec<ApiItem>>,
) -> Result<(), Vec<String>> {
    let mut grouped: BTreeMap<(String, String), BTreeMap<String, Vec<ApiItem>>> = BTreeMap::new();
    for (entry_key, items) in apis {
        grouped
            .entry(submod_key_for_entry(entry_key))
            .or_default()
            .insert(entry_key.clone(), items.clone());
    }
    fs::create_dir_all(shards_dir)
        .map_err(|err| vec![format!("Failed to create {}: {err}", shards_dir.display())])?;

    let mut active = BTreeSet::new();
    for ((krate, submod), shard_map) in grouped {
        let crate_dir = shards_dir.join(&krate);
        fs::create_dir_all(&crate_dir)
            .map_err(|err| vec![format!("Failed to create {}: {err}", crate_dir.display())])?;
        let shard_path = crate_dir.join(format!("{submod}.json"));
        let envelope = SubmoduleShardFile {
            format_version: BASELINE_FORMAT_VERSION,
            apis: shard_map,
        };
        let shard_json = serde_json::to_string_pretty(&envelope)
            .map_err(|err| vec![format!("Failed to serialize shard {krate}/{submod}: {err}")])?;
        fs::write(&shard_path, format!("{shard_json}\n"))
            .map_err(|err| vec![format!("Failed to write {}: {err}", shard_path.display())])?;
        active.insert((krate, submod));
    }
    prune_stale_shards(shards_dir, &active).map_err(|e| vec![e])?;
    Ok(())
}

fn load_single_submodule_shard(
    shards_dir: &Path,
    krate: &str,
    submod: &str,
    out: &mut BTreeMap<String, Vec<ApiItem>>,
) -> Result<(), String> {
    let shard_path = shards_dir.join(krate).join(format!("{submod}.json"));
    let raw = fs::read_to_string(&shard_path).map_err(|err| {
        format!(
            "Missing or unreadable API baseline shard {}: {err}",
            shard_path.display()
        )
    })?;
    let parsed: SubmoduleShardFile = serde_json::from_str(&raw).map_err(|err| {
        format!(
            "Malformed API baseline shard {}: {err}",
            shard_path.display()
        )
    })?;
    if parsed.format_version != BASELINE_FORMAT_VERSION {
        return Err(format!(
            "Unsupported API baseline shard format_version {} in {} (expected {})",
            parsed.format_version,
            shard_path.display(),
            BASELINE_FORMAT_VERSION
        ));
    }
    for (entry_key, items) in parsed.apis {
        let (owner_crate, owner_submod) = submod_key_for_entry(&entry_key);
        if owner_crate != krate || owner_submod != submod {
            return Err(format!(
                "Shard {} contains mismatched entry '{}' (expected '{}/{}')",
                shard_path.display(),
                entry_key,
                owner_crate,
                owner_submod
            ));
        }
        out.insert(entry_key, items);
    }
    Ok(())
}

fn check_orphan_shards(
    shards_dir: &Path,
    expected: &BTreeSet<(String, String)>,
    errors: &mut Vec<String>,
) {
    let Ok(entries) = fs::read_dir(shards_dir) else {
        errors.push(format!(
            "API baseline shards directory {} does not exist or cannot be read",
            shards_dir.display()
        ));
        return;
    };
    let expected_crates: BTreeSet<&str> = expected.iter().map(|(c, _)| c.as_str()).collect();
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("json") {
            errors.push(format!(
                "Unlisted orphan API baseline shard {} (expected format_version = {} `<crate>/<submod>.json` layout)",
                path.display(),
                BASELINE_FORMAT_VERSION
            ));
            continue;
        }
        if !path.is_dir() {
            continue;
        }
        let crate_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        if !expected_crates.contains(crate_name.as_str()) {
            errors.push(format!(
                "Unlisted orphan API baseline crate directory {} does not match any discovered workspace library crate",
                path.display()
            ));
            continue;
        }
        check_orphan_submod_files(&path, &crate_name, expected, errors);
    }
}

fn check_orphan_submod_files(
    crate_dir: &Path,
    crate_name: &str,
    expected: &BTreeSet<(String, String)>,
    errors: &mut Vec<String>,
) {
    let Ok(entries) = fs::read_dir(crate_dir) else {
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
            .unwrap_or_default()
            .to_string();
        if !expected.contains(&(crate_name.to_string(), stem)) {
            errors.push(format!(
                "Unlisted orphan API baseline shard {} does not match any discovered submodule",
                path.display()
            ));
        }
    }
}

/// Loads all `format_version = 3` per-submodule JSON shards under `shards_dir`, failing closed on
/// missing shards, wrong format versions, malformed JSON, cross-shard entries, or orphan files.
pub(crate) fn load_baseline_shards_strict(
    shards_dir: &Path,
    expected_shards: &BTreeSet<(String, String)>,
) -> Result<BTreeMap<String, Vec<ApiItem>>, Vec<String>> {
    if !shards_dir.is_dir() {
        return Err(vec![format!(
            "API baseline shards directory {} does not exist",
            shards_dir.display()
        )]);
    }
    let mut errors = Vec::new();
    let mut merged = BTreeMap::new();
    for (krate, submod) in expected_shards {
        if let Err(err) = load_single_submodule_shard(shards_dir, krate, submod, &mut merged) {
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

fn parse_lenient_shard_file(path: &Path, out: &mut BTreeMap<String, Vec<ApiItem>>) {
    let Ok(raw) = fs::read_to_string(path) else {
        return;
    };
    if let Ok(v3) = serde_json::from_str::<SubmoduleShardFile>(&raw) {
        out.extend(v3.apis);
    } else if let Ok(v2) = serde_json::from_str::<BTreeMap<String, Vec<ApiItem>>>(&raw) {
        out.extend(v2);
    }
}

/// Best-effort loader scanning both `format_version = 3` `<crate>/<submod>.json` shards and
/// legacy flat `<crate>.json` shards for `regenerate-baseline`.
pub(crate) fn load_baseline_shards_lenient(shards_dir: &Path) -> BTreeMap<String, Vec<ApiItem>> {
    let Ok(entries) = fs::read_dir(shards_dir) else {
        return BTreeMap::new();
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    let mut merged = BTreeMap::new();
    for path in paths {
        if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("json") {
            parse_lenient_shard_file(&path, &mut merged);
        } else if path.is_dir()
            && let Ok(sub_entries) = fs::read_dir(&path)
        {
            let mut sub_paths: Vec<PathBuf> = sub_entries.flatten().map(|e| e.path()).collect();
            sub_paths.sort();
            for sub in sub_paths {
                if sub.is_file() && sub.extension().and_then(|e| e.to_str()) == Some("json") {
                    parse_lenient_shard_file(&sub, &mut merged);
                }
            }
        }
    }
    merged
}
