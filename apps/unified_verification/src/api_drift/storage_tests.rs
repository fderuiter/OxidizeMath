use super::storage::{
    BaselineManifest, FORMAT_VERSION, SHARDS_DIR_NAME, load_baseline_strict, write_sharded_baseline,
};
use super::*;
use crate::utils::test_utils::TempTestDir;

fn write_test_file(root: &Path, rel: &str, content: &str) {
    let path = root.join(rel);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, content).unwrap();
}

#[test]
fn test_regenerate_writes_v2_manifest_and_prunes_removed_crate_shards() {
    let ws = TempTestDir::new("api_baseline_shards_prune");
    write_test_file(
        &ws,
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/alpha\", \"crates/beta\"]\n",
    );
    for name in ["alpha", "beta"] {
        write_test_file(
            &ws,
            &format!("crates/{name}/Cargo.toml"),
            &format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n"),
        );
        write_test_file(
            &ws,
            &format!("crates/{name}/src/lib.rs"),
            &format!("pub fn {name}_fn(x: f64) -> f64 {{ x }}\n"),
        );
    }

    regenerate_baseline_in_dir(&ws, false).unwrap();
    let manifest_path = resolve_baseline_path(&ws);
    let raw_manifest = fs::read_to_string(&manifest_path).unwrap();
    let manifest: BaselineManifest = serde_json::from_str(&raw_manifest).unwrap();
    assert_eq!(manifest.format_version, FORMAT_VERSION);
    assert_eq!(manifest.shards_dir, SHARDS_DIR_NAME);
    assert_eq!(
        manifest.crates,
        vec!["alpha".to_string(), "beta".to_string()]
    );

    let shards_dir = manifest_path.parent().unwrap().join(SHARDS_DIR_NAME);
    assert!(shards_dir.join("alpha.json").is_file());
    assert!(shards_dir.join("beta.json").is_file());

    fs::remove_dir_all(ws.join("crates/beta")).unwrap();
    write_test_file(
        &ws,
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/alpha\"]\n",
    );
    regenerate_baseline_in_dir(&ws, false).unwrap();
    assert!(shards_dir.join("alpha.json").is_file());
    assert!(!shards_dir.join("beta.json").exists());

    let loaded = load_baseline_strict(&manifest_path).unwrap();
    assert!(loaded.contains_key("alpha:src/lib.rs"));
    assert!(!loaded.contains_key("beta:src/lib.rs"));
}

#[test]
fn test_strict_loader_rejects_missing_listed_and_unlisted_orphan_shards() {
    let dir = TempTestDir::new("api_baseline_strict_shards");
    let manifest_path = dir.join("api_baseline.json");
    let mut apis = BTreeMap::new();
    apis.insert(
        "alpha:src/lib.rs".to_string(),
        vec![ApiItem {
            signature: "pub fn solve ()".to_string(),
            deprecation_expires: None,
        }],
    );
    write_sharded_baseline(&manifest_path, &apis).unwrap();
    assert_eq!(load_baseline_strict(&manifest_path).unwrap(), apis);

    let shards_dir = dir.join(SHARDS_DIR_NAME);
    fs::write(shards_dir.join("orphan.json"), "{}\n").unwrap();
    let orphan_err = load_baseline_strict(&manifest_path).unwrap_err().join("\n");
    assert!(orphan_err.contains("Unlisted orphan API baseline shard"));

    fs::remove_file(shards_dir.join("orphan.json")).unwrap();
    fs::remove_file(shards_dir.join("alpha.json")).unwrap();
    let missing_err = load_baseline_strict(&manifest_path).unwrap_err().join("\n");
    assert!(missing_err.contains("Missing or unreadable API baseline shard"));
}

#[test]
fn test_strict_loader_rejects_cross_crate_entry_and_supports_legacy_v1_map() {
    let dir = TempTestDir::new("api_baseline_cross_and_v1");
    let manifest_path = dir.join("api_baseline.json");
    let mut apis = BTreeMap::new();
    apis.insert(
        "alpha:src/lib.rs".to_string(),
        vec![ApiItem {
            signature: "pub fn ok ()".to_string(),
            deprecation_expires: None,
        }],
    );
    write_sharded_baseline(&manifest_path, &apis).unwrap();

    let mut mismatched = BTreeMap::new();
    mismatched.insert(
        "beta:src/lib.rs".to_string(),
        vec![ApiItem {
            signature: "pub fn wrong_shard ()".to_string(),
            deprecation_expires: None,
        }],
    );
    fs::write(
        dir.join(SHARDS_DIR_NAME).join("alpha.json"),
        serde_json::to_string_pretty(&mismatched).unwrap(),
    )
    .unwrap();
    let mismatch_err = load_baseline_strict(&manifest_path).unwrap_err().join("\n");
    assert!(mismatch_err.contains("mismatched entry"));

    let v1_path = dir.join("legacy_v1.json");
    fs::write(&v1_path, serde_json::to_string_pretty(&apis).unwrap()).unwrap();
    assert_eq!(load_baseline_strict(&v1_path).unwrap(), apis);
}
