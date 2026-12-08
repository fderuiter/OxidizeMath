use super::storage::{
    BASELINE_FORMAT_VERSION, load_baseline_shards_lenient, load_baseline_shards_strict,
    shard_key_for_entry, write_sharded_baseline,
};
use super::*;
use crate::utils::test_utils::TempTestDir;
use std::collections::BTreeSet;

fn write_test_file(root: &Path, rel: &str, content: &str) {
    let path = root.join(rel);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, content).unwrap();
}

#[test]
fn test_shard_key_splits_domain_and_pure_math_by_top_level_submodule() {
    assert_eq!(shard_key_for_entry("pure_math:src/lib.rs"), "pure_math/lib");
    assert_eq!(
        shard_key_for_entry("pure_math:src/pure_math/algebra/group/braid.rs"),
        "pure_math/algebra"
    );
    assert_eq!(
        shard_key_for_entry("pure_math:src/pure_math/mod.rs"),
        "pure_math/pure_math"
    );
    assert_eq!(
        shard_key_for_entry("domain_physics:src/physics/quantum/orbitals.rs"),
        "domain_physics/quantum"
    );
    assert_eq!(
        shard_key_for_entry("engine_diffeq:src/fast_cv.rs"),
        "engine_diffeq/fast_cv"
    );
}

#[test]
fn test_regenerate_writes_v3_submodule_shards_and_prunes_stale_and_legacy_files() {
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
            &format!("pub mod sub;\npub fn {name}_fn(x: f64) -> f64 {{ x }}\n"),
        );
        write_test_file(
            &ws,
            &format!("crates/{name}/src/sub.rs"),
            &format!("pub fn {name}_sub() {{}}\n"),
        );
    }

    let shards_dir = resolve_baseline_shards_dir(&ws);
    fs::create_dir_all(&shards_dir).unwrap();
    fs::write(shards_dir.join("alpha.json"), "{}\n").unwrap();

    regenerate_baseline_in_dir(&ws, false).unwrap();
    assert!(shards_dir.join("alpha/lib.json").is_file());
    assert!(shards_dir.join("alpha/sub.json").is_file());
    assert!(shards_dir.join("beta/lib.json").is_file());
    assert!(!shards_dir.join("alpha.json").exists());
    assert!(
        !shards_dir
            .parent()
            .unwrap()
            .join("api_baseline.json")
            .exists(),
        "api_baseline.json must no longer be generated"
    );

    let raw_alpha = fs::read_to_string(shards_dir.join("alpha/lib.json")).unwrap();
    assert!(raw_alpha.contains(&format!("\"format_version\": {BASELINE_FORMAT_VERSION}")));

    fs::remove_dir_all(ws.join("crates/beta")).unwrap();
    write_test_file(
        &ws,
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/alpha\"]\n",
    );
    regenerate_baseline_in_dir(&ws, false).unwrap();
    assert!(shards_dir.join("alpha/lib.json").is_file());
    assert!(!shards_dir.join("beta").exists());

    let expected = BTreeSet::from(["alpha/lib".to_string(), "alpha/sub".to_string()]);
    let loaded = load_baseline_shards_strict(&shards_dir, &expected).unwrap();
    assert!(loaded.contains_key("alpha:src/lib.rs"));
    assert!(loaded.contains_key("alpha:src/sub.rs"));
    assert!(!loaded.contains_key("beta:src/lib.rs"));
}

#[test]
fn test_strict_loader_rejects_missing_orphan_and_wrong_version_shards() {
    let dir = TempTestDir::new("api_baseline_strict_shards");
    let shards_dir = dir.join("api_baseline");
    let mut apis = BTreeMap::new();
    apis.insert(
        "alpha:src/lib.rs".to_string(),
        vec![ApiItem {
            signature: "pub fn solve ()".to_string(),
            deprecation_expires: None,
        }],
    );
    write_sharded_baseline(&shards_dir, &apis).unwrap();
    let expected = BTreeSet::from(["alpha/lib".to_string()]);
    assert_eq!(
        load_baseline_shards_strict(&shards_dir, &expected).unwrap(),
        apis
    );

    fs::write(shards_dir.join("orphan.json"), "{}\n").unwrap();
    let orphan_err = load_baseline_shards_strict(&shards_dir, &expected)
        .unwrap_err()
        .join("\n");
    assert!(orphan_err.contains("Unlisted orphan API baseline shard"));
    fs::remove_file(shards_dir.join("orphan.json")).unwrap();

    fs::write(
        shards_dir.join("alpha/lib.json"),
        "{\"format_version\": 2, \"entries\": {}}\n",
    )
    .unwrap();
    let ver_err = load_baseline_shards_strict(&shards_dir, &expected)
        .unwrap_err()
        .join("\n");
    assert!(ver_err.contains("Unsupported API baseline shard format_version"));

    fs::remove_file(shards_dir.join("alpha/lib.json")).unwrap();
    let missing_err = load_baseline_shards_strict(&shards_dir, &expected)
        .unwrap_err()
        .join("\n");
    assert!(missing_err.contains("Missing or unreadable API baseline shard"));
}

#[test]
fn test_strict_loader_rejects_cross_shard_entry_and_lenient_loads_v2_and_v3() {
    let dir = TempTestDir::new("api_baseline_cross_crate");
    let shards_dir = dir.join("api_baseline");
    let mut apis = BTreeMap::new();
    apis.insert(
        "alpha:src/lib.rs".to_string(),
        vec![ApiItem {
            signature: "pub fn ok ()".to_string(),
            deprecation_expires: None,
        }],
    );
    write_sharded_baseline(&shards_dir, &apis).unwrap();
    assert_eq!(load_baseline_shards_lenient(&shards_dir), apis);

    fs::write(
        shards_dir.join("alpha/lib.json"),
        "{\"format_version\": 3, \"entries\": {\"beta:src/lib.rs\": [{\"signature\": \"pub fn wrong_shard ()\"}]}}\n",
    )
    .unwrap();
    let expected = BTreeSet::from(["alpha/lib".to_string()]);
    let mismatch_err = load_baseline_shards_strict(&shards_dir, &expected)
        .unwrap_err()
        .join("\n");
    assert!(mismatch_err.contains("mismatched entry"));
}
