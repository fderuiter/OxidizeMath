use super::AstCache;

#[test]
fn normalize_key_collapses_dot_and_parent_segments() {
    assert_eq!(
        AstCache::normalize_key("./crates/pure_math/src/../src/./lib.rs"),
        "crates/pure_math/src/lib.rs"
    );
    assert_eq!(
        AstCache::normalize_key("/app/OxidizeMath/crates/../crates/oxidize_core/src/lib.rs"),
        "/app/OxidizeMath/crates/oxidize_core/src/lib.rs"
    );
    assert_eq!(
        AstCache::normalize_key("crates\\domain_ai\\src\\.\\mod.rs"),
        "crates/domain_ai/src/mod.rs"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn get_or_load_fs_reuses_parsed_entry_across_equivalent_paths() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!(
        "oxidize_ast_cache_test_{}_{}",
        std::process::id(),
        id
    ));
    let sub = root.join("sub");
    std::fs::create_dir_all(&sub).expect("mkdir");
    let file = sub.join("sample.rs");
    std::fs::write(&file, "pub fn answer() -> i32 { 42 }\n").expect("write");

    let mut cache = AstCache::new();
    assert!(cache.get_or_load_fs(&file).is_some());
    let alias = sub.join("..").join("sub").join(".").join("sample.rs");
    assert!(cache.get_or_load_fs(&alias).is_some());
    assert_eq!(cache.parse_calls(), 1);
    assert_eq!(cache.len(), 1);
    let _ = std::fs::remove_dir_all(&root);
}
