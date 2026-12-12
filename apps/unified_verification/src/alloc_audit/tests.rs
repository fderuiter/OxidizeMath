use super::collect_alloc_audit_violations_in_dir;
use oxidize_traceability::traceability::AstCache;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};

static TEST_DIR_ID: AtomicUsize = AtomicUsize::new(0);

fn make_temp_workspace(label: &str) -> std::path::PathBuf {
    let id = TEST_DIR_ID.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "oxidize_alloc_audit_{label}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("crates/demo/src")).unwrap();
    fs::create_dir_all(dir.join("crates/demo/tests")).unwrap();
    fs::write(
        dir.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/demo\"]\n",
    )
    .unwrap();
    fs::write(
        dir.join("crates/demo/Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    dir
}

#[test]
fn rejects_test_calling_run_verified_without_global_allocator() {
    let ws = make_temp_workspace("missing_ga");
    fs::write(
        ws.join("crates/demo/src/lib.rs"),
        "#[verified]\npub fn add_one(x: f64) -> f64 { x + 1.0 }\n",
    )
    .unwrap();
    fs::write(
        ws.join("crates/demo/tests/bad_zero_alloc.rs"),
        "#[test]\nfn check() {\n    let _ = VerifiedEngine::run_verified(|| 1 + 1);\n}\n",
    )
    .unwrap();

    let mut cache = AstCache::new();
    let members = vec!["crates/demo".to_string()];
    let violations = collect_alloc_audit_violations_in_dir(&ws, &members, &mut cache);
    let _ = fs::remove_dir_all(&ws);

    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("Missing #[global_allocator]"));
    assert!(violations[0].contains("bad_zero_alloc.rs"));
}

#[test]
fn flags_unannotated_heap_allocs_and_allows_alloc_ok_and_error_strings() {
    let ws = make_temp_workspace("heap_alloc");
    fs::write(
        ws.join("crates/demo/src/lib.rs"),
        r#"
#[cfg(test)]
#[global_allocator]
static ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[verified]
pub fn bad_vec_builder(n: usize) -> Vec<f64> {
    vec![0.0; n]
}

#[verified(alloc_ok = "constructor")]
pub fn ok_vec_builder(n: usize) -> Vec<f64> {
    Vec::with_capacity(n)
}

#[verified]
pub fn zero_alloc_hot_path(xs: &mut [f64]) -> Result<(), String> {
    if xs.is_empty() {
        return Err("empty slice".to_string());
    }
    xs[0] += 1.0;
    Ok(())
}
"#,
    )
    .unwrap();
    fs::write(
        ws.join("crates/demo/tests/good_zero_alloc.rs"),
        r#"
#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn ok() {
    let _ = VerifiedEngine::run_verified(|| 2 + 2);
}
"#,
    )
    .unwrap();

    let mut cache = AstCache::new();
    let members = vec!["crates/demo".to_string()];
    let violations = collect_alloc_audit_violations_in_dir(&ws, &members, &mut cache);
    let _ = fs::remove_dir_all(&ws);

    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("bad_vec_builder"));
    assert!(violations[0].contains("vec![...]"));
}

const SIBLING_HEAP_FIXTURE: &str = r#"
#[verified]
pub fn bad_arena() {
    let _ = OwnedByteArena::from_layout(&layout);
}

#[verified]
pub fn bad_collect(xs: &[f64]) -> Vec<f64> {
    xs.iter().copied().collect()
}

#[verified]
pub fn bad_join(parts: &[&str]) -> String {
    parts.join(",")
}

#[verified]
pub fn bad_resize(buf: &mut Vec<f64>, n: usize) {
    buf.resize(n, 0.0);
}

#[verified]
pub fn bad_reserve(buf: &mut Vec<f64>, n: usize) {
    buf.reserve(n);
}

#[verified]
pub fn bad_ctor_path(opt: Option<&[f64]>) -> Option<DVector<f64>> {
    opt.map(DVector::from_column_slice)
}

#[verified]
pub fn ok_layout_bytes(n: usize) -> usize {
    let mut layout = ArenaLayout::new();
    let _ = layout.reserve::<f64>(n);
    layout.total_bytes()
}
"#;

#[test]
fn scans_sibling_path_modules_and_extended_heap_patterns() {
    let ws = make_temp_workspace("sibling_path_and_methods");
    fs::write(ws.join("crates/demo/src/lib.rs"), "mod parent;\n").unwrap();
    fs::write(
        ws.join("crates/demo/src/parent.rs"),
        "#[path = \"sibling_impl.rs\"]\nmod sibling;\n",
    )
    .unwrap();
    fs::write(
        ws.join("crates/demo/src/sibling_impl.rs"),
        SIBLING_HEAP_FIXTURE,
    )
    .unwrap();

    let mut cache = AstCache::new();
    let members = vec!["crates/demo".to_string()];
    let violations = collect_alloc_audit_violations_in_dir(&ws, &members, &mut cache);
    let _ = fs::remove_dir_all(&ws);

    assert_eq!(violations.len(), 6, "unexpected violations: {violations:?}");
    let expected = [
        ("bad_arena", "OwnedByteArena::from_layout"),
        ("bad_collect", ".collect()"),
        ("bad_join", ".join()"),
        ("bad_resize", ".resize()"),
        ("bad_reserve", ".reserve()"),
        ("bad_ctor_path", "DVector::from_column_slice"),
    ];
    for (func, pattern) in expected {
        assert!(
            violations
                .iter()
                .any(|v| v.contains(func) && v.contains(pattern)),
            "missing violation for {func} / {pattern}: {violations:?}"
        );
    }
}
