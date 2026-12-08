use super::comment_scanner::{collect_cfg_test_line_ranges, count_added_core_code_lines};
use super::tests::{commit_file, git_in_test, init_temp_repo, stage_file};
use super::trigger_policy::{cargo_toml_runtime_tables_changed, is_core_path};
use super::{verify_records_in_dir, verify_records_in_dir_opts};
use std::fs;

const VALID_ADR: &str = "# ADR 20261205: Trigger Policy Test\n\n## Status\n\nAccepted\n";

const SIX_LINE_PROD_FN: &str = concat!(
    "pub fn compute_step(x: f64) -> f64 {\n",
    "    let a = x + 1.0;\n",
    "    let b = a * 2.0;\n",
    "    let c = b - 0.5;\n",
    "    c * c\n",
    "}\n",
);

const FIVE_LINE_PROD_FN: &str = concat!(
    "pub fn small_fix(x: f64) -> f64 {\n",
    "    let a = x + 1.0;\n",
    "    let b = a * 2.0;\n",
    "    b\n",
    "}\n",
);

#[test]
fn test_is_core_path_scopes_to_production_src_rs() {
    assert!(is_core_path("crates/01_pure/pure_math/src/lib.rs"));
    assert!(is_core_path("crates/04_bindings/oxidize_wasm/src/api.rs"));
    assert!(is_core_path("math_explorer/src/lib.rs"));
    assert!(is_core_path("apps/math_explorer_gui/src/app.rs"));

    // Excluded: tests, benches, READMEs, Cargo.toml, vendored egui_plot, tooling, *_tests.rs
    assert!(!is_core_path(
        "crates/01_pure/pure_math/tests/integration.rs"
    ));
    assert!(!is_core_path("crates/01_pure/pure_math/benches/perf.rs"));
    assert!(!is_core_path("crates/01_pure/pure_math/src/tests.rs"));
    assert!(!is_core_path(
        "crates/01_pure/pure_math/src/solver_tests.rs"
    ));
    assert!(!is_core_path("crates/04_bindings/oxidize_wasm/README.md"));
    assert!(!is_core_path("crates/01_pure/pure_math/Cargo.toml"));
    assert!(!is_core_path("crates/04_bindings/egui_plot/src/lib.rs"));
    assert!(!is_core_path(
        "crates/04_bindings/markdown_tests/src/lib.rs"
    ));
    assert!(!is_core_path("apps/xtask/src/main.rs"));
    assert!(!is_core_path("apps/unified_verification/src/records.rs"));
}

#[test]
fn test_cfg_test_items_excluded_while_cfg_not_test_counted() {
    let source = concat!(
        "pub fn prod() -> i32 {\n",
        "    1\n",
        "}\n",
        "#[cfg(not(test))]\n",
        "pub fn prod_only() -> i32 {\n",
        "    2\n",
        "}\n",
        "#[cfg(test)]\n",
        "mod tests {\n",
        "    #[test]\n",
        "    fn t1() {\n",
        "        assert_eq!(super::prod(), 1);\n",
        "    }\n",
        "}\n",
        "#[cfg(all(test, feature = \"std\"))]\n",
        "fn helper_for_tests() -> i32 {\n",
        "    42\n",
        "}\n",
    );

    let ranges = collect_cfg_test_line_ranges(source);
    assert_eq!(ranges, vec![(8, 14), (15, 18)]);

    let diff = concat!(
        "diff --git a/crates/pure_math/src/lib.rs b/crates/pure_math/src/lib.rs\n",
        "--- a/crates/pure_math/src/lib.rs\n",
        "+++ b/crates/pure_math/src/lib.rs\n",
        "@@ -3,0 +4,15 @@\n",
        "+#[cfg(not(test))]\n",
        "+pub fn prod_only() -> i32 {\n",
        "+    2\n",
        "+}\n",
        "+#[cfg(test)]\n",
        "+mod tests {\n",
        "+    #[test]\n",
        "+    fn t1() {\n",
        "+        assert_eq!(super::prod(), 1);\n",
        "+    }\n",
        "+}\n",
        "+#[cfg(all(test, feature = \"std\"))]\n",
        "+fn helper_for_tests() -> i32 {\n",
        "+    42\n",
        "+}\n",
    );
    // Only lines 4..=7 (`#[cfg(not(test))] pub fn prod_only() -> i32 { 2 }`) count = 4 lines.
    assert_eq!(
        count_added_core_code_lines(diff, |_| Some(source.to_string())),
        4
    );
}

#[test]
fn test_exempt_edits_pass_without_adr() {
    let dir = init_temp_repo();
    stage_file(
        &dir,
        "crates/01_pure/pure_math/Cargo.toml",
        "[package]\nname = \"pure_math\"\nversion = \"0.1.0\"\n\n[dependencies]\nnum = \"0.1\"\n",
    );
    let base = commit_file(
        &dir,
        "crates/01_pure/pure_math/src/lib.rs",
        "pub fn existing() -> i32 { 0 }\n",
        "seed crate",
    );
    git_in_test(&dir, &["checkout", "-b", "feature/exempt-edits"]);

    // 1. <= 5 production Rust lines + large #[cfg(test)] block
    let with_small_fix_and_tests = format!(
        "pub fn existing() -> i32 {{ 0 }}\n{FIVE_LINE_PROD_FN}\n#[cfg(test)]\nmod tests {{\n    #[test]\n    fn a() {{ assert_eq!(1, 1); }}\n    #[test]\n    fn b() {{ assert_eq!(2, 2); }}\n    #[test]\n    fn c() {{ assert_eq!(3, 3); }}\n}}\n"
    );
    stage_file(
        &dir,
        "crates/01_pure/pure_math/src/lib.rs",
        &with_small_fix_and_tests,
    );
    // 2. tests/*.rs, benches/*.rs, *_tests.rs, README.md, vendored egui_plot
    stage_file(
        &dir,
        "crates/01_pure/pure_math/tests/integration.rs",
        "#[test]\nfn it_works() {\n    let x = 1;\n    let y = 2;\n    let z = 3;\n    assert_eq!(x + y, z);\n}\n",
    );
    stage_file(
        &dir,
        "crates/01_pure/pure_math/benches/perf.rs",
        "fn bench_a() {\n    let a = 1;\n    let b = 2;\n    let c = 3;\n    let d = 4;\n    let _ = a + b + c + d;\n}\n",
    );
    stage_file(
        &dir,
        "crates/01_pure/pure_math/src/solver_tests.rs",
        "#[test]\nfn unit_a() {\n    let a = 1;\n    let b = 2;\n    let c = 3;\n    assert_eq!(a + b, c);\n}\n",
    );
    stage_file(
        &dir,
        "crates/04_bindings/oxidize_wasm/README.md",
        "# WASM SDK\n\nUpdated installation instructions.\n",
    );
    stage_file(
        &dir,
        "crates/04_bindings/egui_plot/src/lib.rs",
        SIX_LINE_PROD_FN,
    );
    // 3. [dev-dependencies] only in Cargo.toml
    stage_file(
        &dir,
        "crates/01_pure/pure_math/Cargo.toml",
        "[package]\nname = \"pure_math\"\nversion = \"0.1.0\"\n\n[dependencies]\nnum = \"0.1\"\n\n[dev-dependencies]\nproptest = \"1.6\"\n",
    );

    assert!(
        verify_records_in_dir_opts(&dir, None, None, true),
        "Exempt edits (<=5 prod lines, #[cfg(test)], tests/, benches/, README.md, egui_plot, [dev-dependencies]) must pass without ADR"
    );
    let head = commit_file(&dir, "NOTES.md", "commit exempt edits\n", "exempt commit");
    assert!(verify_records_in_dir(&dir, Some(&base), Some(&head)));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_structural_and_over_five_line_triggers_require_adr() {
    let dir = init_temp_repo();
    stage_file(
        &dir,
        "crates/01_pure/pure_math/Cargo.toml",
        "[package]\nname = \"pure_math\"\nversion = \"0.1.0\"\n\n[dependencies]\nnum = \"0.1\"\n",
    );
    let base = commit_file(&dir, "traceability.toml", "[crates]\n", "seed structural");
    git_in_test(&dir, &["checkout", "-b", "feature/triggers"]);

    // > 5 production Rust lines fails without ADR
    stage_file(
        &dir,
        "crates/01_pure/pure_math/src/lib.rs",
        SIX_LINE_PROD_FN,
    );
    assert!(!verify_records_in_dir_opts(&dir, None, None, true));
    git_in_test(&dir, &["reset", "--hard", &base]);

    // > 5 lines in apps/math_explorer_gui/src/ fails without ADR
    stage_file(&dir, "apps/math_explorer_gui/src/app.rs", SIX_LINE_PROD_FN);
    assert!(!verify_records_in_dir_opts(&dir, None, None, true));
    git_in_test(&dir, &["reset", "--hard", &base]);

    // api_baseline* shard fails without ADR
    stage_file(
        &dir,
        "apps/unified_verification/api_baseline/pure_math.json",
        "{\"items\":[]}\n",
    );
    assert!(!verify_records_in_dir_opts(&dir, None, None, true));
    git_in_test(&dir, &["reset", "--hard", &base]);

    // traceability.toml fails without ADR
    stage_file(
        &dir,
        "traceability.toml",
        "[crates]\npure_math = \"Certified\"\n",
    );
    assert!(!verify_records_in_dir_opts(&dir, None, None, true));
    git_in_test(&dir, &["reset", "--hard", &base]);

    // Runtime [dependencies] in Cargo.toml fails without ADR, then passes with ADR
    stage_file(
        &dir,
        "crates/01_pure/pure_math/Cargo.toml",
        "[package]\nname = \"pure_math\"\nversion = \"0.1.0\"\n\n[dependencies]\nnum = \"0.1\"\nlibm = \"0.2\"\n",
    );
    assert!(!verify_records_in_dir_opts(&dir, None, None, true));
    stage_file(&dir, "docs/adr/20261205-add-libm-dep.md", VALID_ADR);
    assert!(verify_records_in_dir_opts(&dir, None, None, true));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cargo_toml_runtime_table_comparison() {
    let base = "[package]\nname = \"demo\"\n[dependencies]\nfoo = \"1\"\n[dev-dependencies]\nbar = \"1\"\n";
    let dev_only = "[package]\nname = \"demo\"\n[dependencies]\nfoo = \"1\"\n[dev-dependencies]\nbar = \"2\"\nbaz = \"3\"\n";
    let runtime_dep = "[package]\nname = \"demo\"\n[dependencies]\nfoo = \"2\"\n[dev-dependencies]\nbar = \"1\"\n";
    let target_dep = "[package]\nname = \"demo\"\n[dependencies]\nfoo = \"1\"\n[target.'cfg(unix)'.dependencies]\nlibc = \"0.2\"\n";
    let target_dev = "[package]\nname = \"demo\"\n[dependencies]\nfoo = \"1\"\n[target.'cfg(unix)'.dev-dependencies]\nlibc = \"0.2\"\n";

    assert!(!cargo_toml_runtime_tables_changed(
        Some(base),
        Some(dev_only)
    ));
    assert!(!cargo_toml_runtime_tables_changed(
        Some(base),
        Some(target_dev)
    ));
    assert!(cargo_toml_runtime_tables_changed(
        Some(base),
        Some(runtime_dep)
    ));
    assert!(cargo_toml_runtime_tables_changed(
        Some(base),
        Some(target_dep)
    ));
}
