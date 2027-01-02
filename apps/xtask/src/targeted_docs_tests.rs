use super::{
    MARKDOWN_TESTS_PACKAGE, build_targeted_doc_args, build_targeted_doctest_args,
    discover_docs_embedding_crates,
};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn temp_workspace_dir(label: &str) -> PathBuf {
    env::temp_dir().join(format!(
        "xtask_targeted_docs_{label}_{}",
        std::process::id()
    ))
}

fn write_member_crate(root: &Path, member_rel: &str, pkg_name: &str, files: &[(&str, &str)]) {
    let member_dir = root.join(member_rel);
    fs::create_dir_all(member_dir.join("src")).expect("create member src dir");
    fs::write(
        member_dir.join("Cargo.toml"),
        format!("[package]\nname = \"{pkg_name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n"),
    )
    .expect("write member Cargo.toml");
    for (rel_src, content) in files {
        let full = member_dir.join(rel_src);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create parent dir");
        }
        fs::write(full, content).expect("write source file");
    }
}

#[test]
fn test_discover_docs_embedding_crates_in_workspace() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let discovered = discover_docs_embedding_crates(&ws_root)
        .expect("workspace discovery of docs-embedding crates must succeed");
    assert_eq!(
        discovered,
        vec![
            "domain_finance",
            "domain_physics",
            "domain_quantum",
            "engine_pde",
            "pure_math",
        ]
    );
}

fn populate_synthetic_workspace(dir: &Path) {
    fs::create_dir_all(dir.join("docs/math_specs/snippets")).unwrap();
    fs::write(dir.join("docs/math_specs/snippets/demo.md"), "# Demo\n").unwrap();
    fs::write(dir.join("docs/guide.md"), "# Guide\n").unwrap();

    let members: &[(&str, &str, &str, &str)] = &[
        (
            "crates/alpha",
            "alpha_crate",
            "src/sub/mod.rs",
            "#[doc = include_str!(\"../../../../docs/math_specs/snippets/demo.md\")]\npub fn f() {}\n",
        ),
        (
            "crates/beta",
            "beta_crate",
            "src/lib.rs",
            "#![doc = include_str!(\"../../../docs/guide.md\")]\n",
        ),
        (
            "crates/readme_only",
            "readme_only_crate",
            "src/lib.rs",
            "#![doc = include_str!(\"../README.md\")]\n",
        ),
        (
            "crates/raw_string_only",
            "raw_string_crate",
            "src/lib.rs",
            "pub const FIXTURE: &str = r#\"\n#[doc = include_str!(\"../../../docs/guide.md\")]\npub struct Fake;\n\"#;\npub const INLINE: &str = \"#[doc = include_str!(\\\"../../../docs/guide.md\\\")]\";\n",
        ),
        (
            "crates/escaped_path",
            "escaped_path_crate",
            "src/lib.rs",
            "#[doc = include_str!(\"../../../../../../docs/outside.md\")]\npub fn outside() {}\n",
        ),
        (
            "crates/markdown_tests",
            MARKDOWN_TESTS_PACKAGE,
            "src/lib.rs",
            "#[doc = include_str!(\"../../../docs/guide.md\")]\npub mod m {}\n",
        ),
    ];

    let member_list: Vec<String> = members
        .iter()
        .map(|(rel, _, _, _)| format!("    \"{rel}\","))
        .collect();
    fs::write(
        dir.join("Cargo.toml"),
        format!("[workspace]\nmembers = [\n{}\n]\n", member_list.join("\n")),
    )
    .unwrap();

    for &(rel, pkg, src_rel, src_body) in members {
        write_member_crate(dir, rel, pkg, &[(src_rel, src_body)]);
    }
}

#[test]
fn test_discover_docs_embedding_crates_synthetic_workspace() {
    let dir = temp_workspace_dir("synthetic");
    let _ = fs::remove_dir_all(&dir);
    populate_synthetic_workspace(&dir);

    let discovered = discover_docs_embedding_crates(&dir).expect("synthetic discovery");
    assert_eq!(discovered, vec!["alpha_crate", "beta_crate"]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_targeted_doc_and_doctest_cargo_args() {
    let crates = vec!["engine_pde".to_string(), "pure_math".to_string()];
    assert_eq!(
        build_targeted_doc_args(&crates),
        vec![
            "doc",
            "--no-deps",
            "--all-features",
            "-p",
            "engine_pde",
            "-p",
            "pure_math",
            "-p",
            "markdown_tests",
        ]
    );
    assert_eq!(
        build_targeted_doctest_args(&crates),
        vec![
            "test",
            "--doc",
            "--all-features",
            "-p",
            "engine_pde",
            "-p",
            "pure_math",
        ]
    );
}

#[test]
fn test_ci_preflight_docs_only_gates_contract() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let raw = fs::read_to_string(ws_root.join(".github/workflows/ci-preflight.yml"))
        .expect("read ci-preflight.yml")
        .replace("\r\n", "\n");
    let (_, preflight_docs) = raw
        .split_once("  preflight-docs:")
        .expect("preflight-docs job");
    let (preflight_docs, _) = preflight_docs
        .split_once("  preflight-nostd:")
        .expect("preflight-nostd job");

    for required in [
        "if: inputs.docs_only != 'true'\n        env: { RUSTDOCFLAGS: -D warnings }\n        run: cargo doc --workspace --no-deps --all-features",
        "if: inputs.docs_only != 'true'\n        run: cargo test --doc --workspace --all-features",
        "if: inputs.docs_only == 'true'\n        env:\n          BASE_SHA: ${{ inputs.base_sha }}\n          HEAD_SHA: ${{ inputs.head_sha }}\n        run: cargo run -p unified_verification -- verify-records",
        "if: inputs.docs_only == 'true'\n        run: cargo run -p unified_verification -- check-docs",
        "if: inputs.docs_only == 'true'\n        run: cargo run -p xtask -- check-targeted-docs",
    ] {
        assert!(
            preflight_docs.contains(required),
            "ci-preflight.yml preflight-docs missing expected block:\n{required}"
        );
    }
}
