use super::*;

#[test]
fn markdown_facade_import_check_allows_hidden_shims_and_rejects_visible_internal_imports() {
    let clean = "```toml\ndomain_applied = \"0.4\"\n```\n\n```rust\n# use domain_applied::__doctest_facade as oxidizemath;\nuse oxidizemath::applied::battery_degradation::PowerLawModel;\n```\n";
    assert!(check_markdown_facade_imports(Path::new("guide.md"), clean).is_empty());

    let dirty = "```rust\nuse domain_applied::applied::battery_degradation::PowerLawModel;\n```\n";
    let violations = check_markdown_facade_imports(Path::new("guide.md"), dirty);
    assert_eq!(violations.len(), 1);
    assert!(violations[0].contains("domain_applied"));

    let rustdoc_dirty = "//! ```rust\n//! use pure_math::pure_math::number_theory;\n//! ```\n";
    assert_eq!(
        check_rustdoc_facade_imports(Path::new("lib.rs"), rustdoc_dirty).len(),
        1
    );
    assert!(
        check_rustdoc_facade_imports_for_crate(
            Path::new("lib.rs"),
            rustdoc_dirty,
            Some("pure_math")
        )
        .is_empty()
    );
    assert_eq!(
        check_rustdoc_facade_imports_for_crate(
            Path::new("lib.rs"),
            rustdoc_dirty,
            Some("domain_ai")
        )
        .len(),
        1
    );
    assert!(
        check_example_facade_imports(
            Path::new("demo.rs"),
            "use oxidizemath::nalgebra::DMatrix;\n"
        )
        .is_empty()
    );
    assert_eq!(
        check_example_facade_imports(Path::new("demo.rs"), "use nalgebra::DMatrix;\n").len(),
        1
    );
}

fn write_fixture_files(root: &Path, files: &[(&str, &str)]) {
    for &(rel, body) in files {
        let path = root.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, body).unwrap();
    }
}

#[test]
fn rustdoc_self_crate_and_adr_exclusion_work_end_to_end() {
    let dir = crate::utils::test_utils::create_temp_test_dir("facade_import_hygiene");
    write_fixture_files(
        &dir,
        &[
            (
                "Cargo.toml",
                "[workspace]\nmembers = [\"crates/01_pure/pure_math\", \"crates/03_domains/domain_ai\", \"apps/oxidize-cli\"]\n",
            ),
            (
                "crates/01_pure/pure_math/Cargo.toml",
                "[package]\nname = \"pure_math\"\nversion = \"0.5.0\"\n[package.metadata.oxidize]\ntier = \"01_pure\"\nrelease_role = \"release\"\nfacade_role = \"domain\"\nfacade_module = \"pure_math\"\n",
            ),
            (
                "crates/03_domains/domain_ai/Cargo.toml",
                "[package]\nname = \"domain_ai\"\nversion = \"0.5.0\"\n[package.metadata.oxidize]\ntier = \"03_domains\"\nrelease_role = \"release\"\nfacade_role = \"domain\"\nfacade_module = \"ai\"\n",
            ),
            (
                "apps/oxidize-cli/Cargo.toml",
                "[package]\nname = \"oxidize-cli\"\nversion = \"0.5.0\"\n[package.metadata.oxidize]\ntier = \"apps\"\nrelease_role = \"release\"\nfacade_role = \"none\"\n",
            ),
            (
                "docs/adr/0001-legacy.md",
                "```rust\nuse domain_ai::ai::transformer::Encoder;\n```\n",
            ),
            (
                "docs/architecture/guide.md",
                "```rust\nuse domain_climate::climate::cera::Cera;\n```\n",
            ),
            (
                "crates/01_pure/pure_math/src/lib.rs",
                "//! ```rust\n//! use pure_math::pure_math::number_theory;\n//! ```\n",
            ),
            (
                "crates/03_domains/domain_ai/src/lib.rs",
                "//! ```rust\n//! use domain_ai::ai::transformer::Encoder;\n//! use pure_math::pure_math::number_theory;\n//! ```\n",
            ),
            (
                "apps/oxidize-cli/examples/demo.rs",
                "use nalgebra::DMatrix;\nfn main() {}\n",
            ),
        ],
    );

    let violations = audit_facade_import_hygiene(&dir);
    assert_eq!(violations.len(), 3, "Violations: {violations:?}");
    assert!(!violations.iter().any(|v| v.contains("0001-legacy.md")));
    assert!(
        !violations
            .iter()
            .any(|v| v.contains("pure_math/src/lib.rs"))
    );
    assert!(!violations.iter().any(|v| v.contains("`domain_ai`")));
    let _ = fs::remove_dir_all(&dir);
}
