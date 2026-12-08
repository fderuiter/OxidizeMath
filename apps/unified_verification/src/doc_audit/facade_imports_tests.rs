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

#[test]
fn tier1_and_tier3_rustdoc_permits_owning_crate_but_rejects_cross_crate_and_guides() {
    let pure_self = "//! ```rust\n//! use pure_math::pure_math::number_theory;\n//! ```\n";
    assert!(
        check_rustdoc_facade_imports(Path::new("crates/01_pure/pure_math/src/lib.rs"), pure_self)
            .is_empty()
    );

    let domain_self = "//! ```rust\n//! use domain_ai::ai::transformer::Encoder;\n//! ```\n";
    assert!(
        check_rustdoc_facade_imports(
            Path::new("crates/03_domains/domain_ai/src/lib.rs"),
            domain_self
        )
        .is_empty()
    );

    let domain_cross = "//! ```rust\n//! use domain_ai::ai::Encoder;\n//! use pure_math::pure_math::number_theory;\n//! ```\n";
    let cross_violations = check_rustdoc_facade_imports(
        Path::new("crates/03_domains/domain_ai/src/lib.rs"),
        domain_cross,
    );
    assert_eq!(cross_violations.len(), 1);
    assert!(cross_violations[0].contains("pure_math"));

    let guide_md = "```rust\nuse pure_math::pure_math::number_theory;\n```\n";
    assert_eq!(
        check_markdown_facade_imports(Path::new("crates/01_pure/pure_math/README.md"), guide_md)
            .len(),
        1
    );
}

#[test]
fn rustdoc_and_adr_exclusion_work_end_to_end() {
    let dir = crate::utils::test_utils::create_temp_test_dir("facade_import_hygiene");
    let adr_dir = dir.join("docs/adr");
    let arch_dir = dir.join("docs/architecture");
    let dom_src = dir.join("crates/03_domains/domain_ai/src");
    let pure_src = dir.join("crates/01_pure/pure_math/src");
    let ex_dir = dir.join("apps/oxidize-cli/examples");
    fs::create_dir_all(&adr_dir).unwrap();
    fs::create_dir_all(&arch_dir).unwrap();
    fs::create_dir_all(&dom_src).unwrap();
    fs::create_dir_all(&pure_src).unwrap();
    fs::create_dir_all(&ex_dir).unwrap();

    fs::write(
        adr_dir.join("0001-legacy.md"),
        "```rust\nuse domain_ai::ai::transformer::Encoder;\n```\n",
    )
    .unwrap();
    fs::write(
        arch_dir.join("guide.md"),
        "```rust\nuse domain_climate::climate::cera::Cera;\n```\n",
    )
    .unwrap();
    fs::write(
        dom_src.join("lib.rs"),
        "//! ```rust\n//! use domain_ai::ai::Encoder;\n//! use pure_math::pure_math::number_theory;\n//! ```\n",
    )
    .unwrap();
    fs::write(
        pure_src.join("lib.rs"),
        "//! ```rust\n//! use pure_math::pure_math::number_theory;\n//! ```\n",
    )
    .unwrap();
    fs::write(
        ex_dir.join("demo.rs"),
        "use nalgebra::DMatrix;\nfn main() {}\n",
    )
    .unwrap();

    let violations = audit_facade_import_hygiene(&dir);
    assert_eq!(violations.len(), 3, "Violations: {violations:?}");
    assert!(!violations.iter().any(|v| v.contains("0001-legacy.md")));
    assert!(
        !violations
            .iter()
            .any(|v| v.contains("pure_math/src/lib.rs"))
    );
    let _ = fs::remove_dir_all(&dir);
}
