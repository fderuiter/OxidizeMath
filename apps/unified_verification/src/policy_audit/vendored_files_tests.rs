use super::runner::run_policy_audit_with_whitelist;
use super::tests::write_member_crate;
use crate::utils::test_utils::TempTestDir;
use crate::whitelist::{VendoredFilesConfig, VerificationWhitelist};
use std::fs;

#[test]
fn test_unmanifested_file_over_500_lines_in_egui_plot_fails_file_lengths() {
    let dir = TempTestDir::new("vendored_files_length_gate");
    let egui_src = dir.join("crates/04_bindings/egui_plot/src");
    fs::create_dir_all(&egui_src).unwrap();

    let long_body: String = (0..520)
        .map(|idx| format!("pub fn generated_fn_{idx}() -> usize {{ {idx} }}\n"))
        .collect();

    // Manifested vendored file > 500 lines is exempt.
    let manifested = egui_src.join("lib.rs");
    fs::write(&manifested, &long_body).unwrap();

    // Unmanifested first-party file > 500 lines inside crates/04_bindings/egui_plot must fail.
    let unmanifested = egui_src.join("unmanifested_extra.rs");
    fs::write(&unmanifested, &long_body).unwrap();

    let whitelist = VerificationWhitelist {
        vendored_files: Some(VendoredFilesConfig {
            files: vec!["crates/04_bindings/egui_plot/src/lib.rs".to_string()],
        }),
        ..Default::default()
    };

    let member = crate::whitelist::lossy_slash_path(&dir.join("crates/04_bindings/egui_plot"));
    let mut cache = oxidize_traceability::traceability::AstCache::new();
    let (violations, _) = crate::utils::check_file_lengths_with_whitelist(
        &[member],
        usize::MAX,
        &whitelist,
        &mut cache,
    );

    assert_eq!(
        violations.len(),
        1,
        "expected exactly one violation for unmanifested >500-line file, got: {violations:?}"
    );
    assert!(
        violations[0].contains("unmanifested_extra.rs"),
        "expected violation to reference unmanifested_extra.rs, got: {}",
        violations[0]
    );
}

#[test]
fn test_unmanifested_clippy_bypass_in_egui_plot_fails_policy_audit() {
    let dir = TempTestDir::new("vendored_files_clippy_gate");
    let whitelist_file = dir.join("verification_whitelist.toml");

    let member = write_member_crate(
        &dir,
        "crates/04_bindings/egui_plot",
        "#![allow(clippy::too_many_lines)]\npub mod unmanifested_helper;\npub fn plot() {}\n",
    );
    fs::write(
        dir.join("crates/04_bindings/egui_plot/Cargo.toml"),
        "[package]\nname = \"egui_plot\"\nversion = \"0.34.0\"\n\n[lints.rust]\nmissing_docs = \"warn\"\n[lints.clippy]\ntoo_many_lines = \"deny\"\n",
    )
    .unwrap();
    fs::write(
        &whitelist_file,
        "[vendored_files]\nfiles = [\"crates/04_bindings/egui_plot/src/lib.rs\"]\n",
    )
    .unwrap();

    // Clean unmanifested sibling file passes policy audit while manifested lib.rs remains exempt.
    let sibling = dir.join("crates/04_bindings/egui_plot/src/unmanifested_helper.rs");
    fs::write(&sibling, "/// Clean helper.\npub fn helper() {}\n").unwrap();
    assert!(
        run_policy_audit_with_whitelist(&[member.as_str()], &whitelist_file),
        "manifested vendored file + clean first-party sibling should pass"
    );

    // Adding a Clippy bypass to the unmanifested file inside crates/04_bindings/egui_plot must fail.
    fs::write(
        &sibling,
        "#[allow(clippy::too_many_lines)]\npub fn helper() {}\n",
    )
    .unwrap();
    assert!(
        !run_policy_audit_with_whitelist(&[member.as_str()], &whitelist_file),
        "unmanifested file with Clippy bypass inside crates/04_bindings/egui_plot must fail policy audit"
    );
}
