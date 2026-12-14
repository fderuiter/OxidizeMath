use crate::utils::test_utils::TempTestDir;
use crate::whitelist::{CRATE_DEBT_FILE_NAME, WHITELIST_FILE_NAME, load_whitelist_strict};
use std::fs;
use std::path::Path;

fn seed_two_crate_workspace(name: &str, root_wl: &str) -> TempTestDir {
    let dir = TempTestDir::new(name);
    fs::write(
        dir.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/alpha\", \"crates/beta\"]\n",
    )
    .unwrap();
    for pkg in ["alpha", "beta"] {
        let member = dir.join(format!("crates/{pkg}"));
        fs::create_dir_all(member.join("src")).unwrap();
        fs::write(
            member.join("Cargo.toml"),
            format!("[package]\nname = \"{pkg}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n"),
        )
        .unwrap();
        fs::write(member.join("src/lib.rs"), "").unwrap();
    }
    fs::write(dir.join(WHITELIST_FILE_NAME), root_wl).unwrap();
    dir
}

#[test]
fn merges_per_crate_debt_manifests_and_sums_reason_totals() {
    let root_wl = concat!(
        "[cohesion]\nmax_inherent_impl_files = 4\n",
        "[verification_debt]\nmin_verified_density = 0.3\nmin_total_density = 0.12\n",
    );
    let dir = seed_two_crate_workspace("crate_debt_merge", root_wl);
    fs::write(
        dir.join("crates/alpha").join(CRATE_DEBT_FILE_NAME),
        concat!(
            "[doc_verification.min_src_doctests]\n\"alpha\" = 3\n",
            "[cohesion.impl_shard_caps]\n\"alpha:Engine\" = 6\n",
            "[cohesion.unguarded_path_caps]\n\"crates/alpha/src/lib.rs\" = 2\n",
            "[missing_docs.files]\n\"alpha:src/lib.rs\" = 1\n",
            "[[verify_suite.opt_outs]]\npath = \"alpha:src/\"\nreason = \"no_std_engine\"\n",
            "[verification_debt.opt_out_reasons]\n\"no_std_engine\" = 10\n",
            "[verification_debt.crate_opt_out_caps]\n\"alpha\" = 10\n",
            "[verification_debt.alloc_ok_reasons]\n\"constructor\" = 4\n",
            "[verification_debt.crate_alloc_ok_caps]\n\"alpha\" = 4\n",
        ),
    )
    .unwrap();
    fs::write(
        dir.join("crates/beta").join(CRATE_DEBT_FILE_NAME),
        concat!(
            "[doc_verification.min_src_doctests]\n\"beta\" = 5\n",
            "[verification_debt.opt_out_reasons]\n\"no_std_engine\" = 7\n",
            "[verification_debt.crate_opt_out_caps]\n\"beta\" = 7\n",
            "[verification_debt.alloc_ok_reasons]\n\"constructor\" = 6\n",
            "[verification_debt.crate_alloc_ok_caps]\n\"beta\" = 6\n",
            "[[index_guard.exemptions]]\nfile = \"crates/beta/src/lib.rs\"\nfunction = \"transpose\"\nreason = \"intentional transpose\"\n",
        ),
    )
    .unwrap();

    let wl_path = dir.join(WHITELIST_FILE_NAME);
    let loaded = load_whitelist_strict(Some(&wl_path), &[] as &[&Path]).unwrap();
    let doc = loaded.doc_verification.unwrap();
    assert_eq!(
        doc.min_src_doctests.as_ref().unwrap().get("alpha"),
        Some(&3)
    );
    assert_eq!(doc.min_src_doctests.as_ref().unwrap().get("beta"), Some(&5));
    let debt = loaded.verification_debt.unwrap();
    assert_eq!(debt.opt_out_reasons.get("no_std_engine"), Some(&17));
    assert_eq!(debt.alloc_ok_reasons.get("constructor"), Some(&10));
    assert_eq!(debt.crate_opt_out_caps.get("alpha"), Some(&10));
    assert_eq!(debt.crate_alloc_ok_caps.get("beta"), Some(&6));
    assert_eq!(loaded.verify_suite.unwrap().opt_outs.len(), 1);
    assert_eq!(loaded.index_guard.unwrap().exemptions.len(), 1);
    assert_eq!(
        loaded.cohesion.unwrap().impl_shard_caps.get("alpha:Engine"),
        Some(&6)
    );
    assert_eq!(
        loaded.missing_docs.unwrap().files.get("alpha:src/lib.rs"),
        Some(&1)
    );
}

#[test]
fn rejects_cross_crate_keys_unknown_fields_and_root_duplicates() {
    let root_wl = concat!(
        "[doc_verification.min_src_doctests]\n\"alpha\" = 2\n",
        "[verification_debt]\nmin_verified_density = 0.3\n",
        "[verification_debt.opt_out_reasons]\n\"tests\" = 5\n",
    );
    let dir = seed_two_crate_workspace("crate_debt_errors", root_wl);
    let wl_path = dir.join(WHITELIST_FILE_NAME);
    let alpha_debt = dir.join("crates/alpha").join(CRATE_DEBT_FILE_NAME);

    // 1. Cross-crate key
    fs::write(
        &alpha_debt,
        "[doc_verification.min_src_doctests]\n\"beta\" = 1\n",
    )
    .unwrap();
    let err = load_whitelist_strict(Some(&wl_path), &[] as &[&Path]).unwrap_err();
    assert!(err.contains("Cross-crate"), "unexpected error: {err}");

    // 2. Cross-crate file path
    fs::write(
        &alpha_debt,
        "[cohesion.unguarded_path_caps]\n\"crates/beta/src/lib.rs\" = 1\n",
    )
    .unwrap();
    let err = load_whitelist_strict(Some(&wl_path), &[] as &[&Path]).unwrap_err();
    assert!(err.contains("Cross-crate"), "unexpected error: {err}");

    // 3. Unknown field / global section inside per-crate manifest
    fs::write(&alpha_debt, "[security]\nallowed_licenses = [\"MIT\"]\n").unwrap();
    let err = load_whitelist_strict(Some(&wl_path), &[] as &[&Path]).unwrap_err();
    assert!(err.contains("Failed to parse"), "unexpected error: {err}");

    // 4. Duplicate key already defined in root verification_whitelist.toml
    fs::write(
        &alpha_debt,
        "[doc_verification.min_src_doctests]\n\"alpha\" = 2\n",
    )
    .unwrap();
    let err = load_whitelist_strict(Some(&wl_path), &[] as &[&Path]).unwrap_err();
    assert!(err.contains("Duplicate"), "unexpected error: {err}");

    // 5. Duplicate reason already defined in root verification_whitelist.toml
    fs::write(
        &alpha_debt,
        "[verification_debt.opt_out_reasons]\n\"tests\" = 1\n",
    )
    .unwrap();
    let err = load_whitelist_strict(Some(&wl_path), &[] as &[&Path]).unwrap_err();
    assert!(err.contains("Duplicate"), "unexpected error: {err}");
}
