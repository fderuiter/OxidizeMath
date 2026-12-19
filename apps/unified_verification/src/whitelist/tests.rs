use super::*;
use crate::utils::test_utils::TempTestDir;

#[test]
fn test_resolve_whitelist_path_respects_candidate_order() {
    let dir = TempTestDir::new("whitelist_candidates");
    let missing = dir.join("missing.toml");
    let first = dir.join("first.toml");
    let second = dir.join("second.toml");
    fs::write(&second, "").unwrap();
    assert_eq!(
        resolve_whitelist_path(&[&missing, &first, &second]),
        Some(second.clone())
    );

    fs::write(&first, "").unwrap();
    assert_eq!(
        resolve_whitelist_path(&[&missing, &first, &second]),
        Some(first)
    );
    assert_eq!(resolve_whitelist_path(&[&missing]), None);
}

#[test]
fn test_strict_and_fallback_loaders_preserve_aliases_and_errors() {
    let dir = TempTestDir::new("whitelist_loaders");
    let valid = dir.join("valid.toml");
    fs::write(
        &valid,
        concat!(
            "[adr_verification]\nallowlist = [\"docs/adr/0002-portable-build-paths.md\"]\n",
            "[doc_verification]\nallowlist = [\"crates/demo\"]\n",
            "[entropy_guard]\nscan_targets = [\"crates\"]\n",
            "file_extensions = [\"rs\"]\npath_exemptions = [\"allow.rs\"]\n",
            "[missing_docs]\nvendored_crates = [\"egui_plot\"]\n",
            "[missing_docs.files]\n\"crates/demo/src/lib.rs\" = 2\n",
            "[[workflow_linter.allowed_job_permissions]]\n",
            "workflow = \".github/workflows/ci.yml\"\njob = \"deploy\"\nwrite_scopes = [\"pages\"]\n",
            "[[dead_code]]\nfile = \"crates/demo/src/lib.rs\"\nidentifier = \"Item\"\n",
            "[[unused_dependencies]]\ncrate = \"crates/demo\"\ndependency = \"getrandom\"\nreason = \"wasm js feature\"\n",
        ),
    )
    .unwrap();

    let parsed = load_whitelist_strict(Some(&valid), &[] as &[&Path]).unwrap();
    assert_eq!(
        parsed.adr_verification.unwrap().allowlist,
        Some(vec!["docs/adr/0002-portable-build-paths.md".to_string()])
    );
    assert_eq!(
        parsed.doc_verification.unwrap().allowlist,
        Some(vec!["crates/demo".to_string()])
    );
    assert_eq!(
        parsed.entropy_guard.unwrap().allowlist,
        Some(vec!["allow.rs".to_string()])
    );
    assert_eq!(
        parsed.workflow_linter.unwrap().exceptions[0].allow_write,
        vec!["pages".to_string()]
    );
    assert_eq!(parsed.dead_code.len(), 1);
    assert_eq!(parsed.unused_dependencies.len(), 1);
    let md_cfg = parsed.missing_docs.unwrap();
    assert_eq!(md_cfg.vendored_crates, vec!["egui_plot".to_string()]);
    assert_eq!(md_cfg.files.get("crates/demo/src/lib.rs"), Some(&2));

    let zero_cap = dir.join("zero_cap.toml");
    fs::write(
        &zero_cap,
        "[missing_docs.files]\n\"crates/demo/src/lib.rs\" = 0\n",
    )
    .unwrap();
    assert!(load_whitelist_strict(Some(&zero_cap), &[] as &[&Path]).is_err());

    let empty_reason = dir.join("empty_reason.toml");
    fs::write(
        &empty_reason,
        "[[unused_dependencies]]\ncrate = \"crates/demo\"\ndependency = \"getrandom\"\nreason = \"   \"\n",
    )
    .unwrap();
    assert!(load_whitelist_strict(Some(&empty_reason), &[] as &[&Path]).is_err());

    let invalid = dir.join("invalid.toml");
    fs::write(&invalid, "[broken").unwrap();
    assert!(load_whitelist_strict(Some(&invalid), &[] as &[&Path]).is_err());
    let fallback = load_whitelist_or_default(Some(&invalid), &[] as &[&Path]);
    assert!(fallback.doc_verification.is_none());
    assert!(fallback.dead_code.is_empty());
}

#[test]
fn test_security_config_validation_enforces_audited_advisories() {
    let dir = TempTestDir::new("whitelist_security");
    let valid = dir.join("sec_valid.toml");
    fs::write(
        &valid,
        concat!(
            "[security]\n",
            "allowed_sources = [\"registry+https://github.com/rust-lang/crates.io-index\"]\n",
            "allowed_licenses = [\"MIT\"]\n",
            "max_duplicate_crate_families = 39\n",
            "required_security_crates = [\"pure_math\"]\n",
            "[[security.ignored_advisories]]\n",
            "id = \"RUSTSEC-2024-0436\"\ncrate = \"paste\"\nreason = \"unmaintained transitive\"\n",
            "review_by = \"2099-06-30\"\nexpires_on = \"2099-12-31\"\n",
        ),
    )
    .unwrap();
    let parsed = load_whitelist_strict(Some(&valid), &[] as &[&Path]).unwrap();
    let sec = parsed.security.expect("security section");
    assert_eq!(sec.ignored_advisories.len(), 1);
    assert_eq!(sec.max_duplicate_crate_families, Some(39));

    let bad_advisory = dir.join("sec_bad.toml");
    fs::write(
        &bad_advisory,
        "[[security.ignored_advisories]]\nid = \"RUSTSEC-2024-0436\"\ncrate = \"paste\"\nreason = \" \"\nexpires_on = \"2099-12-31\"\n",
    )
    .unwrap();
    assert!(load_whitelist_strict(Some(&bad_advisory), &[] as &[&Path]).is_err());

    let expired_advisory = dir.join("sec_expired.toml");
    fs::write(
        &expired_advisory,
        "[[security.ignored_advisories]]\nid = \"RUSTSEC-2024-0436\"\ncrate = \"paste\"\nreason = \"unmaintained transitive\"\nexpires_on = \"2020-01-01\"\n",
    )
    .unwrap();
    assert!(load_whitelist_strict(Some(&expired_advisory), &[] as &[&Path]).is_err());
}

#[test]
fn test_path_matches_lossy_per_gate_flags() {
    let entropy_opts = PathMatchOptions {
        trim_dot_slash: true,
        require_non_empty: false,
        match_file_name: true,
    };
    assert!(path_matches_lossy(
        Path::new("./crates/foo/bar.rs/"),
        "bar.rs",
        entropy_opts
    ));

    let workflow_opts = PathMatchOptions {
        trim_dot_slash: true,
        require_non_empty: true,
        match_file_name: false,
    };
    assert!(!path_matches_lossy(
        Path::new(".github/workflows/ci.yml"),
        "",
        workflow_opts
    ));
    assert!(!path_matches_lossy(
        Path::new(".github/workflows/ci.yml"),
        "./",
        workflow_opts
    ));
    assert!(!path_matches_lossy(
        Path::new(".github/workflows/ci.yml/"),
        "ci.yml",
        workflow_opts
    ));
    assert!(path_matches_lossy(
        Path::new("./.github/workflows/ci.yml"),
        ".github\\workflows\\ci.yml",
        workflow_opts
    ));

    let policy_opts = PathMatchOptions {
        trim_dot_slash: false,
        require_non_empty: false,
        match_file_name: false,
    };
    assert!(!path_matches_lossy(
        Path::new("crates/foo/lib.rs"),
        "./crates/foo/lib.rs",
        policy_opts
    ));
    assert!(path_matches_lossy(
        Path::new("root/crates/foo/lib.rs"),
        "crates\\foo\\lib.rs",
        policy_opts
    ));
}

#[test]
#[cfg(unix)]
fn test_path_matches_lossy_preserves_non_utf8_prefix_segments() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let mut bad_dir = std::env::temp_dir();
    bad_dir.push(OsStr::from_bytes(b"non_utf8_\xff_dir"));
    let full_path = bad_dir.join("crates/demo/src/lib.rs");
    let opts = PathMatchOptions {
        trim_dot_slash: true,
        require_non_empty: true,
        match_file_name: false,
    };
    assert!(path_matches_lossy(
        &full_path,
        "crates/demo/src/lib.rs",
        opts
    ));
}

#[test]
fn test_crate_prefix_for_file_supports_nested_multi_segment_crates() {
    assert_eq!(
        debt::crate_prefix_for_file("math_explorer_gui/src/tabs/tests/mod.rs"),
        "math_explorer_gui"
    );
    assert_eq!(
        debt::crate_prefix_for_file("crates/pure_math/src/pure_math/mod.rs"),
        "crates/pure_math"
    );
    assert_eq!(
        debt::crate_prefix_for_file("crates/02_engines/engine_linalg/src/lu.rs"),
        "crates/02_engines/engine_linalg"
    );
    assert_eq!(
        debt::crate_prefix_for_file("crates/02_engines/engine_linalg/src/tests.rs"),
        "crates/02_engines/engine_linalg"
    );
}

#[test]
fn test_path_matches_lossy_supports_package_keyed_directory_prefixes() {
    let entropy_opts = PathMatchOptions {
        trim_dot_slash: true,
        require_non_empty: false,
        match_file_name: true,
    };
    let ws_root = crate::manifest_cache::workspace_root_dir();
    let shard_file = ws_root.join("apps/unified_verification/api_baseline/pure_math/algebra.json");
    assert!(path_matches_lossy(
        &shard_file,
        "unified_verification:api_baseline/",
        entropy_opts
    ));
    assert!(!path_matches_lossy(
        &ws_root.join("apps/unified_verification/src/main.rs"),
        "unified_verification:api_baseline/",
        entropy_opts
    ));
    assert!(!path_matches_lossy(&shard_file, "/", entropy_opts));
}

#[test]
fn test_evaluate_alloc_ok_caps_rejects_unauthorized_and_over_cap() {
    let mut cfg = debt::VerificationDebtConfig::default();
    cfg.alloc_ok_reasons.insert("constructor".to_string(), 2);
    cfg.crate_alloc_ok_caps.insert("pure_math".to_string(), 2);

    let ok_entries = vec![(
        "crates/01_pure/pure_math/src/lib.rs".to_string(),
        "constructor".to_string(),
        2,
    )];
    assert!(debt::evaluate_alloc_ok_caps(&cfg, &ok_entries).is_empty());

    let over_entries = vec![
        (
            "crates/01_pure/pure_math/src/lib.rs".to_string(),
            "constructor".to_string(),
            3,
        ),
        (
            "crates/01_pure/math_commons/src/lib.rs".to_string(),
            "custom_bad".to_string(),
            1,
        ),
    ];
    let violations = debt::evaluate_alloc_ok_caps(&cfg, &over_entries);
    assert!(
        violations
            .iter()
            .any(|v| v.contains("Exceeded alloc_ok reason cap for 'constructor'")),
        "missing reason cap violation: {violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("Unauthorized alloc_ok reason 'custom_bad'")),
        "missing unauthorized reason violation: {violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("Exceeded crate alloc_ok cap for 'crates/01_pure/pure_math'")),
        "missing crate cap violation: {violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("Exceeded crate alloc_ok cap for 'crates/01_pure/math_commons'")),
        "missing unlisted crate cap violation: {violations:?}"
    );
}

#[test]
fn test_evaluate_opt_out_caps_scopes_gui_tool_without_integer_caps_and_rejects_scientific_crates() {
    let mut cfg = debt::VerificationDebtConfig {
        max_opt_outs_per_file: Some(1),
        gui_tool_scopes: vec!["math_explorer_gui".to_string(), "gui_framework".to_string()],
        ..Default::default()
    };
    cfg.opt_out_reasons.insert("no_std_engine".to_string(), 2);
    cfg.crate_opt_out_caps.insert("math_memory".to_string(), 2);

    let opt_outs = vec![
        (
            "apps/math_explorer_gui/src/app/mod.rs".to_string(),
            "gui_tool".to_string(),
        ),
        (
            "crates/00_foundation/math_memory/src/lib.rs".to_string(),
            "no_std_engine".to_string(),
        ),
    ];
    let prod_funcs = vec![
        (
            "apps/math_explorer_gui/src/app/mod.rs".to_string(),
            "gui_tool".to_string(),
            999,
        ),
        (
            "crates/00_foundation/math_memory/src/lib.rs".to_string(),
            "no_std_engine".to_string(),
            2,
        ),
    ];
    assert!(debt::evaluate_opt_out_caps(&cfg, &opt_outs, &prod_funcs).is_empty());

    // gui_tool inside a scientific crate is rejected even when gui_tool_scopes is configured.
    let bad_opt_outs = vec![(
        "crates/01_pure/pure_math/src/solver.rs".to_string(),
        "gui_tool".to_string(),
    )];
    let bad_prod = vec![(
        "crates/01_pure/pure_math/src/solver.rs".to_string(),
        "gui_tool".to_string(),
        1,
    )];
    let violations = debt::evaluate_opt_out_caps(&cfg, &bad_opt_outs, &bad_prod);
    assert!(
        violations
            .iter()
            .any(|v| v.contains("Unauthorized opt_out reason 'gui_tool'")),
        "expected unauthorized gui_tool violation in scientific crate: {violations:?}"
    );
}

#[test]
fn test_index_guard_config_validation_and_unknown_field_rejection() {
    let dir = TempTestDir::new("whitelist_index_guard");
    let valid = dir.join("valid.toml");
    fs::write(
        &valid,
        concat!(
            "[[index_guard.exemptions]]\n",
            "file = \"crates/02_engines/engine_symbolic/src/poly/resultant.rs\"\n",
            "function = \"sylvester_determinant_in_place\"\n",
            "reason = \"Column-major Sylvester storage\"\n",
        ),
    )
    .unwrap();
    let parsed = load_whitelist_strict(Some(&valid), &[] as &[&Path]).unwrap();
    let exemptions = parsed.index_guard.expect("index_guard section").exemptions;
    assert_eq!(exemptions.len(), 1);
    assert!(exemptions[0].matches(
        Path::new("/ws/crates/02_engines/engine_symbolic/src/poly/resultant.rs"),
        Some("sylvester_determinant_in_place")
    ));
    assert!(!exemptions[0].matches(
        Path::new("crates/02_engines/engine_symbolic/src/poly/resultant.rs"),
        Some("other_fn")
    ));

    let empty_reason = dir.join("empty_reason.toml");
    fs::write(
        &empty_reason,
        "[[index_guard.exemptions]]\nfile = \"crates/a.rs\"\nfunction = \"f\"\nreason = \"   \"\n",
    )
    .unwrap();
    assert!(load_whitelist_strict(Some(&empty_reason), &[] as &[&Path]).is_err());

    let unknown_field = dir.join("unknown_field.toml");
    fs::write(
        &unknown_field,
        "[[index_guard.exemptions]]\nfile = \"crates/a.rs\"\nfunction = \"f\"\nreason = \"ok\"\nextra = 1\n",
    )
    .unwrap();
    assert!(load_whitelist_strict(Some(&unknown_field), &[] as &[&Path]).is_err());
}

#[test]
fn test_vendored_files_manifest_rejects_unmanifested_oversized_egui_plot_file() {
    let dir = TempTestDir::new("vendored_files_oversized");
    let egui_plot_src = dir.join("crates/04_bindings/egui_plot/src");
    fs::create_dir_all(&egui_plot_src).unwrap();
    fs::write(
        dir.join("verification_whitelist.toml"),
        "[vendored_files]\negui_plot = [\"src/lib.rs\"]\n",
    )
    .unwrap();
    let big_src: String = (0..505)
        .map(|i| format!("pub const LINE_{i}: usize = {i};\n"))
        .collect();
    fs::write(egui_plot_src.join("lib.rs"), &big_src).unwrap();
    fs::write(egui_plot_src.join("oversized_first_party.rs"), &big_src).unwrap();

    let target = dir
        .join("crates/04_bindings/egui_plot")
        .to_string_lossy()
        .into_owned();
    let violations = crate::utils::check_file_lengths(&[target]);
    assert!(
        violations
            .iter()
            .any(|v| v.contains("oversized_first_party.rs")),
        "Unmanifested oversized file inside crates/04_bindings/egui_plot must fail: {violations:?}"
    );
    assert!(
        !violations.iter().any(|v| v.contains("lib.rs")),
        "Manifested vendored file src/lib.rs must be exempt: {violations:?}"
    );
}
