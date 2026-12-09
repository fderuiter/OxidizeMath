use super::*;
use crate::ast_visitor::{ExternalSubmodule, FormalProofMacroBinding};
use crate::traceability::AstCache;
use scientific_metadata::theory::MaturityTier;

fn populate_sample_maps(summary: &mut FileAstSummary) {
    summary
        .module_tiers
        .insert("demo_mod".to_string(), "Deterministic".to_string());
    summary.tier_counts.insert("Tier6_Formal".to_string(), 1);
    summary.module_spans.insert("demo_mod".to_string(), 12);
    summary.opted_out_prod_reasons.insert("cli".to_string(), 1);
    summary.declared_item_maturities = vec![
        ("Alpha".to_string(), MaturityTier::Experimental, 5),
        ("Beta".to_string(), MaturityTier::Validated, 10),
        ("Gamma".to_string(), MaturityTier::Certified, 20),
    ];
    summary.formal_proof_bindings = vec![FormalProofMacroBinding {
        module: "demo_mod".to_string(),
        proof: "DemoProof.lean".to_string(),
        theorems: vec!["thm_a".to_string(), "thm_b".to_string()],
        has_assertions: true,
        line: 42,
    }];
}

fn sample_full_summary() -> FileAstSummary {
    let mut summary = FileAstSummary {
        parsed_ok: true,
        file_level_opt_out: Some("testing".to_string()),
        citations: vec![("demo_mod".to_string(), 2)],
        external_submodules: vec![ExternalSubmodule {
            ident: "custom".to_string(),
            custom_path: Some("custom_sub.rs".to_string()),
        }],
        verified_modules: vec!["demo_mod".to_string()],
        non_vacuous_deterministic_modules: vec!["demo_mod".to_string()],
        vacuous_deterministic_modules: vec![("empty_mod".to_string(), 15)],
        stochastic_modules: vec!["mc_mod".to_string()],
        has_global_allocator: true,
        has_zero_alloc_call: true,
        has_zero_alloc_proof: true,
        has_seeded_rng: true,
        has_golden_fixture: true,
        maturity_asserts: 4,
        active_funcs: 2,
        has_verification_macro: true,
        first_unverified_fn: Some(("helper".to_string(), 30)),
        total_funcs: 3,
        total_asserts: 5,
        verified_funcs: 2,
        verified_asserts: 4,
        prod_funcs: 2,
        prod_asserts: 3,
        verified_prod_funcs: 1,
        verified_prod_asserts: 2,
        test_funcs: 1,
        test_asserts: 2,
        verified_test_funcs: 1,
        verified_test_asserts: 2,
        semantic_integrity_funcs: 2,
        opted_out_funcs: 1,
        opted_out_prod_funcs: 1,
        opted_out: true,
        opt_outs: vec!["testing".to_string()],
        legacy_funcs: vec!["old_legacy".to_string()],
        unscoped_unverified_funcs: 1,
        unscoped_unverified_prod_funcs: 1,
        ..FileAstSummary::default()
    };
    populate_sample_maps(&mut summary);
    summary
}

#[test]
fn file_ast_summary_serde_round_trip_preserves_all_fields() {
    let summary = sample_full_summary();
    let json = serde_json::to_string(&summary).expect("serialize FileAstSummary");
    let decoded: FileAstSummary = serde_json::from_str(&json).expect("deserialize FileAstSummary");
    assert_eq!(decoded, summary);
}

#[cfg(not(target_arch = "wasm32"))]
mod native_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn unique_temp_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "oxidize_disk_cache_{tag}_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn disk_cache_reuses_unchanged_files_and_invalidates_on_edit() {
        let dir = unique_temp_dir("reuse_and_edit");
        let cache_path = dir.join("ast_summary_cache.json");
        let src_a = dir.join("a.rs");
        let src_b = dir.join("b.rs");
        std::fs::write(
            &src_a,
            "#[verified]\npub fn alpha() { assert_eq!(1, 1); }\n",
        )
        .unwrap();
        std::fs::write(&src_b, "#[verified]\npub fn beta() { assert_eq!(2, 2); }\n").unwrap();

        let mut cold = AstCache::with_disk_cache(cache_path.clone());
        cold.summarize_files_fs(&[&src_a, &src_b]);
        assert_eq!(cold.parse_calls(), 2);
        assert!(cache_path.is_file());

        let mut warm = AstCache::with_disk_cache(cache_path.clone());
        warm.summarize_files_fs(&[&src_a, &src_b]);
        assert_eq!(
            warm.parse_calls(),
            0,
            "unchanged files must skip syn::parse_file via disk cache"
        );
        let key_a = AstCache::normalize_key(&src_a);
        assert_eq!(warm.get_summary(&key_a), cold.get_summary(&key_a));

        std::fs::write(
            &src_a,
            "#[verified]\npub fn alpha() { assert_eq!(1, 1); assert_eq!(2, 2); }\n",
        )
        .unwrap();
        let mut edited = AstCache::with_disk_cache(cache_path);
        edited.summarize_files_fs(&[&src_a, &src_b]);
        assert_eq!(
            edited.parse_calls(),
            1,
            "only edited file must be re-parsed when content hash changes"
        );
        assert_eq!(edited.get_summary(&key_a).unwrap().verified_asserts, 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn disk_cache_invalidates_stale_schema_and_recovers_from_corrupt_or_missing_files() {
        let dir = unique_temp_dir("schema_and_corrupt");
        let src = dir.join("sample.rs");
        std::fs::write(&src, "#[verified]\npub fn f() { assert!(true); }\n").unwrap();

        let missing_cache = dir.join("does_not_exist").join("cache.json");
        let mut from_missing = AstCache::with_disk_cache(missing_cache.clone());
        from_missing.summarize_files_fs(&[&src]);
        assert_eq!(from_missing.parse_calls(), 1);
        assert!(missing_cache.is_file());

        let stale_cache = dir.join("stale.json");
        let stale_payload = AstSummaryDiskCacheFile {
            schema_version: AST_SUMMARY_CACHE_SCHEMA_VERSION + 99,
            entries: BTreeMap::new(),
        };
        std::fs::write(&stale_cache, serde_json::to_vec(&stale_payload).unwrap()).unwrap();
        let mut from_stale = AstCache::with_disk_cache(stale_cache);
        from_stale.summarize_files_fs(&[&src]);
        assert_eq!(
            from_stale.parse_calls(),
            1,
            "schema version mismatch must invalidate cached entries"
        );

        let corrupt_cache = dir.join("corrupt.json");
        std::fs::write(&corrupt_cache, b"{ not valid json !!!").unwrap();
        let mut from_corrupt = AstCache::with_disk_cache(corrupt_cache);
        from_corrupt.summarize_files_fs(&[&src]);
        assert_eq!(
            from_corrupt.parse_calls(),
            1,
            "corrupt cache file must be ignored safely and rebuilt"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn summarize_sources_batch_dispatches_parallel_workers_even_when_entries_non_empty() {
        let mut cache = AstCache::new();
        cache.insert_source(
            "virtual/already_parsed.rs".to_string(),
            "#[verified]\npub fn pre() { assert_eq!(1, 1); }\n".to_string(),
        );
        assert_eq!(cache.parse_calls(), 1);

        let mut batch = vec![(
            "virtual/already_parsed.rs".to_string(),
            "#[verified]\npub fn pre() { assert_eq!(1, 1); }\n".to_string(),
        )];
        for i in 0..8 {
            batch.push((
                format!("virtual/uncached_{i}.rs"),
                format!("#[verified]\npub fn f_{i}() {{ assert_eq!({i}, {i}); }}\n"),
            ));
        }

        cache.summarize_sources_batch(batch);
        assert_eq!(
            cache.parse_calls(),
            9,
            "pre-parsed entry must not be re-parsed while 8 uncached files are summarized"
        );
        assert!(cache.get("virtual/already_parsed.rs").is_some());
        for i in 0..8 {
            let key = format!("virtual/uncached_{i}.rs");
            assert!(
                cache.get(&key).is_none(),
                "parallel summary dispatch must not populate owner-thread syn::File entries"
            );
            let summary = cache.get_summary(&key).expect("summary present");
            assert_eq!(summary.verified_funcs, 1);
            assert_eq!(summary.verified_asserts, 1);
        }
    }
}
