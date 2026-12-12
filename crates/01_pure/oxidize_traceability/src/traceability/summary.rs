//! Thread-safe (`Send + Sync`) single-pass AST summary extracted from a Rust source file.

use super::analysis::extract_citations_with_lines;
use crate::ast_visitor::{
    AstVisitor, ExternalSubmodule, FormalProofMacroBinding, attrs_require_cfg_test,
    file_level_opt_out_reason,
};
use scientific_metadata::theory::MaturityTier;
use std::collections::{BTreeMap, HashMap};
use syn::visit::Visit;

mod declared_item_maturities_serde {
    use scientific_metadata::theory::MaturityTier;
    use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

    pub fn serialize<S>(
        items: &[(String, MaturityTier, usize)],
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let encoded: Vec<(&str, &str, usize)> = items
            .iter()
            .map(|(name, tier, line)| (name.as_str(), tier.as_str(), *line))
            .collect();
        encoded.serialize(serializer)
    }

    pub fn deserialize<'de, D>(
        deserializer: D,
    ) -> Result<Vec<(String, MaturityTier, usize)>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = Vec::<(String, String, usize)>::deserialize(deserializer)?;
        raw.into_iter()
            .map(|(name, label, line)| {
                let tier = MaturityTier::parse_label(&label).ok_or_else(|| {
                    de::Error::custom(format!("unknown MaturityTier label: {label}"))
                })?;
                Ok((name, tier, line))
            })
            .collect()
    }
}

/// `Send + Sync` summary of a parsed Rust source file produced by a single fused [`AstVisitor`] pass.
///
/// Captures submodules, `[cite:...]` annotations, function/assertion counts, theorem bindings,
/// and maturity flags so worker threads can drop `!Send` `syn::File` trees immediately after parsing.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FileAstSummary {
    /// Whether `syn::parse_file` succeeded on this source file.
    pub parsed_ok: bool,
    /// Whether the file carries a file-level `#![cfg(test)]` gate.
    pub requires_cfg_test: bool,
    /// First file-level `#![cfg_attr(..., verified(opt_out = "..."))]` reason, if any.
    pub file_level_opt_out: Option<String>,
    /// Extracted `[cite:...]` tags and 1-indexed line numbers from raw source text.
    pub citations: Vec<(String, usize)>,
    /// Out-of-line non-`cfg(test)` child module declarations (`mod foo;`, `#[path = "..."]`).
    pub external_submodules: Vec<ExternalSubmodule>,
    /// Registered module keys verified via macros, `#[embed_theory]`, or doc citations.
    pub verified_modules: Vec<String>,
    /// Verification tier (`Deterministic` or `Stochastic`) recorded per module key.
    pub module_tiers: HashMap<String, String>,
    /// Per-tier verification macro counts across the 6-tier scientific pyramid.
    pub tier_counts: BTreeMap<String, usize>,
    /// Structured `Tier6_Formal` proof and theorem bindings extracted from `formal_proof_verification!`.
    pub formal_proof_bindings: Vec<FormalProofMacroBinding>,
    /// First 1-indexed source line recorded for each verified module key.
    pub module_spans: HashMap<String, usize>,
    /// Modules with a non-vacuous `theory_verification!` deterministic contract.
    pub non_vacuous_deterministic_modules: Vec<String>,
    /// Modules with an empty `theory_verification!` test block and their source lines.
    pub vacuous_deterministic_modules: Vec<(String, usize)>,
    /// Modules verified via `stochastic_signature_verification!`.
    pub stochastic_modules: Vec<String>,
    /// Explicit item-level `MaturityTier` declarations (`(type_name, tier, line)`).
    #[serde(with = "declared_item_maturities_serde")]
    pub declared_item_maturities: Vec<(String, MaturityTier, usize)>,
    /// Whether this file installs `VerifiedAllocator` via `#[global_allocator]`.
    pub has_global_allocator: bool,
    /// Whether this file invokes `VerifiedEngine::run_verified` or `lock_allocations`.
    pub has_zero_alloc_call: bool,
    /// Whether this file contains both `#[global_allocator]` and a zero-alloc call.
    pub has_zero_alloc_proof: bool,
    /// Whether this file initializes a deterministic seeded RNG or deterministic contract.
    pub has_seeded_rng: bool,
    /// Whether this file invokes unseeded `thread_rng`.
    pub has_unseeded_rng: bool,
    /// Whether this file defines golden constants, equality assertions, or fixture includes.
    pub has_golden_fixture: bool,
    /// Total assertion macros counted for maturity density qualification.
    pub maturity_asserts: usize,
    /// Total non-opted-out functions counted for maturity density qualification.
    pub active_funcs: usize,
    /// Whether a stochastic verification block contained a vacuous zero-initialized buffer.
    pub has_vacuous_bypass: bool,
    /// First 1-indexed source line where a vacuous zero-initialized bypass occurred.
    pub vacuous_bypass_line: Option<usize>,
    /// Whether the file invokes a verification macro.
    pub has_verification_macro: bool,
    /// Name and 1-indexed line of the first function missing `#[verified]` when not opted out.
    pub first_unverified_fn: Option<(String, usize)>,
    /// Total function items and verification macro blocks visited.
    pub total_funcs: usize,
    /// Total assertion macro invocations visited across functions and verification macros.
    pub total_asserts: usize,
    /// Count of functions carrying `#[verified]` or `#[embed_theory]` plus verification macros.
    pub verified_funcs: usize,
    /// Count of assertions occurring inside verified functions and verification macros.
    pub verified_asserts: usize,
    /// Total non-test production functions visited.
    pub prod_funcs: usize,
    /// Total assertions recorded inside non-test production functions.
    pub prod_asserts: usize,
    /// Count of `#[verified]` non-test production functions.
    pub verified_prod_funcs: usize,
    /// Assertions recorded inside `#[verified]` non-test production functions.
    pub verified_prod_asserts: usize,
    /// Total test-scoped functions and verification macros visited.
    pub test_funcs: usize,
    /// Total assertions recorded inside test-scoped functions and verification macros.
    pub test_asserts: usize,
    /// Count of `#[verified]` test-scoped functions and verification macro blocks.
    pub verified_test_funcs: usize,
    /// Assertions recorded inside `#[verified]` test-scoped functions and verification macro blocks.
    pub verified_test_asserts: usize,
    /// Count of functions or macros carrying semantic theory links or citations.
    pub semantic_integrity_funcs: usize,
    /// Count of functions explicitly exempted via `opt_out = "..."`.
    pub opted_out_funcs: usize,
    /// Count of non-test production functions exempted via explicit `opt_out`.
    pub opted_out_prod_funcs: usize,
    /// Per-reason counts of non-test production functions exempted via explicit `opt_out`.
    pub opted_out_prod_reasons: BTreeMap<String, usize>,
    /// Per-reason counts of non-test production functions carrying `#[verified(alloc_ok = "...")]`.
    #[serde(default)]
    pub alloc_ok_prod_reasons: BTreeMap<String, usize>,
    /// Whether the file carries a file-level `opt_out` attribute.
    pub opted_out: bool,
    /// Ordered list of `opt_out` reason strings encountered across file and item attributes.
    pub opt_outs: Vec<String>,
    /// Non-test function identifiers ending with `_legacy`.
    pub legacy_funcs: Vec<String>,
    /// Functions without `#[verified]` or any explicit/enclosing `opt_out` scope.
    pub unscoped_unverified_funcs: usize,
    /// Non-test production functions without `#[verified]` or any explicit/enclosing `opt_out` scope.
    pub unscoped_unverified_prod_funcs: usize,
}

impl FileAstSummary {
    /// Parses `content` on the calling thread, extracts a [`FileAstSummary`] in a single fused
    /// [`AstVisitor`] pass, and drops the `!Send` `syn::File` before returning.
    pub fn from_source(content: &str) -> Self {
        let ast = syn::parse_file(content).ok();
        Self::from_parsed(content, ast.as_ref())
    }

    /// Computes a [`FileAstSummary`] in place from already-parsed `ast` without invoking `syn::parse_file`.
    pub fn from_parsed(content: &str, ast: Option<&syn::File>) -> Self {
        let citations = extract_citations_with_lines(content);
        let Some(file) = ast else {
            return Self {
                parsed_ok: false,
                citations,
                ..Self::default()
            };
        };
        let requires_cfg_test = attrs_require_cfg_test(&file.attrs);
        let file_level_opt_out = file_level_opt_out_reason(file);
        let mut visitor = AstVisitor::new();
        visitor.visit_file(file);
        Self::from_visitor(requires_cfg_test, file_level_opt_out, citations, visitor)
    }

    fn from_visitor(
        requires_cfg_test: bool,
        file_level_opt_out: Option<String>,
        citations: Vec<(String, usize)>,
        visitor: AstVisitor,
    ) -> Self {
        Self {
            parsed_ok: true,
            requires_cfg_test,
            file_level_opt_out,
            citations,
            external_submodules: visitor.external_submodules,
            verified_modules: visitor.verified_modules,
            module_tiers: visitor.module_tiers,
            tier_counts: visitor.tier_counts,
            formal_proof_bindings: visitor.formal_proof_bindings,
            module_spans: visitor.module_spans,
            non_vacuous_deterministic_modules: visitor.non_vacuous_deterministic_modules,
            vacuous_deterministic_modules: visitor.vacuous_deterministic_modules,
            stochastic_modules: visitor.stochastic_modules,
            declared_item_maturities: visitor.declared_item_maturities,
            has_global_allocator: visitor.has_global_allocator,
            has_zero_alloc_call: visitor.has_zero_alloc_call,
            has_zero_alloc_proof: visitor.has_zero_alloc_proof,
            has_seeded_rng: visitor.has_seeded_rng,
            has_unseeded_rng: visitor.has_unseeded_rng,
            has_golden_fixture: visitor.has_golden_fixture,
            maturity_asserts: visitor.maturity_asserts,
            active_funcs: visitor.active_funcs,
            has_vacuous_bypass: visitor.has_vacuous_bypass,
            vacuous_bypass_line: visitor.vacuous_bypass_line,
            has_verification_macro: visitor.has_verification_macro,
            first_unverified_fn: visitor.first_unverified_fn,
            total_funcs: visitor.total_funcs,
            total_asserts: visitor.total_asserts,
            verified_funcs: visitor.verified_funcs,
            verified_asserts: visitor.verified_asserts,
            prod_funcs: visitor.prod_funcs,
            prod_asserts: visitor.prod_asserts,
            verified_prod_funcs: visitor.verified_prod_funcs,
            verified_prod_asserts: visitor.verified_prod_asserts,
            test_funcs: visitor.test_funcs,
            test_asserts: visitor.test_asserts,
            verified_test_funcs: visitor.verified_test_funcs,
            verified_test_asserts: visitor.verified_test_asserts,
            semantic_integrity_funcs: visitor.semantic_integrity_funcs,
            opted_out_funcs: visitor.opted_out_funcs,
            opted_out_prod_funcs: visitor.opted_out_prod_funcs,
            opted_out_prod_reasons: visitor.opted_out_prod_reasons,
            alloc_ok_prod_reasons: visitor.alloc_ok_prod_reasons,
            opted_out: visitor.opted_out,
            opt_outs: visitor.opt_outs,
            legacy_funcs: visitor.legacy_funcs,
            unscoped_unverified_funcs: visitor.unscoped_unverified_funcs,
            unscoped_unverified_prod_funcs: visitor.unscoped_unverified_prod_funcs,
        }
    }
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<FileAstSummary>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traceability::AstCache;

    #[test]
    fn summary_captures_fused_submodules_evidence_and_assert_counts() {
        let src = r#"
//! [cite:demo_mod]
#![verified_engine::verified(opt_out = "testing")]
#[path = "custom_sub.rs"]
mod custom;
mod regular;
#[cfg(test)]
mod ignored_tests;

const GOLDEN: f64 = 1.25;

#[verified]
fn verified_kernel() {
    let mut rng = rand::SeedableRng::seed_from_u64(42);
    assert!(GOLDEN > 0.0);
    assert_eq!(1, 1);
    let _ = rng;
}

fn plain_helper() {
    assert!(true);
}
"#;
        let summary = FileAstSummary::from_source(src);
        assert!(summary.parsed_ok);
        assert_eq!(summary.citations, vec![("demo_mod".to_string(), 2)]);
        assert_eq!(summary.file_level_opt_out.as_deref(), Some("testing"));
        assert_eq!(summary.external_submodules.len(), 2);
        assert_eq!(summary.external_submodules[0].ident, "custom");
        assert_eq!(
            summary.external_submodules[0].custom_path.as_deref(),
            Some("custom_sub.rs")
        );
        assert_eq!(summary.external_submodules[1].ident, "regular");
        assert_eq!(summary.external_submodules[1].custom_path, None);
        assert!(summary.has_golden_fixture);
        assert!(summary.has_seeded_rng);
        assert_eq!(summary.total_funcs, 2);
        assert_eq!(summary.verified_funcs, 1);
        assert_eq!(summary.verified_asserts, 2);
        assert_eq!(summary.total_asserts, 3);
    }

    #[test]
    fn cache_summarize_sources_batch_parallel_cold_and_zero_reparse_warm() {
        let mut cold = AstCache::new();
        let items: Vec<(String, String)> = (0..8)
            .map(|i| {
                (
                    format!("virtual/mod_{i}.rs"),
                    format!("#[verified]\nfn f_{i}() {{ assert_eq!({i}, {i}); }}\n"),
                )
            })
            .collect();
        cold.summarize_sources_batch(items.clone());
        assert_eq!(cold.parse_calls(), 8);
        assert_eq!(cold.len(), 8);
        for i in 0..8 {
            let s = cold
                .get_summary(&format!("virtual/mod_{i}.rs"))
                .expect("summary cached");
            assert_eq!(s.verified_funcs, 1);
            assert_eq!(s.verified_asserts, 1);
        }

        let mut warm = AstCache::new();
        for (path, content) in &items {
            warm.insert_source(path.clone(), content.clone());
        }
        assert_eq!(warm.parse_calls(), 8);
        warm.summarize_sources_batch(items);
        assert_eq!(
            warm.parse_calls(),
            8,
            "warm entries cache must summarize in place without re-parsing"
        );
        assert_eq!(warm.len(), 8);
    }
}
