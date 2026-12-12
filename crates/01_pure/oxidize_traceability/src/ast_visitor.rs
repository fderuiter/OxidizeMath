mod attrs;
mod debt;
mod maturity;
mod pyramid;
mod vacuous;
mod visit_impl;

pub use attrs::{
    attrs_mark_test_fn, attrs_require_cfg_test, extract_alloc_ok_reasons_from_attr,
    extract_opt_out_reasons_from_attr,
};
pub use debt::{collect_ast_file_alloc_ok_reasons, collect_ast_file_debt};
pub use pyramid::FormalProofMacroBinding;

use attrs::{attrs_require_cfg_test_filtered, extract_opt_outs_filtered, scan_attributes};
pub(crate) use maturity::ZeroAllocTargetTracker;
use scientific_metadata::theory::MaturityTier;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use syn::Attribute;
use vacuous::span_line;

/// Out-of-line module declaration (`mod foo;` or `#[path = "..."] mod foo;`) discovered in an AST.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExternalSubmodule {
    /// Declared module identifier.
    pub ident: String,
    /// Optional explicit `#[path = "..."]` attribute value.
    pub custom_path: Option<String>,
}

/// Returns the first file-level inner `opt_out` reason declared on `ast`, if any.
pub fn file_level_opt_out_reason(ast: &syn::File) -> Option<String> {
    extract_opt_outs_filtered(&ast.attrs, true, false)
        .into_iter()
        .next()
}

/// Returns `true` when `filepath` resides in a dedicated test, benchmark, or example path.
pub fn is_dedicated_test_path(filepath: &Path) -> bool {
    let stem = filepath.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    if stem == "tests" || stem.ends_with("_tests") || stem.starts_with("tests_") {
        return true;
    }
    filepath.components().any(|c| {
        matches!(
            c.as_os_str().to_str(),
            Some("tests" | "benches" | "examples")
        )
    })
}

/// Single-pass `syn` visitor collecting verification attributes, citations, and stochastic integrity metrics.
pub struct AstVisitor {
    /// Registered module keys verified via macros, `#[embed_theory]`, or `[cite:...]` annotations.
    pub verified_modules: Vec<String>,
    /// Verification tier (`Deterministic` or `Stochastic`) recorded per module key.
    pub module_tiers: HashMap<String, String>,
    /// Per-tier verification macro counts across the 6-tier scientific pyramid.
    pub tier_counts: BTreeMap<String, usize>,
    /// Structured `Tier6_Formal` proof and theorem bindings extracted from `formal_proof_verification!`.
    pub formal_proof_bindings: Vec<FormalProofMacroBinding>,
    /// First 1-indexed source line recorded for each verified module key.
    pub module_spans: HashMap<String, usize>,
    /// Modules with a non-vacuous `theory_verification!` deterministic contract (`test = { ... }`).
    pub non_vacuous_deterministic_modules: Vec<String>,
    /// Modules with an empty `theory_verification!` test block and their source line numbers.
    pub vacuous_deterministic_modules: Vec<(String, usize)>,
    /// Modules verified via `stochastic_signature_verification!`.
    pub stochastic_modules: Vec<String>,
    /// Explicit item-level `MaturityTier` declarations (`(type_name, tier, line)`).
    pub declared_item_maturities: Vec<(String, MaturityTier, usize)>,
    /// Whether this file installs `VerifiedAllocator` via `#[global_allocator]`.
    pub has_global_allocator: bool,
    /// Whether this file invokes `VerifiedEngine::run_verified` or `lock_allocations`.
    pub has_zero_alloc_call: bool,
    /// Whether this file contains both `#[global_allocator]` and a `run_verified`/`lock_allocations` call.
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
    /// Whether the file invokes `theory_verification!` or `stochastic_signature_verification!`.
    pub has_verification_macro: bool,
    /// Name and 1-indexed line of the first function missing `#[verified]` when not opted out.
    pub first_unverified_fn: Option<(String, usize)>,
    /// Total function items visited in the file.
    pub total_funcs: usize,
    /// Total assertion macro invocations visited across functions and verification macros.
    pub total_asserts: usize,
    /// Count of functions carrying `#[verified]` or `#[embed_theory]`.
    pub verified_funcs: usize,
    /// Count of assertions occurring inside verified functions and verification macros.
    pub verified_asserts: usize,
    /// Total non-test production functions visited in the file.
    pub prod_funcs: usize,
    /// Total assertions recorded inside non-test production functions.
    pub prod_asserts: usize,
    /// Count of `#[verified]` non-test production functions.
    pub verified_prod_funcs: usize,
    /// Assertions recorded inside `#[verified]` non-test production functions.
    pub verified_prod_asserts: usize,
    /// Total test-scoped functions (`#[test]`, `#[cfg(test)]`, dedicated test files, or verification macros).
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
    /// Count of non-test production functions exempted via explicit or inherited `opt_out`.
    pub opted_out_prod_funcs: usize,
    /// Per-reason counts of non-test production functions exempted via explicit or inherited `opt_out`.
    pub opted_out_prod_reasons: BTreeMap<String, usize>,
    /// Per-reason counts of non-test production functions carrying `#[verified(alloc_ok = "...")]`.
    pub alloc_ok_prod_reasons: BTreeMap<String, usize>,
    /// Out-of-line child module identifiers (`mod foo;`) discovered in the file.
    pub active_submodules: Vec<String>,
    /// Structured out-of-line child module declarations including optional `#[path = "..."]`.
    pub external_submodules: Vec<ExternalSubmodule>,
    /// Whether the active scope is opted out of verification tracking (`opt_out`).
    pub opted_out: bool,
    /// Ordered list of `opt_out` reason strings encountered across file and item attributes.
    pub opt_outs: Vec<String>,
    /// Non-test function identifiers ending with `_legacy` discovered in the AST.
    pub legacy_funcs: Vec<String>,
    /// Functions without `#[verified]` or any explicit/enclosing `opt_out` scope.
    pub unscoped_unverified_funcs: usize,
    /// Non-test production functions without `#[verified]` or any explicit/enclosing `opt_out` scope.
    pub unscoped_unverified_prod_funcs: usize,
    in_opt_out_scope: bool,
    active_opt_out_reason: Option<String>,
    in_test_scope: bool,
    fn_assert_stack: Vec<usize>,
}

struct FnScopeGuard {
    prev_opt: bool,
    prev_reason: Option<String>,
    prev_test: bool,
    is_verified: bool,
    fn_in_test: bool,
}

impl Default for AstVisitor {
    fn default() -> Self {
        Self::new()
    }
}

impl AstVisitor {
    /// Constructs a zeroed [`AstVisitor`] ready to inspect a parsed `syn::File`.
    pub fn new() -> Self {
        Self::with_test_scope(false)
    }

    /// Creates a new [`AstVisitor`] with an explicit initial test-scope flag.
    pub fn with_test_scope(initial_test_scope: bool) -> Self {
        Self::with_scope(initial_test_scope, None)
    }

    /// Creates a new [`AstVisitor`] with explicit initial test-scope and inherited `opt_out` reason.
    pub fn with_scope(initial_test_scope: bool, inherited_opt_out: Option<String>) -> Self {
        let has_inherited = inherited_opt_out.is_some();
        Self {
            verified_modules: Vec::new(),
            module_tiers: HashMap::new(),
            tier_counts: BTreeMap::new(),
            formal_proof_bindings: Vec::new(),
            module_spans: HashMap::new(),
            non_vacuous_deterministic_modules: Vec::new(),
            vacuous_deterministic_modules: Vec::new(),
            stochastic_modules: Vec::new(),
            declared_item_maturities: Vec::new(),
            has_global_allocator: false,
            has_zero_alloc_call: false,
            has_zero_alloc_proof: false,
            has_seeded_rng: false,
            has_unseeded_rng: false,
            has_golden_fixture: false,
            maturity_asserts: 0,
            active_funcs: 0,
            has_vacuous_bypass: false,
            vacuous_bypass_line: None,
            has_verification_macro: false,
            first_unverified_fn: None,
            total_funcs: 0,
            total_asserts: 0,
            verified_funcs: 0,
            verified_asserts: 0,
            prod_funcs: 0,
            prod_asserts: 0,
            verified_prod_funcs: 0,
            verified_prod_asserts: 0,
            test_funcs: 0,
            test_asserts: 0,
            verified_test_funcs: 0,
            verified_test_asserts: 0,
            semantic_integrity_funcs: 0,
            opted_out_funcs: 0,
            opted_out_prod_funcs: 0,
            opted_out_prod_reasons: BTreeMap::new(),
            alloc_ok_prod_reasons: BTreeMap::new(),
            active_submodules: Vec::new(),
            external_submodules: Vec::new(),
            opted_out: has_inherited,
            opt_outs: Vec::new(),
            legacy_funcs: Vec::new(),
            unscoped_unverified_funcs: 0,
            unscoped_unverified_prod_funcs: 0,
            in_opt_out_scope: has_inherited,
            active_opt_out_reason: inherited_opt_out,
            in_test_scope: initial_test_scope,
            fn_assert_stack: Vec::new(),
        }
    }

    fn record_module(&mut self, name: String, line: usize) {
        if line > 0 {
            self.module_spans.entry(name.clone()).or_insert(line);
        }
        self.verified_modules.push(name);
    }

    fn record_zero_alloc_call(&mut self) {
        self.has_zero_alloc_call = true;
        if self.has_global_allocator {
            self.has_zero_alloc_proof = true;
        }
    }

    fn accumulate_fn_entry(
        &mut self,
        effective_opt_out: bool,
        has_semantic: bool,
        is_verified: bool,
        fn_in_test: bool,
    ) {
        self.total_funcs += 1;
        if effective_opt_out {
            self.opted_out_funcs += 1;
        } else {
            self.active_funcs += 1;
        }
        if has_semantic {
            self.semantic_integrity_funcs += 1;
        }
        if is_verified {
            self.verified_funcs += 1;
        }
        if fn_in_test {
            self.test_funcs += 1;
            if is_verified {
                self.verified_test_funcs += 1;
            }
        } else {
            self.prod_funcs += 1;
            if is_verified {
                self.verified_prod_funcs += 1;
            }
        }
    }

    fn accumulate_fn_asserts(&mut self, assert_count: usize, is_verified: bool, fn_in_test: bool) {
        self.total_asserts += assert_count;
        if is_verified {
            self.verified_asserts += assert_count;
        }
        if fn_in_test {
            self.test_asserts += assert_count;
            if is_verified {
                self.verified_test_asserts += assert_count;
            }
        } else {
            self.prod_asserts += assert_count;
            if is_verified {
                self.verified_prod_asserts += assert_count;
            }
        }
    }

    fn enter_fn_scope(&mut self, fn_ident: &syn::Ident, attrs: &[Attribute]) -> FnScopeGuard {
        let fn_name = fn_ident.to_string();
        let fn_in_test = self.in_test_scope || attrs_mark_test_fn(attrs);
        if !fn_in_test && fn_name.ends_with("_legacy") {
            self.legacy_funcs.push(fn_name.clone());
        }

        let scanned = scan_attributes(attrs);
        let fn_reason = scanned.opt_outs.first().cloned();
        let fn_has_opt_out = fn_reason.is_some();
        self.opt_outs.extend(scanned.opt_outs);
        for (module_name, line) in scanned.modules_with_lines {
            self.record_module(module_name, line);
        }

        let is_verified = scanned.is_verified && !fn_has_opt_out;
        let effective_opt_out = fn_has_opt_out || (self.in_opt_out_scope && !is_verified);
        if !fn_has_opt_out && !self.in_opt_out_scope && !is_verified {
            self.unscoped_unverified_funcs += 1;
            if !fn_in_test {
                self.unscoped_unverified_prod_funcs += 1;
            }
        }
        let child_opt_out_scope = self.in_opt_out_scope || fn_has_opt_out;
        let child_reason = fn_reason.or_else(|| self.active_opt_out_reason.clone());
        if !fn_in_test && effective_opt_out {
            self.opted_out_prod_funcs += 1;
            if let Some(reason) = &child_reason {
                *self
                    .opted_out_prod_reasons
                    .entry(reason.clone())
                    .or_insert(0) += 1;
            }
        }
        if !fn_in_test && is_verified {
            for reason in &scanned.alloc_oks {
                *self
                    .alloc_ok_prod_reasons
                    .entry(reason.clone())
                    .or_insert(0) += 1;
            }
        }
        if !fn_in_test && !effective_opt_out && !is_verified && self.first_unverified_fn.is_none() {
            self.first_unverified_fn = Some((fn_name, span_line(fn_ident.span())));
        }

        self.accumulate_fn_entry(
            effective_opt_out,
            scanned.has_semantic,
            is_verified,
            fn_in_test,
        );
        let guard = FnScopeGuard {
            prev_opt: self.in_opt_out_scope,
            prev_reason: self.active_opt_out_reason.clone(),
            prev_test: self.in_test_scope,
            is_verified,
            fn_in_test,
        };
        self.in_opt_out_scope = child_opt_out_scope;
        self.active_opt_out_reason = child_reason;
        self.in_test_scope = fn_in_test;
        self.fn_assert_stack.push(0);
        guard
    }

    fn exit_fn_scope(&mut self, guard: FnScopeGuard) {
        let assert_count = self.fn_assert_stack.pop().unwrap_or(0);
        self.accumulate_fn_asserts(assert_count, guard.is_verified, guard.fn_in_test);
        self.in_opt_out_scope = guard.prev_opt;
        self.active_opt_out_reason = guard.prev_reason;
        self.in_test_scope = guard.prev_test;
    }

    fn push_attr_scope(
        &mut self,
        attrs: &[Attribute],
        allow_inner: bool,
    ) -> (bool, Option<String>, bool) {
        let prev = (
            self.in_opt_out_scope,
            self.active_opt_out_reason.clone(),
            self.in_test_scope,
        );
        let reasons = extract_opt_outs_filtered(attrs, allow_inner, true);
        if let Some(first_reason) = reasons.first().cloned() {
            self.in_opt_out_scope = true;
            self.active_opt_out_reason = Some(first_reason);
            self.opt_outs.extend(reasons);
        }
        if attrs_require_cfg_test_filtered(attrs, allow_inner, true) {
            self.in_test_scope = true;
        }
        prev
    }

    fn pop_attr_scope(&mut self, prev: (bool, Option<String>, bool)) {
        self.in_opt_out_scope = prev.0;
        self.active_opt_out_reason = prev.1;
        self.in_test_scope = prev.2;
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "ast_visitor_tests.rs"]
mod pr_tests;
