use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use proc_macro2::TokenTree;
use quote::ToTokens;
use syn::visit::{self, Visit};

const MIN_STATEMENTS: usize = 15;
const MIN_TOKENS: usize = 150;

/// Pre-existing cross-file clones outside this refactor's scope (ratcheted baseline).
const LEGACY_EXEMPT_PAIRS: &[(&str, &str)] = &[
    (
        "crates/03_domains/domain_or/src/or/scheduling/cpm.rs",
        "crates/03_domains/domain_or/src/or/scheduling/rcpsp.rs",
    ),
    (
        "apps/gui_workbench_pure_math/src/tabs/geometry_topology/curvature_export.rs",
        "apps/gui_workbench_pure_math/src/tabs/geometry_topology/riemannian_studio/export.rs",
    ),
    (
        "apps/gui_workbench_pure_math/src/tabs/geometry_topology/curvature_export.rs",
        "apps/gui_workbench_pure_math/src/tabs/geometry_topology/surface_morphogenesis/export.rs",
    ),
];

fn is_legacy_exempt_pair(a: &str, b: &str) -> bool {
    LEGACY_EXEMPT_PAIRS.iter().any(|&(p1, p2)| {
        (a.ends_with(p1) && b.ends_with(p2)) || (a.ends_with(p2) && b.ends_with(p1))
    })
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[derive(Debug, Clone)]
struct FunctionFingerprint {
    path: String,
    fn_name: String,
    line: usize,
    body_hash: u64,
    normalized_body: String,
}

fn has_test_attr(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|attr| {
        if attr.path().is_ident("test") {
            return true;
        }
        if attr.path().is_ident("cfg") {
            let tokens = attr.meta.to_token_stream().to_string();
            return tokens.contains("test");
        }
        false
    })
}

fn is_test_path(path_str: &str) -> bool {
    let norm = path_str.replace('\\', "/");
    norm.contains("/tests/")
        || norm.ends_with("_tests.rs")
        || norm.ends_with("/tests.rs")
        || norm.contains("/benches/")
        || norm.contains("/examples/")
}

struct BindingCollector {
    locals: HashSet<String>,
    stmt_count: usize,
}

impl BindingCollector {
    fn new() -> Self {
        Self {
            locals: HashSet::new(),
            stmt_count: 0,
        }
    }

    fn register_ident(&mut self, ident: &syn::Ident) {
        let name = ident.to_string();
        if name == "self" || name == "_" {
            return;
        }
        self.locals.insert(name);
    }

    fn collect_pat(&mut self, pat: &syn::Pat) {
        match pat {
            syn::Pat::Ident(pat_ident) => self.register_ident(&pat_ident.ident),
            syn::Pat::Tuple(t) => {
                for elem in &t.elems {
                    self.collect_pat(elem);
                }
            }
            syn::Pat::TupleStruct(ts) => {
                for elem in &ts.elems {
                    self.collect_pat(elem);
                }
            }
            syn::Pat::Struct(s) => {
                for field in &s.fields {
                    self.collect_pat(&field.pat);
                }
            }
            syn::Pat::Reference(r) => self.collect_pat(&r.pat),
            syn::Pat::Slice(s) => {
                for elem in &s.elems {
                    self.collect_pat(elem);
                }
            }
            syn::Pat::Type(t) => self.collect_pat(&t.pat),
            _ => {}
        }
    }
}

impl<'ast> Visit<'ast> for BindingCollector {
    fn visit_stmt(&mut self, stmt: &'ast syn::Stmt) {
        self.stmt_count += 1;
        if let syn::Stmt::Local(local) = stmt {
            self.collect_pat(&local.pat);
        }
        visit::visit_stmt(self, stmt);
    }

    fn visit_expr_for_loop(&mut self, expr: &'ast syn::ExprForLoop) {
        self.collect_pat(&expr.pat);
        visit::visit_expr_for_loop(self, expr);
    }

    fn visit_expr_closure(&mut self, expr: &'ast syn::ExprClosure) {
        for input in &expr.inputs {
            self.collect_pat(input);
        }
        visit::visit_expr_closure(self, expr);
    }
}

fn normalize_tokens(
    stream: proc_macro2::TokenStream,
    locals: &HashSet<String>,
    out: &mut Vec<String>,
) {
    for tree in stream {
        match tree {
            TokenTree::Group(group) => {
                let (open, close) = match group.delimiter() {
                    proc_macro2::Delimiter::Parenthesis => ("(", ")"),
                    proc_macro2::Delimiter::Brace => ("{", "}"),
                    proc_macro2::Delimiter::Bracket => ("[", "]"),
                    proc_macro2::Delimiter::None => ("", ""),
                };
                if !open.is_empty() {
                    out.push(open.to_string());
                }
                normalize_tokens(group.stream(), locals, out);
                if !close.is_empty() {
                    out.push(close.to_string());
                }
            }
            TokenTree::Ident(ident) => {
                let name = ident.to_string();
                if locals.contains(&name) {
                    out.push("$v".to_string());
                } else {
                    out.push(name);
                }
            }
            TokenTree::Punct(punct) => out.push(punct.as_char().to_string()),
            TokenTree::Literal(lit) => out.push(lit.to_string()),
        }
    }
}

fn fingerprint_function(
    path_str: &str,
    sig: &syn::Signature,
    block: &syn::Block,
) -> Option<FunctionFingerprint> {
    let mut collector = BindingCollector::new();
    for input in &sig.inputs {
        if let syn::FnArg::Typed(pat_type) = input {
            collector.collect_pat(&pat_type.pat);
        }
    }
    collector.visit_block(block);
    if collector.stmt_count < MIN_STATEMENTS {
        return None;
    }

    let mut tokens = Vec::new();
    normalize_tokens(block.to_token_stream(), &collector.locals, &mut tokens);
    if tokens.len() < MIN_TOKENS {
        return None;
    }

    let normalized_body = tokens.join(" ");
    let body_hash = fnv1a_64(normalized_body.as_bytes());
    Some(FunctionFingerprint {
        path: path_str.to_string(),
        fn_name: sig.ident.to_string(),
        line: sig.ident.span().start().line,
        body_hash,
        normalized_body,
    })
}

#[cfg(test)]
pub(crate) fn hash_normalized_fn_body(sig: &syn::Signature, block: &syn::Block) -> Option<u64> {
    fingerprint_function("<synthetic>", sig, block).map(|fp| fp.body_hash)
}

struct FunctionCollector {
    path_str: String,
    fingerprints: Vec<FunctionFingerprint>,
}

impl<'ast> Visit<'ast> for FunctionCollector {
    fn visit_item_mod(&mut self, item: &'ast syn::ItemMod) {
        if has_test_attr(&item.attrs) || item.ident == "tests" {
            return;
        }
        visit::visit_item_mod(self, item);
    }

    fn visit_item_fn(&mut self, item: &'ast syn::ItemFn) {
        if has_test_attr(&item.attrs) {
            return;
        }
        if let Some(fp) = fingerprint_function(&self.path_str, &item.sig, &item.block) {
            self.fingerprints.push(fp);
        }
        visit::visit_item_fn(self, item);
    }

    fn visit_impl_item_fn(&mut self, item: &'ast syn::ImplItemFn) {
        if has_test_attr(&item.attrs) {
            return;
        }
        if let Some(fp) = fingerprint_function(&self.path_str, &item.sig, &item.block) {
            self.fingerprints.push(fp);
        }
        visit::visit_impl_item_fn(self, item);
    }
}

/// Accumulates normalized function fingerprints across files to detect cross-file clones.
#[derive(Default)]
pub(crate) struct CrossFileCloneAccumulator {
    groups: BTreeMap<(u64, String), Vec<FunctionFingerprint>>,
}

impl CrossFileCloneAccumulator {
    pub(crate) fn record_file(&mut self, path: &Path, ast: &syn::File) {
        let path_str = crate::whitelist::lossy_slash_path(path);
        if is_test_path(&path_str) {
            return;
        }
        let mut collector = FunctionCollector {
            path_str,
            fingerprints: Vec::new(),
        };
        collector.visit_file(ast);
        for fp in collector.fingerprints {
            self.groups
                .entry((fp.body_hash, fp.normalized_body.clone()))
                .or_default()
                .push(fp);
        }
    }

    pub(crate) fn finish(self) -> Vec<String> {
        let mut findings = Vec::new();
        for entries in self.groups.values() {
            let unique_paths: HashSet<&str> = entries.iter().map(|e| e.path.as_str()).collect();
            if unique_paths.len() < 2 {
                continue;
            }
            let first = &entries[0];
            let loc_first = crate::ast_helpers::format_file_line(&first.path, first.line);
            for other in entries.iter().skip(1) {
                if other.path == first.path || is_legacy_exempt_pair(&first.path, &other.path) {
                    continue;
                }
                let loc_other = crate::ast_helpers::format_file_line(&other.path, other.line);
                findings.push(format!(
                    "[!] Code Clone Detected: Cross-file normalized function clone between {loc_first} (fn `{}`) and {loc_other} (fn `{}`)\n  Hint: Extract duplicated kernel logic into a shared crate (e.g. `math_scalars` or `engine_linalg`) instead of duplicating function bodies across files.",
                    first.fn_name, other.fn_name
                ));
            }
        }
        findings
    }
}

/// Detects normalized function body clones duplicated across distinct Rust files.
#[cfg(test)]
pub(crate) fn detect_cross_file_function_clones(files: &[(&Path, &syn::File)]) -> Vec<String> {
    let mut acc = CrossFileCloneAccumulator::default();
    for (path, ast) in files {
        acc.record_file(path, ast);
    }
    acc.finish()
}
