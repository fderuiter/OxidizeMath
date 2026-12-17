use std::path::{Path, PathBuf};
use syn::spanned::Spanned;
use syn::visit::Visit;

struct CloneDetectorVisitor<'a> {
    file_path: &'a Path,
    exemptions: &'a [crate::whitelist::IndexGuardExemption],
    skip_clone_patterns: bool,
    index_clones: Vec<(Option<String>, usize)>,
    color_clones: Vec<(String, usize)>,
    swapped_index_calls: Vec<index_guard::SwappedIndexCall>,
    current_fn: Option<String>,
    cast_u8_count: usize,
    mul_255_count: usize,
}

impl<'a> CloneDetectorVisitor<'a> {
    fn new(
        file_path: &'a Path,
        exemptions: &'a [crate::whitelist::IndexGuardExemption],
        skip_clone_patterns: bool,
    ) -> Self {
        Self {
            file_path,
            exemptions,
            skip_clone_patterns,
            index_clones: Vec::new(),
            color_clones: Vec::new(),
            swapped_index_calls: Vec::new(),
            current_fn: None,
            cast_u8_count: 0,
            mul_255_count: 0,
        }
    }

    fn visit_fn_scope<F>(&mut self, sig: &syn::Signature, visit_inner: F)
    where
        F: FnOnce(&mut Self),
    {
        let fn_name = sig.ident.to_string();
        let fn_line = sig.span().start().line;
        let prev_fn = self.current_fn.replace(fn_name.clone());
        let prev_casts = std::mem::take(&mut self.cast_u8_count);
        let prev_muls = std::mem::take(&mut self.mul_255_count);

        visit_inner(self);

        if !self.skip_clone_patterns && self.cast_u8_count >= 3 && self.mul_255_count >= 3 {
            self.color_clones.push((fn_name, fn_line));
        }

        self.current_fn = prev_fn;
        self.cast_u8_count = prev_casts;
        self.mul_255_count = prev_muls;
    }

    fn is_index_atom(expr: &syn::Expr) -> bool {
        match expr {
            syn::Expr::Path(p) => p.path.get_ident().is_some(),
            syn::Expr::Field(f) => {
                matches!(&f.member, syn::Member::Named(id) if matches!(id.to_string().as_str(), "cols" | "width"))
                    && Self::is_index_atom(&f.base)
            }
            syn::Expr::Paren(p) => Self::is_index_atom(&p.expr),
            syn::Expr::Cast(c) => Self::is_index_atom(&c.expr),
            _ => false,
        }
    }

    fn is_a_b_plus_c(expr: &syn::Expr) -> bool {
        if let syn::Expr::Binary(i) = expr
            && let syn::BinOp::Add(_) = i.op
        {
            let left_is_mul =
                matches!(*i.left, syn::Expr::Binary(ref b) if matches!(b.op, syn::BinOp::Mul(_)));
            let right_is_mul =
                matches!(*i.right, syn::Expr::Binary(ref b) if matches!(b.op, syn::BinOp::Mul(_)));

            if left_is_mul || right_is_mul {
                let (mul_expr, other_expr) = if left_is_mul {
                    (&*i.left, &*i.right)
                } else {
                    (&*i.right, &*i.left)
                };

                if let syn::Expr::Binary(b) = mul_expr
                    && Self::is_index_atom(&b.left)
                    && Self::is_index_atom(&b.right)
                    && Self::is_index_atom(other_expr)
                {
                    return true;
                }
            }
        }
        false
    }

    #[cfg(test)]
    pub(crate) fn normalized_body_hash(sig: &syn::Signature, block: &syn::Block) -> Option<u64> {
        cross_file_clones::hash_normalized_fn_body(sig, block)
    }

    // Recursive check if any sub-expression contains A * B + C
    fn contains_a_b_plus_c(expr: &syn::Expr) -> bool {
        if Self::is_a_b_plus_c(expr) {
            return true;
        }
        // Very basic recursion for common wrappers like parenthesis
        match expr {
            syn::Expr::Paren(p) => Self::contains_a_b_plus_c(&p.expr),
            syn::Expr::Block(b) => {
                if let Some(syn::Stmt::Expr(e, _)) = b.block.stmts.last() {
                    Self::contains_a_b_plus_c(e)
                } else {
                    false
                }
            }
            syn::Expr::Cast(c) => Self::contains_a_b_plus_c(&c.expr),
            _ => false,
        }
    }
}

impl<'ast> Visit<'ast> for CloneDetectorVisitor<'_> {
    fn visit_item_fn(&mut self, i: &'ast syn::ItemFn) {
        self.visit_fn_scope(&i.sig, |v| syn::visit::visit_item_fn(v, i));
    }

    fn visit_impl_item_fn(&mut self, i: &'ast syn::ImplItemFn) {
        self.visit_fn_scope(&i.sig, |v| syn::visit::visit_impl_item_fn(v, i));
    }

    fn visit_trait_item_fn(&mut self, i: &'ast syn::TraitItemFn) {
        self.visit_fn_scope(&i.sig, |v| syn::visit::visit_trait_item_fn(v, i));
    }

    fn visit_expr_call(&mut self, i: &'ast syn::ExprCall) {
        if let Some(hit) = index_guard::check_swapped_2d_index_call(
            i,
            self.file_path,
            self.current_fn.as_deref(),
            self.exemptions,
        ) {
            self.swapped_index_calls.push(hit);
        }
        syn::visit::visit_expr_call(self, i);
    }

    fn visit_expr_index(&mut self, i: &'ast syn::ExprIndex) {
        if !self.skip_clone_patterns && Self::contains_a_b_plus_c(&i.index) {
            self.index_clones
                .push((self.current_fn.clone(), i.span().start().line));
        }
        syn::visit::visit_expr_index(self, i);
    }

    fn visit_expr_binary(&mut self, i: &'ast syn::ExprBinary) {
        if let syn::BinOp::Mul(_) = i.op {
            let is_255 = |expr: &syn::Expr| {
                if let syn::Expr::Lit(syn::ExprLit {
                    lit: syn::Lit::Float(f),
                    ..
                }) = expr
                {
                    f.base10_parse::<f64>().unwrap_or(0.0) == 255.0
                } else if let syn::Expr::Lit(syn::ExprLit {
                    lit: syn::Lit::Int(int_lit),
                    ..
                }) = expr
                {
                    int_lit.base10_parse::<u32>().unwrap_or(0) == 255
                } else {
                    false
                }
            };
            if is_255(&i.left) || is_255(&i.right) {
                self.mul_255_count += 1;
            }
        }
        syn::visit::visit_expr_binary(self, i);
    }

    fn visit_expr_cast(&mut self, i: &'ast syn::ExprCast) {
        if let syn::Type::Path(p) = &*i.ty
            && p.path.is_ident("u8")
        {
            self.cast_u8_count += 1;
        }
        syn::visit::visit_expr_cast(self, i);
    }
}

pub(crate) use index_guard::format_clone_findings;

#[cfg(test)]
pub(crate) fn detect_clones_in_ast(path: &Path, ast: &syn::File) -> Vec<String> {
    detect_clones_in_ast_with_exemptions(path, ast, &[])
}

pub(crate) fn detect_clones_in_ast_with_exemptions(
    path: &Path,
    ast: &syn::File,
    exemptions: &[crate::whitelist::IndexGuardExemption],
) -> Vec<String> {
    let path_str = crate::whitelist::lossy_slash_path(path);
    let skip_clone_patterns = path_str.contains("types.rs");
    let mut clone_visitor = CloneDetectorVisitor::new(path, exemptions, skip_clone_patterns);
    clone_visitor.visit_file(ast);
    let mut findings = format_clone_findings(
        &path_str,
        &clone_visitor.index_clones,
        &clone_visitor.color_clones,
    );
    findings.extend(index_guard::format_swapped_index_findings(
        &path_str,
        &clone_visitor.swapped_index_calls,
    ));
    findings
}

pub fn run_clone_detector() -> bool {
    let mut cache = oxidize_traceability::traceability::AstCache::new();
    run_clone_detector_with_cache(&mut cache)
}

fn is_clone_detector_candidate(path_str: &str) -> bool {
    let norm = path_str.replace('\\', "/");
    let rel = norm.trim_start_matches("./");
    if !rel.ends_with(".rs") {
        return false;
    }
    let in_first_party = rel.starts_with("crates/")
        || rel.starts_with("apps/")
        || rel.starts_with("math_explorer/")
        || rel.starts_with("math_explorer_gui/");
    in_first_party
        && !rel.contains("/target/")
        && !rel.contains("unified_verification")
        && !rel.contains("colormap.rs")
}

pub(crate) fn run_clone_detector_for_files_with_cache(
    files: &[String],
    cache: &mut oxidize_traceability::traceability::AstCache,
) -> bool {
    let whitelist = crate::whitelist::load_workspace_whitelist();
    let candidates: Vec<&Path> = files
        .iter()
        .filter(|p| is_clone_detector_candidate(p))
        .map(Path::new)
        .filter(|p| p.is_file() && !whitelist.is_vendored_file(p))
        .collect();
    if candidates.is_empty() {
        return true;
    }
    let exemptions = match index_guard::load_index_guard_exemptions() {
        Ok(list) => list,
        Err(err) => {
            println!("[!] Failed to load [index_guard] exemptions: {err}");
            return false;
        }
    };
    println!(
        "Running Clone Detector on {} staged Rust file(s)...",
        candidates.len()
    );
    let mut flags_found = 0;
    for path in candidates {
        if let Some(ast) = cache.get_or_load_fs(path).and_then(|e| e.ast.as_ref()) {
            let findings = detect_clones_in_ast_with_exemptions(path, ast, &exemptions);
            for msg in &findings {
                println!("{msg}");
            }
            flags_found += findings.len();
        }
    }
    flags_found == 0
}

pub fn run_clone_detector_with_cache(
    cache: &mut oxidize_traceability::traceability::AstCache,
) -> bool {
    println!("Running Clone Detector on first-party repository...");
    let exemptions = match index_guard::load_index_guard_exemptions() {
        Ok(list) => list,
        Err(err) => {
            println!("[!] Failed to load [index_guard] exemptions: {err}");
            return false;
        }
    };
    let mut flags_found = 0;
    let ws_root = crate::manifest_cache::workspace_root_dir();
    let first_party_dirs: Vec<PathBuf> = ["crates", "apps", "math_explorer", "math_explorer_gui"]
        .iter()
        .map(|dir| crate::manifest_cache::resolve_workspace_path_from(&ws_root, dir))
        .collect();
    let whitelist = crate::whitelist::load_workspace_whitelist();
    let scan_paths: Vec<PathBuf> =
        crate::utils::collect_rs_files_filtered(&first_party_dirs, &["target"])
            .into_iter()
            .filter(|path| {
                let path_str = crate::whitelist::lossy_slash_path(path);
                !whitelist.is_vendored_file(path)
                    && !path_str.contains("unified_verification")
                    && !path_str.contains("colormap.rs")
            })
            .collect();
    cache.preload_sources(&scan_paths);
    let mut cross_file_acc = cross_file_clones::CrossFileCloneAccumulator::default();
    for path in &scan_paths {
        if let Some(ast) = cache.get_or_load_fs(path).and_then(|e| e.ast.as_ref()) {
            let findings = detect_clones_in_ast_with_exemptions(path, ast, &exemptions);
            for msg in &findings {
                println!("{msg}");
            }
            flags_found += findings.len();
            if !crate::whitelist::lossy_slash_path(path).contains("types.rs") {
                cross_file_acc.record_file(path, ast);
            }
        }
    }
    let cross_file_findings = cross_file_acc.finish();
    for msg in &cross_file_findings {
        println!("{msg}");
    }
    flags_found += cross_file_findings.len();

    println!("Clone detector finished. Flagged {} patterns.", flags_found);
    flags_found == 0
}

mod cross_file_clones;
mod deps_scan;
mod index_guard;

pub use deps_scan::run_ast_visitor;
#[cfg(test)]
use deps_scan::{
    MaliciousCodeVisitor, extract_crates_io_dep_paths, may_contain_malicious_call,
    resolve_target_triple,
};

#[cfg(test)]
mod tests;
