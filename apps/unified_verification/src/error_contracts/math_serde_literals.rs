use crate::ast_helpers::format_file_line;
use oxidize_traceability::traceability::AstCache;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::{Attribute, Expr, ExprCall, ExprStruct, Item, Lit, Member, Path as SynPath};

const MATH_SERDE_REL_PATH: &str = "crates/01_pure/math_commons/src/error/math_serde.rs";

struct KnownMathReasons {
    numerical: HashSet<String>,
    conversion: HashSet<String>,
}

fn extract_str_lit(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Lit(expr_lit) => match &expr_lit.lit {
            Lit::Str(lit) => Some(lit.value()),
            _ => None,
        },
        Expr::Group(group) => extract_str_lit(&group.expr),
        _ => None,
    }
}

fn extract_const_str_slice(expr: &Expr) -> HashSet<String> {
    let inner = match expr {
        Expr::Reference(r) => &*r.expr,
        other => other,
    };
    let Expr::Array(arr) = inner else {
        return HashSet::new();
    };
    arr.elems.iter().filter_map(extract_str_lit).collect()
}

fn load_known_reasons(workspace_root: &Path, cache: &mut AstCache) -> Option<KnownMathReasons> {
    let serde_path = workspace_root.join(MATH_SERDE_REL_PATH);
    if !serde_path.is_file() {
        return None;
    }
    let ast = cache
        .get_or_load_fs(&serde_path)
        .and_then(|entry| entry.ast.as_ref())?;
    let mut numerical = HashSet::new();
    let mut conversion = HashSet::new();
    for item in &ast.items {
        let Item::Const(item_const) = item else {
            continue;
        };
        let name = item_const.ident.to_string();
        if name == "KNOWN_NUMERICAL_REASONS" {
            numerical = extract_const_str_slice(&item_const.expr);
        } else if name == "KNOWN_CONVERSION_REASONS" {
            conversion = extract_const_str_slice(&item_const.expr);
        }
    }
    Some(KnownMathReasons {
        numerical,
        conversion,
    })
}

fn has_cfg_test_attr(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| {
        if !attr.path().is_ident("cfg") {
            return false;
        }
        let mut is_test = false;
        let _ = attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("test") {
                is_test = true;
            }
            Ok(())
        });
        is_test
    })
}

fn path_last_two(path: &SynPath) -> (Option<String>, Option<String>) {
    let mut iter = path.segments.iter().rev();
    let last = iter.next().map(|s| s.ident.to_string());
    let prev = iter.next().map(|s| s.ident.to_string());
    (prev, last)
}

fn is_test_source_path(path: &Path) -> bool {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    if file_name == "tests.rs" || file_name.ends_with("_tests.rs") {
        return true;
    }
    path.components().any(|c| {
        matches!(
            c.as_os_str().to_str(),
            Some("tests" | "benches" | "examples")
        )
    })
}

fn collect_crate_src_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            if matches!(name, "target" | "tests" | "benches" | "examples") {
                continue;
            }
            collect_crate_src_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs")
            && !is_test_source_path(&path)
        {
            out.push(path);
        }
    }
}

struct MathLiteralVisitor<'a> {
    rel_path: &'a str,
    known: &'a KnownMathReasons,
    violations: &'a mut Vec<String>,
}

impl MathLiteralVisitor<'_> {
    fn check_reason(&mut self, kind: &str, reason: &str, line: usize) {
        let table = if kind == "ConversionError" {
            &self.known.conversion
        } else {
            &self.known.numerical
        };
        if !table.contains(reason) {
            let loc = format_file_line(self.rel_path, line);
            self.violations.push(format!(
                "[!] Unregistered `MathError::{kind}` literal at {loc}: `{reason}` is missing from `crates/01_pure/math_commons/src/error/math_serde.rs`"
            ));
        }
    }
}

impl<'ast> Visit<'ast> for MathLiteralVisitor<'_> {
    fn visit_item_mod(&mut self, node: &'ast syn::ItemMod) {
        if has_cfg_test_attr(&node.attrs) {
            return;
        }
        visit::visit_item_mod(self, node);
    }

    fn visit_item_fn(&mut self, node: &'ast syn::ItemFn) {
        if has_cfg_test_attr(&node.attrs) {
            return;
        }
        visit::visit_item_fn(self, node);
    }

    fn visit_item_impl(&mut self, node: &'ast syn::ItemImpl) {
        if has_cfg_test_attr(&node.attrs) {
            return;
        }
        visit::visit_item_impl(self, node);
    }

    fn visit_expr_struct(&mut self, node: &'ast ExprStruct) {
        let (_, last) = path_last_two(&node.path);
        if matches!(last.as_deref(), Some("NumericalError" | "ConversionError")) {
            let kind = last.as_deref().unwrap_or("NumericalError");
            for field in &node.fields {
                let Member::Named(ident) = &field.member else {
                    continue;
                };
                if ident == "reason"
                    && let Some(reason) = extract_str_lit(&field.expr)
                {
                    let line = field.expr.span().start().line;
                    self.check_reason(kind, &reason, line);
                }
            }
        }
        visit::visit_expr_struct(self, node);
    }

    fn visit_expr_call(&mut self, node: &'ast ExprCall) {
        if let Expr::Path(expr_path) = &*node.func {
            let (prev, last) = path_last_two(&expr_path.path);
            if prev.as_deref() == Some("MathError")
                && last.as_deref() == Some("from")
                && node.args.len() == 1
                && let Some(arg) = node.args.first()
                && let Some(reason) = extract_str_lit(arg)
            {
                self.check_reason("NumericalError", &reason, arg.span().start().line);
            } else if last.as_deref() == Some("require")
                && node.args.len() == 2
                && let Some(arg) = node.args.iter().nth(1)
                && let Some(reason) = extract_str_lit(arg)
            {
                self.check_reason("NumericalError", &reason, arg.span().start().line);
            }
        }
        visit::visit_expr_call(self, node);
    }
}

pub(super) fn check_math_serde_literals(
    workspace_root: &Path,
    cache: &mut AstCache,
    violations: &mut Vec<String>,
) {
    let Some(known) = load_known_reasons(workspace_root, cache) else {
        return;
    };
    let crates_dir = workspace_root.join("crates");
    if !crates_dir.is_dir() {
        return;
    }
    let mut files = Vec::new();
    collect_crate_src_files(&crates_dir, &mut files);
    for file_path in files {
        let rel = file_path
            .strip_prefix(workspace_root)
            .unwrap_or(&file_path)
            .to_string_lossy()
            .replace('\\', "/");
        if rel == MATH_SERDE_REL_PATH {
            continue;
        }
        let Some(ast) = cache
            .get_or_load_fs(&file_path)
            .and_then(|entry| entry.ast.as_ref())
        else {
            continue;
        };
        let mut visitor = MathLiteralVisitor {
            rel_path: &rel,
            known: &known,
            violations,
        };
        visitor.visit_file(ast);
    }
}
