//! AST `pub use` reachability walker for the primary facade crate (`oxidizemath`).
//!
//! Walks `src/lib.rs`, inline `pub mod ... { ... }` blocks, and out-of-line `pub mod ...;`
//! files to verify that every `foundation`, `engine`, and `domain` crate/module has an
//! actual `pub use` reachability path in the facade.

use super::super::traversal::{UseTarget, flatten_use_tree};
use super::facade_context::FacadeContext;
use oxidize_traceability::traceability::AstCache;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[derive(Default)]
struct FacadeUseReachability {
    crate_roots: BTreeSet<String>,
    crate_modules: BTreeSet<(String, String)>,
}

fn extract_path_attr(attrs: &[syn::Attribute]) -> Option<String> {
    for attr in attrs {
        if !attr.path().is_ident("path") {
            continue;
        }
        if let syn::Meta::NameValue(nv) = &attr.meta
            && let syn::Expr::Lit(expr_lit) = &nv.value
            && let syn::Lit::Str(lit) = &expr_lit.lit
        {
            return Some(lit.value());
        }
    }
    None
}

fn resolve_child_mod_file(
    current_file: &Path,
    mod_name: &str,
    path_attr: Option<&str>,
) -> Option<PathBuf> {
    let parent = current_file.parent()?;
    if let Some(rel) = path_attr {
        let candidate = parent.join(rel);
        return candidate.is_file().then_some(candidate);
    }
    let stem = current_file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let base_dir = if stem == "lib" || stem == "mod" {
        parent.to_path_buf()
    } else {
        parent.join(stem)
    };
    let flat = base_dir.join(format!("{mod_name}.rs"));
    if flat.is_file() {
        return Some(flat);
    }
    let nested = base_dir.join(mod_name).join("mod.rs");
    nested.is_file().then_some(nested)
}

fn record_pub_use_tree(tree: &syn::UseTree, reach: &mut FacadeUseReachability) {
    for leaf in flatten_use_tree(tree) {
        let mut segs: Vec<&str> = leaf.prefix.iter().map(String::as_str).collect();
        match &leaf.target {
            UseTarget::Name(n) if n != "self" => segs.push(n.as_str()),
            UseTarget::Rename { ident, .. } if ident != "self" => segs.push(ident.as_str()),
            _ => {}
        }
        let Some(&first) = segs.first() else {
            continue;
        };
        if matches!(first, "crate" | "self" | "super") {
            continue;
        }
        reach.crate_roots.insert(first.to_string());
        if let Some(&second) = segs.get(1) {
            reach
                .crate_modules
                .insert((first.to_string(), second.to_string()));
        }
    }
}

fn walk_pub_items(
    items: &[syn::Item],
    current_file: &Path,
    cache: &mut AstCache,
    visited: &mut BTreeSet<PathBuf>,
    reach: &mut FacadeUseReachability,
) {
    for item in items {
        match item {
            syn::Item::Use(u) if matches!(u.vis, syn::Visibility::Public(_)) => {
                record_pub_use_tree(&u.tree, reach);
            }
            syn::Item::Mod(m) if matches!(m.vis, syn::Visibility::Public(_)) => {
                if let Some((_, inline_items)) = &m.content {
                    walk_pub_items(inline_items, current_file, cache, visited, reach);
                } else {
                    let path_attr = extract_path_attr(&m.attrs);
                    let mod_name = m.ident.to_string();
                    if let Some(child_path) =
                        resolve_child_mod_file(current_file, &mod_name, path_attr.as_deref())
                    {
                        walk_facade_file(&child_path, cache, visited, reach);
                    }
                }
            }
            _ => {}
        }
    }
}

fn walk_facade_file(
    file_path: &Path,
    cache: &mut AstCache,
    visited: &mut BTreeSet<PathBuf>,
    reach: &mut FacadeUseReachability,
) {
    if !visited.insert(file_path.to_path_buf()) {
        return;
    }
    let items: Vec<syn::Item> = match cache.get_or_load_fs(file_path).and_then(|e| e.ast.as_ref()) {
        Some(ast) => ast.items.clone(),
        None => return,
    };
    walk_pub_items(&items, file_path, cache, visited, reach);
}

pub(super) fn check_facade_pub_use_reachability(
    ctx: &FacadeContext,
    workspace_root: &Path,
    cache: &mut AstCache,
    violations: &mut Vec<String>,
) {
    if !ctx.has_manifest {
        return;
    }
    let facade_lib_rel = format!("{}/src/lib.rs", ctx.facade_dir);
    let facade_lib_path = workspace_root.join(&facade_lib_rel);
    let mut visited = BTreeSet::new();
    let mut reach = FacadeUseReachability::default();
    walk_facade_file(&facade_lib_path, cache, &mut visited, &mut reach);

    for foundation_pkg in &ctx.foundation_facade_pkgs {
        if !reach.crate_roots.contains(foundation_pkg) {
            violations.push(format!(
                "Facade reachability gap: `{facade_lib_rel}` has no `pub use` path reaching foundation crate `{foundation_pkg}`"
            ));
        }
    }
    for engine_pkg in &ctx.engine_pkgs {
        if !reach.crate_roots.contains(engine_pkg) {
            violations.push(format!(
                "Facade reachability gap: `{facade_lib_rel}` has no `pub use` path reaching engine crate `{engine_pkg}`"
            ));
        }
    }
    for (domain_pkg, domain_mod) in &ctx.domain_pkg_mods {
        let reached_mod = reach
            .crate_modules
            .contains(&(domain_pkg.clone(), domain_mod.clone()));
        let reached_root = reach.crate_roots.contains(domain_pkg) && domain_pkg == domain_mod;
        if !reached_mod && !reached_root {
            violations.push(format!(
                "Facade reachability gap: `{facade_lib_rel}` has no `pub use` path reaching domain module `{domain_pkg}::{domain_mod}`"
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::check_facade_completeness_in_dir;
    use crate::api_drift::extract_apis_in_dir;
    use std::fs;
    use std::path::Path;

    fn write_stub_pkg(dir: &Path, rel: &str, name: &str, tier: &str, role: &str, extra: &str) {
        fs::create_dir_all(dir.join(rel).join("src")).unwrap();
        let toml = format!(
            "[package]\nname = \"{name}\"\nversion = \"0.5.0\"\n[package.metadata.oxidize]\ntier = \"{tier}\"\nrelease_role = \"release\"\nfacade_role = \"{role}\"\n{extra}"
        );
        fs::write(dir.join(rel).join("Cargo.toml"), toml).unwrap();
        fs::write(dir.join(rel).join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
    }

    #[test]
    fn fails_closed_when_foundation_engine_or_domain_lacks_pub_use_path() {
        let dir = crate::utils::test_utils::create_temp_test_dir("facade_reachability_gaps");
        write_stub_pkg(
            &dir,
            "math_explorer",
            "math_explorer",
            "04_bindings",
            "facade",
            "",
        );
        let me = dir.join("math_explorer/src");
        fs::write(me.join("error.rs"), "").unwrap();
        fs::write(me.join("prelude.rs"), "pub use crate::error::*;\n").unwrap();
        fs::write(
            me.join("lib.rs"),
            "pub mod error;\npub mod prelude;\npub use diagnostics;\npub use nalgebra;\npub use num_complex;\npub use oxidize_core::{mesh, rng};\npub use petgraph;\npub use ::pure_math::{math_types, pure_math};\npub use rand;\n",
        )
        .unwrap();
        write_stub_pkg(
            &dir,
            "crates/00_foundation/math_rng",
            "math_rng",
            "00_foundation",
            "foundation",
            "",
        );
        write_stub_pkg(
            &dir,
            "crates/01_pure/math_commons",
            "math_commons",
            "01_pure",
            "engine",
            "",
        );
        write_stub_pkg(
            &dir,
            "crates/03_domains/domain_climate",
            "domain_climate",
            "03_domains",
            "domain",
            "facade_module = \"climate\"\n",
        );
        fs::write(
            dir.join("Cargo.toml"),
            "[workspace]\nmembers = [\"math_explorer\", \"crates/00_foundation/math_rng\", \"crates/01_pure/math_commons\", \"crates/03_domains/domain_climate\"]\n",
        )
        .unwrap();

        let violations = check_facade_completeness_in_dir(&dir, &extract_apis_in_dir(&dir));
        for needle in [
            "reaching foundation crate `math_rng`",
            "reaching engine crate `math_commons`",
            "reaching domain module `domain_climate::climate`",
        ] {
            assert!(
                violations.iter().any(|v| v.contains(needle)),
                "missing `{needle}`: {violations:?}"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
