#[path = "verified_closure.rs"]
mod verified_closure;
#[path = "verified_recursion.rs"]
mod verified_recursion;

use proc_macro2::TokenStream;
use quote::{ToTokens, quote};
use std::path::Path;
use syn::visit::Visit;
use syn::visit_mut::VisitMut;
use verified_closure::InjectorVisitor;
use verified_recursion::{DeepAstVisitor, resolve_enclosing_impl_self_types};

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct VerifiedArgs {
    pub(crate) opt_out: bool,
    pub(crate) allow_recursion: bool,
}

fn parse_reason_value(meta: &syn::meta::ParseNestedMeta<'_>, key: &str) -> syn::Result<()> {
    if !meta.input.peek(syn::Token![=]) {
        return Err(meta.error(format!(
            "expected `{key} = \"reason\"` with a non-empty string literal"
        )));
    }
    let value = meta.value()?;
    let lit: syn::LitStr = value.parse()?;
    if lit.value().trim().is_empty() {
        return Err(syn::Error::new_spanned(
            &lit,
            format!("`{key}` reason must not be empty"),
        ));
    }
    Ok(())
}

pub(crate) fn parse_verified_args(attr: TokenStream) -> syn::Result<VerifiedArgs> {
    if attr.is_empty() {
        return Ok(VerifiedArgs::default());
    }
    let mut args = VerifiedArgs::default();
    let parser = syn::meta::parser(|meta| {
        if meta.path.is_ident("opt_out") {
            if args.opt_out {
                return Err(meta.error("duplicate `opt_out` key in `#[verified]`"));
            }
            parse_reason_value(&meta, "opt_out")?;
            args.opt_out = true;
            Ok(())
        } else if meta.path.is_ident("allow_recursion") {
            if args.allow_recursion {
                return Err(meta.error("duplicate `allow_recursion` key in `#[verified]`"));
            }
            parse_reason_value(&meta, "allow_recursion")?;
            args.allow_recursion = true;
            Ok(())
        } else {
            let key = meta.path.to_token_stream().to_string();
            Err(meta.error(format!(
                "unknown `#[verified]` attribute key `{key}`; valid keys are `opt_out = \"reason\"` and `allow_recursion = \"reason\"`"
            )))
        }
    });
    syn::parse::Parser::parse2(parser, attr)?;
    Ok(args)
}

fn verify_and_instrument_block(
    sig: &syn::Signature,
    block: &mut syn::Block,
    args: &VerifiedArgs,
    ve_path: &TokenStream,
    self_types: Vec<String>,
) -> syn::Result<()> {
    let mut visitor = DeepAstVisitor {
        statements: 0,
        direct_recursion: None,
        function_name: sig.ident.to_string(),
        self_types,
    };
    visitor.visit_block(block);

    if !args.opt_out
        && !args.allow_recursion
        && let Some(span) = visitor.direct_recursion
    {
        return Err(syn::Error::new(
            span,
            "Direct recursion is prohibited in #[verified] functions (NASA Power of 10 Rule 1); use an iterative implementation, #[verified(allow_recursion = \"reason\")] for trait delegation, or #[verified(opt_out = \"reason\")]",
        ));
    }

    if !args.opt_out && visitor.statements > 60 {
        return Err(syn::Error::new_spanned(
            &sig.ident,
            format!(
                "Function `{}` exceeds the 60-statement limit (NASA Power of 10 Rule 4): found {} statements",
                sig.ident, visitor.statements
            ),
        ));
    }

    if sig.constness.is_none() {
        let mut injector = InjectorVisitor {
            ve_path: ve_path.clone(),
            in_closure: false,
        };
        injector.visit_block_mut(block);
        let inner_block = &*block;
        *block = syn::parse_quote! {
            {
                let __ve_active = #ve_path::metrics::is_verification_enabled();
                if __ve_active {
                    #ve_path::metrics::increment_calls();
                }
                #inner_block
            }
        };
    }
    Ok(())
}

fn unsupported_item_error(item: TokenStream) -> syn::Error {
    if let Ok(parsed) = syn::parse2::<syn::Item>(item.clone()) {
        return match parsed {
            syn::Item::Struct(s) => syn::Error::new_spanned(
                s.struct_token,
                "`#[verified]` can only be applied to functions and methods, not `struct` items",
            ),
            syn::Item::Enum(e) => syn::Error::new_spanned(
                e.enum_token,
                "`#[verified]` can only be applied to functions and methods, not `enum` items",
            ),
            syn::Item::Union(u) => syn::Error::new_spanned(
                u.union_token,
                "`#[verified]` can only be applied to functions and methods, not `union` items",
            ),
            syn::Item::Mod(m) => syn::Error::new_spanned(
                m.mod_token,
                "`#[verified]` can only be applied to functions and methods, not `mod` items",
            ),
            syn::Item::Impl(i) => syn::Error::new_spanned(
                i.impl_token,
                "`#[verified]` can only be applied to functions and methods, not `impl` blocks; annotate individual methods instead",
            ),
            syn::Item::Trait(t) => syn::Error::new_spanned(
                t.trait_token,
                "`#[verified]` can only be applied to functions and methods, not `trait` blocks; annotate individual trait methods instead",
            ),
            syn::Item::Const(c) => syn::Error::new_spanned(
                c.const_token,
                "`#[verified]` can only be applied to functions and methods, not `const` items",
            ),
            syn::Item::Static(s) => syn::Error::new_spanned(
                s.static_token,
                "`#[verified]` can only be applied to functions and methods, not `static` items",
            ),
            syn::Item::Type(t) => syn::Error::new_spanned(
                t.type_token,
                "`#[verified]` can only be applied to functions and methods, not `type` aliases",
            ),
            other => syn::Error::new_spanned(
                other,
                "`#[verified]` can only be applied to functions and methods",
            ),
        };
    }
    syn::Error::new_spanned(
        item,
        "`#[verified]` can only be applied to functions and methods",
    )
}

pub(crate) fn verified_impl_with_context(
    attr: TokenStream,
    item: TokenStream,
    ve_path: &TokenStream,
    self_types: Vec<String>,
) -> TokenStream {
    let args = match parse_verified_args(attr) {
        Ok(parsed) => parsed,
        Err(err) => return err.to_compile_error(),
    };

    if let Ok(mut item_fn) = syn::parse2::<syn::ItemFn>(item.clone()) {
        if let Err(err) = verify_and_instrument_block(
            &item_fn.sig,
            &mut item_fn.block,
            &args,
            ve_path,
            self_types,
        ) {
            return err.to_compile_error();
        }
        return quote! { #item_fn };
    }

    if let Ok(mut impl_fn) = syn::parse2::<syn::ImplItemFn>(item.clone()) {
        if let Err(err) = verify_and_instrument_block(
            &impl_fn.sig,
            &mut impl_fn.block,
            &args,
            ve_path,
            self_types,
        ) {
            return err.to_compile_error();
        }
        return quote! { #impl_fn };
    }

    if let Ok(mut trait_fn) = syn::parse2::<syn::TraitItemFn>(item.clone()) {
        if let Some(ref mut block) = trait_fn.default
            && let Err(err) =
                verify_and_instrument_block(&trait_fn.sig, block, &args, ve_path, self_types)
        {
            return err.to_compile_error();
        }
        return quote! { #trait_fn };
    }

    unsupported_item_error(item).to_compile_error()
}

#[cfg(test)]
pub(crate) fn verified_impl_with_path(
    attr: TokenStream,
    item: TokenStream,
    ve_path: &TokenStream,
) -> TokenStream {
    verified_impl_with_context(attr, item, ve_path, Vec::new())
}

pub(crate) fn verified_impl(
    attr: TokenStream,
    item: TokenStream,
    file_loc: Option<(&Path, usize, usize)>,
) -> TokenStream {
    let ve_path = crate::crate_paths::resolve_verified_engine_path();
    let self_types = resolve_enclosing_impl_self_types(file_loc);
    verified_impl_with_context(attr, item, &ve_path, self_types)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_verified_args_strict_parsing() {
        assert_eq!(
            parse_verified_args(quote! {}).unwrap(),
            VerifiedArgs::default()
        );
        assert!(
            parse_verified_args(quote! { opt_out = "legacy" })
                .unwrap()
                .opt_out
        );
        assert!(
            parse_verified_args(quote! { allow_recursion = "trait forwarding" })
                .unwrap()
                .allow_recursion
        );
        assert!(parse_verified_args(quote! { "opt_out" }).is_err());
        assert!(parse_verified_args(quote! { not_opt_out = "x" }).is_err());
        assert!(parse_verified_args(quote! { opt_out = "" }).is_err());
        assert!(parse_verified_args(quote! { allow_recursion = "   " }).is_err());
    }

    #[test]
    fn test_const_fn_skips_metrics_but_enforces_static_rules() {
        let ve = quote! { ::verified_engine };
        let ok_out = verified_impl_with_path(
            quote! {},
            quote! { pub const fn double(x: i32) -> i32 { x + x } },
            &ve,
        )
        .to_string();
        assert!(!ok_out.contains("increment_calls"));
        assert!(!ok_out.contains("compile_error"));

        let rec_out = verified_impl_with_path(
            quote! {},
            quote! { pub const fn bad(n: u32) -> u32 { bad(n) } },
            &ve,
        )
        .to_string();
        assert!(rec_out.contains("compile_error"));
        assert!(!rec_out.contains("severity"));
    }

    #[test]
    fn test_qualified_and_parenthesized_recursion_rejected() {
        let ve = quote! { ::verified_engine };
        for bad in [
            verified_impl_with_context(
                quote! {},
                quote! { pub fn step(n: u64) -> u64 { Calc::step(n) } },
                &ve,
                vec!["Calc".to_string()],
            ),
            verified_impl_with_context(
                quote! {},
                quote! { pub fn step(n: u64) -> u64 { <Calc>::step(n) } },
                &ve,
                vec!["Calc".to_string()],
            ),
            verified_impl_with_context(
                quote! {},
                quote! { pub fn step(n: u64) -> u64 { <Calc as Runner>::step(n) } },
                &ve,
                vec!["Calc".to_string()],
            ),
            verified_impl_with_path(
                quote! {},
                quote! { pub fn step(n: u64) -> u64 { self::step(n) } },
                &ve,
            ),
            verified_impl_with_path(
                quote! {},
                quote! { pub fn step(&self, n: u64) -> u64 { (self).step(n) } },
                &ve,
            ),
            verified_impl_with_path(
                quote! {},
                quote! { pub fn step(n: u64) -> u64 { (step)(n) } },
                &ve,
            ),
        ] {
            assert!(bad.to_string().contains("compile_error"));
        }
    }

    #[test]
    fn test_closure_instrumentation_avoids_capturing_ve_active() {
        let ve = quote! { ::verified_engine };
        let expanded = verified_impl_with_path(
            quote! {},
            quote! {
                pub fn apply() -> fn(i32) -> i32 {
                    let f: fn(i32) -> i32 = |x| x + 1;
                    f
                }
            },
            &ve,
        )
        .to_string();
        assert!(!expanded.contains("compile_error"));
        assert_eq!(expanded.matches("__ve_active").count(), 2);
        assert!(expanded.contains("increment_arithmetic (1u64)"));
    }

    #[test]
    fn test_trait_signature_and_container_rejection() {
        let ve = quote! { ::verified_engine };
        let sig_out =
            verified_impl_with_path(quote! {}, quote! { fn apply(&self, x: f64) -> f64; }, &ve)
                .to_string();
        assert!(!sig_out.contains("compile_error"));

        for bad in [
            quote! { struct S { a: i32 } },
            quote! { enum E { A } },
            quote! { mod m {} },
            quote! { impl S {} },
        ] {
            let err_out = verified_impl_with_path(quote! {}, bad, &ve).to_string();
            assert!(err_out.contains("compile_error"));
            assert!(!err_out.contains("severity"));
        }
    }
}
