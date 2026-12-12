#[cfg(any(test, feature = "runtime-metrics"))]
#[path = "verified_instrument.rs"]
mod verified_instrument;

use proc_macro2::{Span, TokenStream};
use quote::{ToTokens, quote};
use syn::spanned::Spanned;
use syn::visit::Visit;
#[cfg(any(test, feature = "runtime-metrics"))]
use syn::visit_mut::VisitMut;
#[cfg(any(test, feature = "runtime-metrics"))]
use verified_instrument::InjectorVisitor;

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct VerifiedArgs {
    pub(crate) opt_out: bool,
    pub(crate) allow_recursion: bool,
    pub(crate) alloc_ok: bool,
}

pub(crate) const CANONICAL_ALLOC_OK_REASONS: &[&str] = &[
    "batch_alloc",
    "constructor",
    "convenience_wrapper",
    "formatter",
    "output_container",
    "workspace_init",
];

fn parse_reason_value(
    meta: &syn::meta::ParseNestedMeta<'_>,
    key: &str,
) -> syn::Result<syn::LitStr> {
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
    Ok(lit)
}

fn parse_alloc_ok_reason(meta: &syn::meta::ParseNestedMeta<'_>) -> syn::Result<()> {
    let lit = parse_reason_value(meta, "alloc_ok")?;
    let val = lit.value();
    if !CANONICAL_ALLOC_OK_REASONS.contains(&val.as_str()) {
        return Err(syn::Error::new_spanned(
            &lit,
            format!(
                "invalid `alloc_ok` reason `{val}`; expected one of: {}",
                CANONICAL_ALLOC_OK_REASONS.join(", ")
            ),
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
        } else if meta.path.is_ident("alloc_ok") {
            if args.alloc_ok {
                return Err(meta.error("duplicate `alloc_ok` key in `#[verified]`"));
            }
            parse_alloc_ok_reason(&meta)?;
            args.alloc_ok = true;
            Ok(())
        } else {
            let key = meta.path.to_token_stream().to_string();
            Err(meta.error(format!(
                "unknown `#[verified]` attribute key `{key}`; valid keys are `opt_out = \"reason\"`, `allow_recursion = \"reason\"`, and `alloc_ok = \"reason\"`"
            )))
        }
    });
    syn::parse::Parser::parse2(parser, attr)?;
    Ok(args)
}

struct DeepAstVisitor {
    statements: usize,
    direct_recursion: Option<Span>,
    function_name: String,
}

impl DeepAstVisitor {
    fn is_direct_call_path(&self, expr_path: &syn::ExprPath) -> bool {
        if let Some(ref qself) = expr_path.qself {
            return qself.as_token.is_none()
                && matches!(&*qself.ty, syn::Type::Path(tp) if tp.qself.is_none() && tp.path.is_ident("Self"))
                && expr_path.path.is_ident(&self.function_name);
        }
        let segs = &expr_path.path.segments;
        (segs.len() == 1 && segs[0].ident == self.function_name)
            || (segs.len() == 2 && segs[0].ident == "Self" && segs[1].ident == self.function_name)
    }
}

impl<'ast> Visit<'ast> for DeepAstVisitor {
    fn visit_stmt(&mut self, node: &'ast syn::Stmt) {
        let is_unnamed_const =
            matches!(node, syn::Stmt::Item(syn::Item::Const(c)) if c.ident == "_");
        if !is_unnamed_const {
            self.statements += 1;
        }
        syn::visit::visit_stmt(self, node);
    }

    fn visit_expr_call(&mut self, node: &'ast syn::ExprCall) {
        if self.direct_recursion.is_none()
            && let syn::Expr::Path(ref expr_path) = *node.func
            && self.is_direct_call_path(expr_path)
        {
            self.direct_recursion = Some(node.span());
        }
        syn::visit::visit_expr_call(self, node);
    }

    fn visit_expr_method_call(&mut self, node: &'ast syn::ExprMethodCall) {
        if self.direct_recursion.is_none()
            && node.method == self.function_name
            && let syn::Expr::Path(ref expr_path) = *node.receiver
            && expr_path.qself.is_none()
            && expr_path.path.is_ident("self")
        {
            self.direct_recursion = Some(node.span());
        }
        syn::visit::visit_expr_method_call(self, node);
    }
}

fn verify_static_rules(
    sig: &syn::Signature,
    block: &syn::Block,
    args: &VerifiedArgs,
) -> syn::Result<()> {
    let mut visitor = DeepAstVisitor {
        statements: 0,
        direct_recursion: None,
        function_name: sig.ident.to_string(),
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

    Ok(())
}

#[cfg(any(test, feature = "runtime-metrics"))]
fn instrument_block(sig: &syn::Signature, block: &mut syn::Block, ve_path: &TokenStream) {
    if sig.constness.is_none() {
        let mut injector = InjectorVisitor {
            ve_path: ve_path.clone(),
        };
        injector.visit_block_mut(block);
        let inner_block = &*block;
        *block = syn::parse_quote! {
            {
                #[allow(clippy::blocks_in_conditions)]
                {
                    let __ve_active = #ve_path::metrics::is_verification_enabled();
                    if __ve_active {
                        #ve_path::metrics::increment_calls();
                    }
                    #inner_block
                }
            }
        };
    }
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

fn expand_verified_item<F>(attr: TokenStream, item: TokenStream, mut on_block: F) -> TokenStream
where
    F: FnMut(&syn::Signature, &mut syn::Block, &VerifiedArgs) -> syn::Result<()>,
{
    let args = match parse_verified_args(attr) {
        Ok(parsed) => parsed,
        Err(err) => return err.to_compile_error(),
    };

    if let Ok(mut item_fn) = syn::parse2::<syn::ItemFn>(item.clone()) {
        if let Err(err) = on_block(&item_fn.sig, &mut item_fn.block, &args) {
            return err.to_compile_error();
        }
        return quote! { #item_fn };
    }

    if let Ok(mut impl_fn) = syn::parse2::<syn::ImplItemFn>(item.clone()) {
        if let Err(err) = on_block(&impl_fn.sig, &mut impl_fn.block, &args) {
            return err.to_compile_error();
        }
        return quote! { #impl_fn };
    }

    if let Ok(mut trait_fn) = syn::parse2::<syn::TraitItemFn>(item.clone()) {
        if let Some(ref mut block) = trait_fn.default
            && let Err(err) = on_block(&trait_fn.sig, block, &args)
        {
            return err.to_compile_error();
        }
        return quote! { #trait_fn };
    }

    unsupported_item_error(item).to_compile_error()
}

#[cfg(any(test, feature = "runtime-metrics"))]
pub(crate) fn verified_impl_with_mode(
    attr: TokenStream,
    item: TokenStream,
    ve_path: &TokenStream,
    runtime_metrics: bool,
) -> TokenStream {
    expand_verified_item(attr, item, |sig, block, args| {
        verify_static_rules(sig, block, args)?;
        if runtime_metrics {
            instrument_block(sig, block, ve_path);
        } else if sig.constness.is_none() {
            block.brace_token = syn::token::Brace::default();
        }
        Ok(())
    })
}

#[cfg(feature = "runtime-metrics")]
pub(crate) fn verified_impl(attr: TokenStream, item: TokenStream) -> TokenStream {
    let ve_path = crate::crate_paths::resolve_verified_engine_path();
    verified_impl_with_mode(attr, item, &ve_path, true)
}

#[cfg(not(feature = "runtime-metrics"))]
pub(crate) fn verified_impl(attr: TokenStream, item: TokenStream) -> TokenStream {
    expand_verified_item(attr, item, |sig, block, args| {
        verify_static_rules(sig, block, args)?;
        if sig.constness.is_none() {
            block.brace_token = syn::token::Brace::default();
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests;
