use quote::ToTokens;
use std::collections::BTreeSet;

pub(super) fn collect_diagnostic_forward_sources(
    attrs: &[syn::Attribute],
    out: &mut BTreeSet<String>,
) {
    for attr in attrs {
        if !attr.path().is_ident("diagnostic") {
            continue;
        }
        let _ = attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("forward") {
                parse_forward_entries(meta.input, out)?;
            } else if meta.input.peek(syn::Token![=]) {
                let _: syn::Token![=] = meta.input.parse()?;
                let _: syn::Expr = meta.input.parse()?;
            } else if meta.input.peek(syn::token::Paren) {
                let inner;
                syn::parenthesized!(inner in meta.input);
                let _: proc_macro2::TokenStream = inner.parse()?;
            }
            Ok(())
        });
    }
}

fn parse_forward_entries(
    input: syn::parse::ParseStream<'_>,
    out: &mut BTreeSet<String>,
) -> syn::Result<()> {
    let content;
    syn::parenthesized!(content in input);
    while !content.is_empty() {
        let _variant: syn::Ident = content.parse()?;
        let _arrow: syn::Token![=>] = content.parse()?;
        let list;
        syn::bracketed!(list in content);
        let tys =
            syn::punctuated::Punctuated::<syn::TypePath, syn::Token![,]>::parse_terminated(&list)?;
        for tp in tys {
            if let Some(seg) = tp.path.segments.last() {
                out.insert(seg.ident.to_string());
            }
        }
        if content.peek(syn::Token![,]) {
            let _: syn::Token![,] = content.parse()?;
        }
    }
    Ok(())
}

fn has_diagnostic_flag(attrs: &[syn::Attribute], flag: &str) -> bool {
    attrs.iter().any(|attr| {
        if !attr.path().is_ident("diagnostic") {
            return false;
        }
        let mut found = false;
        let _ = attr.parse_nested_meta(|meta| {
            if meta.path.is_ident(flag) {
                found = true;
            }
            if meta.input.peek(syn::Token![=]) {
                let _: syn::Token![=] = meta.input.parse()?;
                let _: syn::Expr = meta.input.parse()?;
            } else if meta.input.peek(syn::token::Paren) {
                let inner;
                syn::parenthesized!(inner in meta.input);
                let _: proc_macro2::TokenStream = inner.parse()?;
            }
            Ok(())
        });
        found
    })
}

fn variant_has_error_transparent(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|attr| {
        if !attr.path().is_ident("error") {
            return false;
        }
        let mut transparent = false;
        let _ = attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("transparent") {
                transparent = true;
            }
            Ok(())
        });
        transparent
    })
}

pub(super) fn audit_umbrella_adr_invariants(
    umbrella_rel: &str,
    umbrella_ident: &str,
    ast: &syn::File,
    violations: &mut Vec<String>,
) {
    let Some(en) = ast.items.iter().find_map(|item| match item {
        syn::Item::Enum(en) if en.ident == umbrella_ident => Some(en),
        _ => None,
    }) else {
        return;
    };
    let is_umbrella_file = umbrella_rel.ends_with("/src/error/umbrella.rs");
    let has_umbrella_attr = has_diagnostic_flag(&en.attrs, "umbrella");
    if !is_umbrella_file && !has_umbrella_attr {
        return;
    }

    if !en.attrs.iter().any(|a| a.path().is_ident("non_exhaustive")) {
        violations.push(format!(
            "ADR 20261123 violation: umbrella `{umbrella_ident}` in `{umbrella_rel}` must be `#[non_exhaustive]`"
        ));
    }
    for variant in &en.variants {
        if variant_has_error_transparent(&variant.attrs) {
            violations.push(format!(
                "ADR 20261123 violation: umbrella `{umbrella_ident}::{}` in `{umbrella_rel}` must not use `#[error(transparent)]`",
                variant.ident
            ));
        }
    }
    let emits_umbrella_type = has_umbrella_attr
        || has_diagnostic_flag(&en.attrs, "umbrella_type")
        || ast
            .to_token_stream()
            .to_string()
            .contains("\"umbrella_type\"");
    if !emits_umbrella_type {
        violations.push(format!(
            "ADR 20261123 violation: umbrella `{umbrella_ident}` in `{umbrella_rel}` must emit `umbrella_type` metadata"
        ));
    }
}
