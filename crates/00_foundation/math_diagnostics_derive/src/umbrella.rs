use crate::parse::{
    ContainerOpts, ForwardSpec, cfg_attrs, find_transparent_error_attr, has_non_exhaustive,
};
use proc_macro2::TokenStream;
use quote::quote;
use std::collections::BTreeSet;
use syn::spanned::Spanned;
use syn::{Data, DeriveInput, Fields, Variant};

pub(crate) fn expand_umbrella(
    input: &DeriveInput,
    opts: &ContainerOpts,
) -> syn::Result<TokenStream> {
    let Data::Enum(data_enum) = &input.data else {
        let span = opts.umbrella_span.unwrap_or_else(|| input.ident.span());
        return Err(syn::Error::new(
            span,
            "`#[diagnostic(umbrella)]` can only be derived on `enum` types",
        ));
    };

    if !has_non_exhaustive(&input.attrs) {
        return Err(syn::Error::new(
            input.ident.span(),
            "`#[diagnostic(umbrella)]` requires `#[non_exhaustive]` on the enum (ADR 20261123)",
        ));
    }

    if let Some(span) = find_transparent_error_attr(&input.attrs) {
        return Err(syn::Error::new(
            span,
            "`#[diagnostic(umbrella)]` forbids `#[error(transparent)]` because it drops `Error::source()` (ADR 20261123); use `#[error(\"{0}\")]`",
        ));
    }

    let mut variant_names = BTreeSet::new();
    let mut severity_arms = Vec::new();
    let mut visit_arms = Vec::new();

    for variant in &data_enum.variants {
        validate_umbrella_variant(variant)?;
        variant_names.insert(variant.ident.to_string());
        let (sev_arm, vis_arm) = build_umbrella_arms(variant, &opts.crate_tokens());
        severity_arms.push(sev_arm);
        visit_arms.push(vis_arm);
    }

    let forward_impls = expand_forward_impls(input, &opts.forwards, &variant_names)?;
    let ident = &input.ident;
    let krate = opts.crate_tokens();
    let umbrella_name = opts
        .umbrella_type
        .as_ref()
        .map(|lit| lit.value())
        .unwrap_or_else(|| ident.to_string());
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    Ok(quote! {
        impl #impl_generics #krate::Diagnostic for #ident #ty_generics #where_clause {
            fn severity(&self) -> #krate::Severity {
                match self {
                    #(#severity_arms)*
                }
            }

            fn visit_fields(&self, visitor: &mut dyn #krate::DiagnosticVisitor) {
                match self {
                    #(#visit_arms)*
                }
                visitor.record_str("umbrella_type", #umbrella_name);
            }
        }

        #(#forward_impls)*
    })
}

fn validate_umbrella_variant(variant: &Variant) -> syn::Result<()> {
    if let Some(span) = find_transparent_error_attr(&variant.attrs) {
        return Err(syn::Error::new(
            span,
            "`#[diagnostic(umbrella)]` forbids `#[error(transparent)]` because it drops `Error::source()` (ADR 20261123); use `#[error(\"{0}\")]`",
        ));
    }
    if variant.fields.len() != 1 {
        return Err(syn::Error::new(
            variant.span(),
            "`#[diagnostic(umbrella)]` requires every variant to wrap exactly one inner error field",
        ));
    }
    Ok(())
}

fn build_umbrella_arms(variant: &Variant, krate: &TokenStream) -> (TokenStream, TokenStream) {
    let v_ident = &variant.ident;
    let cfgs = cfg_attrs(&variant.attrs);
    match &variant.fields {
        Fields::Unnamed(_) => (
            quote!(#(#cfgs)* Self::#v_ident(err) => #krate::Diagnostic::severity(err),),
            quote!(#(#cfgs)* Self::#v_ident(err) => #krate::Diagnostic::visit_fields(err, visitor),),
        ),
        Fields::Named(named) => {
            let f_ident = named.named[0].ident.as_ref().expect("named field");
            (
                quote!(#(#cfgs)* Self::#v_ident { #f_ident } => #krate::Diagnostic::severity(#f_ident),),
                quote!(#(#cfgs)* Self::#v_ident { #f_ident } => #krate::Diagnostic::visit_fields(#f_ident, visitor),),
            )
        }
        Fields::Unit => unreachable!("validated len == 1"),
    }
}

pub(crate) fn expand_forward_impls(
    input: &DeriveInput,
    forwards: &[ForwardSpec],
    variant_names: &BTreeSet<String>,
) -> syn::Result<Vec<TokenStream>> {
    let ident = &input.ident;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();
    let mut impls = Vec::new();
    for spec in forwards {
        if !variant_names.contains(&spec.variant.to_string()) {
            return Err(syn::Error::new(
                spec.variant.span(),
                format!(
                    "`#[diagnostic(forward(...))]` references unknown variant `{}` on `{ident}`",
                    spec.variant
                ),
            ));
        }
        let v_ident = &spec.variant;
        for src_ty in &spec.sources {
            impls.push(quote! {
                impl #impl_generics ::core::convert::From<#src_ty> for #ident #ty_generics #where_clause {
                    #[inline]
                    fn from(err: #src_ty) -> Self {
                        Self::#v_ident(::core::convert::From::from(err))
                    }
                }
            });
        }
    }
    Ok(impls)
}
