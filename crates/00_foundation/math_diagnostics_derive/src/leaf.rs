use crate::parse::{
    ContainerOpts, SeverityKind, cfg_attrs, field_has_record_attr, parse_variant_attrs,
};
use crate::umbrella::expand_forward_impls;
use proc_macro2::TokenStream;
use quote::quote;
use std::collections::BTreeSet;
use syn::spanned::Spanned;
use syn::{Data, DataEnum, DeriveInput, Fields, Ident, Type, Variant};

pub(crate) fn expand_leaf(input: &DeriveInput, opts: &ContainerOpts) -> syn::Result<TokenStream> {
    let default_sev = opts.severity.unwrap_or(SeverityKind::Error);
    match &input.data {
        Data::Enum(data_enum) => expand_leaf_enum(input, data_enum, opts, default_sev),
        Data::Struct(_) => expand_leaf_struct(input, opts, default_sev),
        Data::Union(u) => Err(syn::Error::new(
            u.union_token.span(),
            "`#[derive(Diagnostic)]` cannot be derived on `union` types",
        )),
    }
}

fn expand_leaf_struct(
    input: &DeriveInput,
    opts: &ContainerOpts,
    default_sev: SeverityKind,
) -> syn::Result<TokenStream> {
    let ident = &input.ident;
    let krate = opts.crate_tokens();
    let sev_tokens = default_sev.to_tokens(&krate);
    let err_name = ident.to_string();
    let extra_calls = extra_tag_calls(opts);
    let umbrella_call = umbrella_type_call(opts);
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    Ok(quote! {
        impl #impl_generics #krate::Diagnostic for #ident #ty_generics #where_clause {
            fn severity(&self) -> #krate::Severity {
                #sev_tokens
            }

            fn visit_fields(&self, visitor: &mut dyn #krate::DiagnosticVisitor) {
                visitor.record_str("error_type", #err_name);
                #(#extra_calls)*
                visitor.record_display("description", self);
                #umbrella_call
            }
        }
    })
}

fn expand_leaf_enum(
    input: &DeriveInput,
    data_enum: &DataEnum,
    opts: &ContainerOpts,
    default_sev: SeverityKind,
) -> syn::Result<TokenStream> {
    let ident = &input.ident;
    let krate = opts.crate_tokens();
    let default_sev_tokens = default_sev.to_tokens(&krate);
    let err_name = ident.to_string();
    let is_hybrid_umbrella = opts.umbrella_type.is_some();

    let mut variant_names = BTreeSet::new();
    let mut severity_arms = Vec::new();
    let mut visit_arms = Vec::new();
    let mut has_custom_sev = false;
    let mut has_custom_visit = false;

    for variant in &data_enum.variants {
        variant_names.insert(variant.ident.to_string());
        let v_opts = parse_variant_attrs(&variant.attrs)?;
        if v_opts.delegate {
            validate_delegate_variant(variant, v_opts.delegate_span)?;
            has_custom_sev = true;
            has_custom_visit = true;
            let (s_arm, v_arm) = build_delegate_arms(variant, &krate);
            severity_arms.push(s_arm);
            visit_arms.push(v_arm);
            continue;
        }
        if let Some(sev) = v_opts.severity {
            has_custom_sev = true;
            severity_arms.push(build_severity_arm(variant, sev.to_tokens(&krate)));
        }
        if let Some(v_arm) = build_record_arm(variant, is_hybrid_umbrella, &err_name, opts)? {
            has_custom_visit = true;
            visit_arms.push(v_arm);
        }
    }

    let forward_impls = expand_forward_impls(input, &opts.forwards, &variant_names)?;
    let severity_body = if has_custom_sev {
        quote!(match self { #(#severity_arms)* _ => #default_sev_tokens })
    } else {
        default_sev_tokens
    };
    let visit_body = build_leaf_visit_body(
        has_custom_visit,
        is_hybrid_umbrella,
        &visit_arms,
        &err_name,
        opts,
    );
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    Ok(quote! {
        impl #impl_generics #krate::Diagnostic for #ident #ty_generics #where_clause {
            fn severity(&self) -> #krate::Severity {
                #severity_body
            }

            fn visit_fields(&self, visitor: &mut dyn #krate::DiagnosticVisitor) {
                #visit_body
            }
        }

        #(#forward_impls)*
    })
}

fn build_leaf_visit_body(
    has_custom_visit: bool,
    is_hybrid_umbrella: bool,
    visit_arms: &[TokenStream],
    err_name: &str,
    opts: &ContainerOpts,
) -> TokenStream {
    let extra_calls = extra_tag_calls(opts);
    let umbrella_call = umbrella_type_call(opts);
    if is_hybrid_umbrella {
        quote! {
            match self {
                #(#visit_arms)*
                _ => {
                    visitor.record_str("error_type", #err_name);
                    #(#extra_calls)*
                    visitor.record_display("description", self);
                }
            }
            #umbrella_call
        }
    } else if has_custom_visit {
        quote! {
            match self {
                #(#visit_arms)*
                _ => {}
            }
            visitor.record_str("error_type", #err_name);
            #(#extra_calls)*
            visitor.record_display("description", self);
        }
    } else {
        quote! {
            visitor.record_str("error_type", #err_name);
            #(#extra_calls)*
            visitor.record_display("description", self);
        }
    }
}

fn validate_delegate_variant(
    variant: &Variant,
    span: Option<proc_macro2::Span>,
) -> syn::Result<()> {
    if variant.fields.len() != 1 {
        return Err(syn::Error::new(
            span.unwrap_or_else(|| variant.span()),
            "`#[diagnostic(delegate)]` requires a single-field variant",
        ));
    }
    Ok(())
}

fn build_delegate_arms(variant: &Variant, krate: &TokenStream) -> (TokenStream, TokenStream) {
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

fn build_severity_arm(variant: &Variant, sev_tokens: TokenStream) -> TokenStream {
    let v_ident = &variant.ident;
    let cfgs = cfg_attrs(&variant.attrs);
    match &variant.fields {
        Fields::Unit => quote!(#(#cfgs)* Self::#v_ident => #sev_tokens,),
        Fields::Unnamed(_) => quote!(#(#cfgs)* Self::#v_ident(..) => #sev_tokens,),
        Fields::Named(_) => quote!(#(#cfgs)* Self::#v_ident { .. } => #sev_tokens,),
    }
}

fn build_record_arm(
    variant: &Variant,
    is_hybrid_umbrella: bool,
    err_name: &str,
    opts: &ContainerOpts,
) -> syn::Result<Option<TokenStream>> {
    let Fields::Named(named) = &variant.fields else {
        return Ok(None);
    };
    let mut bindings = Vec::new();
    let mut calls = Vec::new();
    for field in &named.named {
        if field_has_record_attr(&field.attrs)? {
            let f_ident = field.ident.as_ref().expect("named field");
            bindings.push(f_ident);
            calls.push(record_call_for_field(f_ident, &field.ty));
        }
    }
    if calls.is_empty() {
        return Ok(None);
    }
    let v_ident = &variant.ident;
    let cfgs = cfg_attrs(&variant.attrs);
    let extra_calls = extra_tag_calls(opts);
    let tail = if is_hybrid_umbrella {
        quote! {
            visitor.record_str("error_type", #err_name);
            #(#extra_calls)*
            visitor.record_display("description", self);
        }
    } else {
        quote!()
    };
    Ok(Some(quote! {
        #(#cfgs)* Self::#v_ident { #(#bindings,)* .. } => {
            #(#calls)*
            #tail
        }
    }))
}

fn record_call_for_field(ident: &Ident, ty: &Type) -> TokenStream {
    let key = ident.to_string();
    match ty {
        Type::Path(tp) if tp.qself.is_none() => {
            let seg = tp.path.segments.last().map(|s| s.ident.to_string());
            match seg.as_deref() {
                Some("usize") => quote!(visitor.record_usize(#key, *#ident);),
                Some("isize") => quote!(visitor.record_isize(#key, *#ident);),
                Some("u32") => quote!(visitor.record_u32(#key, *#ident);),
                Some("i32") => quote!(visitor.record_i32(#key, *#ident);),
                Some("u64") => quote!(visitor.record_u64(#key, *#ident);),
                Some("i64") => quote!(visitor.record_i64(#key, *#ident);),
                Some("u8" | "u16") => {
                    quote!(visitor.record_u64(#key, ::core::convert::From::from(*#ident));)
                }
                Some("i8" | "i16") => {
                    quote!(visitor.record_i64(#key, ::core::convert::From::from(*#ident));)
                }
                Some("f32") => quote!(visitor.record_f32(#key, *#ident);),
                Some("f64") => quote!(visitor.record_f64(#key, *#ident);),
                Some("bool") => quote!(visitor.record_bool(#key, *#ident);),
                Some("String") => quote!(visitor.record_str(#key, #ident.as_str());),
                _ => quote!(visitor.record_display(#key, #ident);),
            }
        }
        Type::Reference(tr) => {
            if let Type::Path(tp) = tr.elem.as_ref()
                && tp.path.is_ident("str")
            {
                return quote!(visitor.record_str(#key, #ident););
            }
            quote!(visitor.record_display(#key, #ident);)
        }
        _ => quote!(visitor.record_display(#key, #ident);),
    }
}

fn extra_tag_calls(opts: &ContainerOpts) -> Vec<TokenStream> {
    opts.extras
        .iter()
        .map(|tag| {
            let k = &tag.key;
            let v = &tag.value;
            quote!(visitor.record_str(#k, #v);)
        })
        .collect()
}

fn umbrella_type_call(opts: &ContainerOpts) -> TokenStream {
    if let Some(lit) = &opts.umbrella_type {
        quote!(visitor.record_str("umbrella_type", #lit);)
    } else {
        quote!()
    }
}
