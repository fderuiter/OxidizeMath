use proc_macro2::{Span, TokenStream};
use quote::quote;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{Attribute, Ident, LitStr, Path, Token, Type, bracketed, parenthesized};

#[derive(Clone, Copy)]
pub(crate) enum SeverityKind {
    Info,
    Warning,
    Error,
    Fatal,
}

impl SeverityKind {
    pub(crate) fn parse_lit(lit: &LitStr) -> syn::Result<Self> {
        match lit.value().as_str() {
            "Info" => Ok(Self::Info),
            "Warning" => Ok(Self::Warning),
            "Error" => Ok(Self::Error),
            "Fatal" => Ok(Self::Fatal),
            other => Err(syn::Error::new(
                lit.span(),
                format!(
                    "unknown `#[diagnostic(severity = ...)]` value `{other}`; expected one of \"Info\", \"Warning\", \"Error\", or \"Fatal\""
                ),
            )),
        }
    }

    pub(crate) fn to_tokens(self, krate: &TokenStream) -> TokenStream {
        match self {
            Self::Info => quote!(#krate::Severity::Info),
            Self::Warning => quote!(#krate::Severity::Warning),
            Self::Error => quote!(#krate::Severity::Error),
            Self::Fatal => quote!(#krate::Severity::Fatal),
        }
    }
}

pub(crate) struct ForwardSpec {
    pub(crate) variant: Ident,
    pub(crate) sources: Vec<Type>,
}

pub(crate) struct ExtraTag {
    pub(crate) key: LitStr,
    pub(crate) value: LitStr,
}

#[derive(Default)]
pub(crate) struct ContainerOpts {
    pub(crate) umbrella: bool,
    pub(crate) umbrella_span: Option<Span>,
    pub(crate) severity: Option<SeverityKind>,
    pub(crate) umbrella_type: Option<LitStr>,
    pub(crate) crate_path: Option<Path>,
    pub(crate) forwards: Vec<ForwardSpec>,
    pub(crate) extras: Vec<ExtraTag>,
}

impl ContainerOpts {
    pub(crate) fn crate_tokens(&self) -> TokenStream {
        if let Some(path) = &self.crate_path {
            quote!(#path)
        } else {
            quote!(::math_diagnostics)
        }
    }
}

#[derive(Default)]
pub(crate) struct VariantOpts {
    pub(crate) severity: Option<SeverityKind>,
    pub(crate) delegate: bool,
    pub(crate) delegate_span: Option<Span>,
}

pub(crate) fn parse_container_attrs(attrs: &[Attribute]) -> syn::Result<ContainerOpts> {
    let mut opts = ContainerOpts::default();
    for attr in attrs {
        if !attr.path().is_ident("diagnostic") {
            continue;
        }
        attr.parse_args_with(|input: ParseStream<'_>| parse_container_meta(input, &mut opts))?;
    }
    Ok(opts)
}

fn parse_container_meta(input: ParseStream<'_>, opts: &mut ContainerOpts) -> syn::Result<()> {
    while !input.is_empty() {
        let key: Ident = input.call(syn::ext::IdentExt::parse_any)?;
        match key.to_string().as_str() {
            "umbrella" => {
                opts.umbrella = true;
                opts.umbrella_span = Some(key.span());
            }
            "severity" => {
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                opts.severity = Some(SeverityKind::parse_lit(&lit)?);
            }
            "umbrella_type" => {
                input.parse::<Token![=]>()?;
                opts.umbrella_type = Some(input.parse()?);
            }
            "crate" => {
                input.parse::<Token![=]>()?;
                opts.crate_path = Some(input.parse()?);
            }
            "forward" => parse_forward_group(input, &mut opts.forwards)?,
            "extra" => parse_extra_group(input, &mut opts.extras)?,
            other => {
                return Err(syn::Error::new(
                    key.span(),
                    format!("unknown `#[diagnostic(...)]` container option `{other}`"),
                ));
            }
        }
        if input.peek(Token![,]) {
            input.parse::<Token![,]>()?;
        }
    }
    Ok(())
}

fn parse_forward_group(input: ParseStream<'_>, out: &mut Vec<ForwardSpec>) -> syn::Result<()> {
    let content;
    parenthesized!(content in input);
    while !content.is_empty() {
        let variant: Ident = content.parse()?;
        content.parse::<Token![=>]>()?;
        let bracketed_types;
        bracketed!(bracketed_types in content);
        let types: Punctuated<Type, Token![,]> =
            bracketed_types.parse_terminated(Type::parse, Token![,])?;
        out.push(ForwardSpec {
            variant,
            sources: types.into_iter().collect(),
        });
        if content.peek(Token![,]) {
            content.parse::<Token![,]>()?;
        }
    }
    Ok(())
}

fn parse_extra_group(input: ParseStream<'_>, out: &mut Vec<ExtraTag>) -> syn::Result<()> {
    let content;
    parenthesized!(content in input);
    while !content.is_empty() {
        let key: LitStr = content.parse()?;
        content.parse::<Token![=]>()?;
        let value: LitStr = content.parse()?;
        out.push(ExtraTag { key, value });
        if content.peek(Token![,]) {
            content.parse::<Token![,]>()?;
        }
    }
    Ok(())
}

pub(crate) fn parse_variant_attrs(attrs: &[Attribute]) -> syn::Result<VariantOpts> {
    let mut opts = VariantOpts::default();
    for attr in attrs {
        if !attr.path().is_ident("diagnostic") {
            continue;
        }
        attr.parse_args_with(|input: ParseStream<'_>| {
            while !input.is_empty() {
                let key: Ident = input.parse()?;
                match key.to_string().as_str() {
                    "severity" => {
                        input.parse::<Token![=]>()?;
                        let lit: LitStr = input.parse()?;
                        opts.severity = Some(SeverityKind::parse_lit(&lit)?);
                    }
                    "delegate" => {
                        opts.delegate = true;
                        opts.delegate_span = Some(key.span());
                    }
                    other => {
                        return Err(syn::Error::new(
                            key.span(),
                            format!("unknown `#[diagnostic(...)]` variant option `{other}`"),
                        ));
                    }
                }
                if input.peek(Token![,]) {
                    input.parse::<Token![,]>()?;
                }
            }
            Ok(())
        })?;
    }
    Ok(opts)
}

pub(crate) fn field_has_record_attr(attrs: &[Attribute]) -> syn::Result<bool> {
    let mut record = false;
    for attr in attrs {
        if !attr.path().is_ident("diagnostic") {
            continue;
        }
        attr.parse_args_with(|input: ParseStream<'_>| {
            while !input.is_empty() {
                let key: Ident = input.parse()?;
                match key.to_string().as_str() {
                    "record" => record = true,
                    other => {
                        return Err(syn::Error::new(
                            key.span(),
                            format!("unknown `#[diagnostic(...)]` field option `{other}`"),
                        ));
                    }
                }
                if input.peek(Token![,]) {
                    input.parse::<Token![,]>()?;
                }
            }
            Ok(())
        })?;
    }
    Ok(record)
}

pub(crate) fn cfg_attrs(attrs: &[Attribute]) -> Vec<&Attribute> {
    attrs
        .iter()
        .filter(|attr| attr.path().is_ident("cfg"))
        .collect()
}

pub(crate) fn has_non_exhaustive(attrs: &[Attribute]) -> bool {
    attrs
        .iter()
        .any(|attr| attr.path().is_ident("non_exhaustive"))
}

pub(crate) fn find_transparent_error_attr(attrs: &[Attribute]) -> Option<Span> {
    for attr in attrs {
        if !attr.path().is_ident("error") {
            continue;
        }
        let is_transparent = attr
            .parse_args_with(|input: ParseStream<'_>| {
                if input.peek(Ident) {
                    let id: Ident = input.parse()?;
                    Ok(id == "transparent" && input.is_empty())
                } else {
                    Ok(false)
                }
            })
            .unwrap_or(false);
        if is_transparent {
            return Some(attr.path().segments[0].ident.span());
        }
    }
    None
}
