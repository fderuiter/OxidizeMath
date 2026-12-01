use proc_macro2::{Span, TokenStream};
use quote::{ToTokens, quote, quote_spanned};
use syn::parse::ParseStream;
use syn::spanned::Spanned;

pub(super) fn push_error(errors: &mut Option<syn::Error>, err: syn::Error) {
    match errors {
        Some(existing) => existing.combine(err),
        None => *errors = Some(err),
    }
}

#[derive(Default)]
struct RawFieldBounds {
    has_attr: Option<Span>,
    skip: Option<Span>,
    seen_min: bool,
    seen_max: bool,
    seen_step: bool,
    has_invalid_value: bool,
    min: Option<(f64, Span)>,
    max: Option<(f64, Span)>,
    step: Option<(f64, Span)>,
}

fn eval_numeric_lit(
    lit: &syn::Lit,
    neg: bool,
    span: Span,
) -> Result<(f64, Span), (syn::Error, bool)> {
    let raw = match lit {
        syn::Lit::Float(lf) => lf.base10_parse::<f64>().map_err(|_| {
            (
                syn::Error::new(span, "invalid floating-point literal in `#[theory]` bound"),
                true,
            )
        })?,
        syn::Lit::Int(li) => li.base10_parse::<f64>().map_err(|_| {
            (
                syn::Error::new(span, "invalid integer literal in `#[theory]` bound"),
                true,
            )
        })?,
        _ => {
            return Err((
                syn::Error::new(
                    span,
                    "expected a finite integer or float literal for `#[theory]` bound",
                ),
                true,
            ));
        }
    };
    let signed = if neg { -raw } else { raw };
    if !signed.is_finite() {
        return Err((
            syn::Error::new(
                span,
                "parameter bound must be a finite number (literal overflows `f64`)",
            ),
            true,
        ));
    }
    Ok((signed, span))
}

fn parse_finite_bound_literal(input: ParseStream<'_>) -> Result<(f64, Span), (syn::Error, bool)> {
    let neg: Option<syn::Token![-]> = input.parse().map_err(|e| (e, false))?;
    if input.peek(syn::Lit) {
        let lit: syn::Lit = input.parse().map_err(|e| (e, false))?;
        let span = match neg {
            Some(minus) => minus.span.join(lit.span()).unwrap_or_else(|| lit.span()),
            None => lit.span(),
        };
        return eval_numeric_lit(&lit, neg.is_some(), span);
    }

    if let Ok(expr) = input.parse::<syn::Expr>() {
        let expr_span = match neg {
            Some(minus) => minus.span.join(expr.span()).unwrap_or_else(|| expr.span()),
            None => expr.span(),
        };
        return Err((
            syn::Error::new(
                expr_span,
                "expected a finite integer or float literal for `#[theory]` bound",
            ),
            true,
        ));
    }

    Err((
        input.error("expected a finite integer or float literal for `#[theory]` bound"),
        false,
    ))
}

fn record_bound_key(
    meta: &syn::meta::ParseNestedMeta<'_>,
    slot: &mut Option<(f64, Span)>,
    seen: &mut bool,
    key_name: &str,
    has_invalid_value: &mut bool,
    errors: &mut Option<syn::Error>,
) -> syn::Result<()> {
    if *seen {
        return Err(meta.error(format!("duplicate `{key_name}` key in `#[theory]`")));
    }
    *seen = true;
    let value = meta.value()?;
    match parse_finite_bound_literal(value) {
        Ok(parsed) => {
            *slot = Some(parsed);
            Ok(())
        }
        Err((err, consumed)) => {
            *has_invalid_value = true;
            if consumed {
                push_error(errors, err);
                Ok(())
            } else {
                Err(err)
            }
        }
    }
}

fn record_skip_key(
    meta: &syn::meta::ParseNestedMeta<'_>,
    skip_slot: &mut Option<Span>,
) -> syn::Result<()> {
    if skip_slot.is_some() {
        return Err(meta.error("duplicate `skip` key in `#[theory]`"));
    }
    if meta.input.peek(syn::Token![=]) {
        return Err(meta.error("`skip` in `#[theory(skip)]` does not take a value"));
    }
    *skip_slot = Some(meta.path.span());
    Ok(())
}

fn check_missing_bound_keys(
    bounds: &RawFieldBounds,
    field_name: &str,
    field_span: Span,
    errors: &mut Option<syn::Error>,
) -> bool {
    let mut missing = Vec::new();
    if !bounds.seen_min {
        missing.push("`min`");
    }
    if !bounds.seen_max {
        missing.push("`max`");
    }
    if !bounds.seen_step {
        missing.push("`step`");
    }
    if missing.is_empty() {
        return true;
    }
    if !(bounds.has_invalid_value && !bounds.seen_min && !bounds.seen_max && !bounds.seen_step) {
        let span = bounds.has_attr.unwrap_or(field_span);
        push_error(
            errors,
            syn::Error::new(
                span,
                format!(
                    "field `{field_name}` in `#[derive(Theory)]` is missing required `#[theory]` key(s): {}; specify `min`, `max`, and `step` or `#[theory(skip)]`",
                    missing.join(", ")
                ),
            ),
        );
    }
    false
}

fn validate_field_bounds(
    bounds: RawFieldBounds,
    field: &syn::Field,
    errors: &mut Option<syn::Error>,
) -> Option<(f64, f64, f64)> {
    let field_name = field
        .ident
        .as_ref()
        .map_or_else(|| "<unnamed>".into(), ToString::to_string);
    let field_span = field
        .ident
        .as_ref()
        .map_or_else(|| field.span(), Spanned::span);

    if bounds.has_attr.is_none() {
        let msg = format!(
            "field `{field_name}` in `#[derive(Theory)]` struct must specify `#[theory(min = ..., max = ..., step = ...)]` or `#[theory(skip)]`"
        );
        push_error(errors, syn::Error::new(field_span, msg));
        return None;
    }

    if let Some(skip_span) = bounds.skip {
        if bounds.seen_min || bounds.seen_max || bounds.seen_step {
            let msg = format!(
                "`#[theory(skip)]` cannot be combined with `min`, `max`, or `step` on field `{field_name}`"
            );
            push_error(errors, syn::Error::new(skip_span, msg));
        }
        return None;
    }

    if !check_missing_bound_keys(&bounds, &field_name, field_span, errors) {
        return None;
    }
    let ((min_val, min_span), (max_val, _), (step_val, step_span)) =
        (bounds.min?, bounds.max?, bounds.step?);

    if step_val <= 0.0 {
        let msg = format!("`step` must be greater than 0.0, found {step_val}");
        push_error(errors, syn::Error::new(step_span, msg));
    }
    if min_val > max_val {
        let msg = format!("`min` ({min_val}) must not exceed `max` ({max_val})");
        push_error(errors, syn::Error::new(min_span, msg));
    }
    Some((min_val, max_val, step_val))
}

fn parse_field_bounds(
    field: &syn::Field,
    errors: &mut Option<syn::Error>,
) -> Option<(f64, f64, f64)> {
    let mut bounds = RawFieldBounds::default();
    for attr in &field.attrs {
        if !attr.path().is_ident("theory") {
            continue;
        }
        bounds.has_attr.get_or_insert_with(|| attr.span());
        let res = attr.parse_nested_meta(|meta| {
            let h_inv = &mut bounds.has_invalid_value;
            if meta.path.is_ident("min") {
                record_bound_key(&meta, &mut bounds.min, &mut bounds.seen_min, "min", h_inv, errors)
            } else if meta.path.is_ident("max") {
                record_bound_key(&meta, &mut bounds.max, &mut bounds.seen_max, "max", h_inv, errors)
            } else if meta.path.is_ident("step") {
                record_bound_key(
                    &meta,
                    &mut bounds.step,
                    &mut bounds.seen_step,
                    "step",
                    h_inv,
                    errors,
                )
            } else if meta.path.is_ident("skip") {
                record_skip_key(&meta, &mut bounds.skip)
            } else {
                bounds.has_invalid_value = true;
                let key = meta.path.to_token_stream().to_string();
                Err(meta.error(format!(
                    "unknown field-level `#[theory]` key `{key}`; valid keys are `min`, `max`, `step`, `skip`"
                )))
            }
        });
        if let Err(err) = res {
            push_error(errors, err);
        }
    }
    validate_field_bounds(bounds, field, errors)
}

pub(super) fn build_field_tokens(
    fields: &[&syn::Field],
    sm_path: &TokenStream,
    errors: &mut Option<syn::Error>,
) -> (Vec<TokenStream>, Vec<TokenStream>) {
    let mut type_checks = Vec::new();
    let mut field_params = Vec::new();

    for field in fields {
        let Some((min, max, step)) = parse_field_bounds(field, errors) else {
            continue;
        };
        let Some(field_ident) = field.ident.as_ref() else {
            continue;
        };
        let field_name = field_ident.to_string();
        let field_ty = &field.ty;
        let ty_span = field_ty.span();
        let are_integral = min.fract() == 0.0 && max.fract() == 0.0 && step.fract() == 0.0;

        type_checks.push(quote_spanned! {ty_span=>
            assert_theory_numeric::<#field_ty>(&self.#field_ident);
            const _: () = {
                validate_theory_bounds::<#field_ty>(#min, #max, #step, #are_integral);
            };
        });
        field_params.push(quote! {
            map.insert(
                #field_name.to_string(),
                #sm_path::theory::ParameterConstraint {
                    min: #min,
                    max: #max,
                    step: #step,
                },
            );
        });
    }

    (type_checks, field_params)
}

fn signed_numeric_specs() -> [(TokenStream, TokenStream, TokenStream, bool); 6] {
    [
        (quote!(i8), quote!(-128.0), quote!(127.0), true),
        (quote!(i16), quote!(-32_768.0), quote!(32_767.0), true),
        (
            quote!(i32),
            quote!(-2_147_483_648.0),
            quote!(2_147_483_647.0),
            true,
        ),
        (
            quote!(i64),
            quote!(-9_223_372_036_854_775_808.0),
            quote!(f64::from_bits(0x43df_ffff_ffff_ffff)),
            true,
        ),
        (
            quote!(i128),
            quote!(f64::from_bits(0xc7e0_0000_0000_0000)),
            quote!(f64::from_bits(0x47df_ffff_ffff_ffff)),
            true,
        ),
        (
            quote!(isize),
            quote!(if ::core::mem::size_of::<isize>() >= 8 {
                -9_223_372_036_854_775_808.0
            } else {
                -2_147_483_648.0
            }),
            quote!(if ::core::mem::size_of::<isize>() >= 8 {
                f64::from_bits(0x43df_ffff_ffff_ffff)
            } else {
                2_147_483_647.0
            }),
            true,
        ),
    ]
}

fn unsigned_and_float_specs() -> [(TokenStream, TokenStream, TokenStream, bool); 8] {
    [
        (quote!(u8), quote!(0.0), quote!(255.0), true),
        (quote!(u16), quote!(0.0), quote!(65_535.0), true),
        (quote!(u32), quote!(0.0), quote!(4_294_967_295.0), true),
        (
            quote!(u64),
            quote!(0.0),
            quote!(f64::from_bits(0x43ef_ffff_ffff_ffff)),
            true,
        ),
        (
            quote!(u128),
            quote!(0.0),
            quote!(f64::from_bits(0x47ef_ffff_ffff_ffff)),
            true,
        ),
        (
            quote!(usize),
            quote!(0.0),
            quote!(if ::core::mem::size_of::<usize>() >= 8 {
                f64::from_bits(0x43ef_ffff_ffff_ffff)
            } else {
                4_294_967_295.0
            }),
            true,
        ),
        (
            quote!(f32),
            quote!(-3.402_823_466_385_288_6e38_f64),
            quote!(3.402_823_466_385_288_6e38_f64),
            false,
        ),
        (quote!(f64), quote!(f64::MIN), quote!(f64::MAX), false),
    ]
}

fn theory_numeric_impls() -> TokenStream {
    let impls = signed_numeric_specs()
        .into_iter()
        .chain(unsigned_and_float_specs())
        .map(|(ty, min_e, max_e, is_int)| {
            quote! {
                impl TheoryNumeric for #ty {
                    const MIN: f64 = #min_e;
                    const MAX: f64 = #max_e;
                    const IS_INTEGER: bool = #is_int;
                }
            }
        });
    quote! { #(#impls)* }
}

pub(super) fn build_theory_parameters_body(
    type_checks: &[TokenStream],
    field_params: &[TokenStream],
) -> TokenStream {
    if field_params.is_empty() {
        return quote! {
            ::std::collections::HashMap::new()
        };
    }
    let impls = theory_numeric_impls();
    quote! {
        trait TheoryNumeric {
            const MIN: f64;
            const MAX: f64;
            const IS_INTEGER: bool;
        }
        #impls
        fn assert_theory_numeric<TheoryNumericTarget: TheoryNumeric>(
            _: &TheoryNumericTarget,
        ) {}
        const fn validate_theory_bounds<TheoryNumericTarget: TheoryNumeric>(
            min: f64,
            max: f64,
            step: f64,
            are_integral: bool,
        ) {
            assert!(
                min >= TheoryNumericTarget::MIN && max <= TheoryNumericTarget::MAX,
                "`#[theory]` `min` and `max` bounds exceed the field type's representable `[MIN, MAX]` range"
            );
            if TheoryNumericTarget::IS_INTEGER {
                assert!(
                    are_integral,
                    "integer `#[theory]` fields require whole-number `min`, `max`, and `step` bounds"
                );
                assert!(
                    step * 0.5 <= TheoryNumericTarget::MAX * 0.5 - TheoryNumericTarget::MIN * 0.5,
                    "integer `#[theory]` `step` exceeds the field type's representable range"
                );
            }
        }
        #(#type_checks)*
        let mut map = ::std::collections::HashMap::new();
        #(#field_params)*
        map
    }
}
