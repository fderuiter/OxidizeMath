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
    for reason in CANONICAL_ALLOC_OK_REASONS {
        assert!(
            parse_verified_args(quote! { alloc_ok = #reason })
                .unwrap()
                .alloc_ok
        );
    }
    assert!(parse_verified_args(quote! { "opt_out" }).is_err());
    assert!(parse_verified_args(quote! { not_opt_out = "x" }).is_err());
    assert!(parse_verified_args(quote! { opt_out = "" }).is_err());
    assert!(parse_verified_args(quote! { allow_recursion = "   " }).is_err());
    assert!(parse_verified_args(quote! { alloc_ok = "" }).is_err());
    assert!(parse_verified_args(quote! { alloc_ok = "custom_unknown_reason" }).is_err());
    assert!(
        parse_verified_args(quote! { alloc_ok = "constructor", alloc_ok = "formatter" }).is_err()
    );
}

#[test]
fn test_const_fn_skips_metrics_but_enforces_static_rules() {
    let ve = quote! { ::verified_engine };
    for runtime_metrics in [false, true] {
        let ok_out = verified_impl_with_mode(
            quote! {},
            quote! { pub const fn double(x: i32) -> i32 { x + x } },
            &ve,
            runtime_metrics,
        )
        .to_string();
        assert!(!ok_out.contains("increment_calls"));
        assert!(!ok_out.contains("compile_error"));

        let rec_out = verified_impl_with_mode(
            quote! {},
            quote! { pub const fn bad(n: u32) -> u32 { bad(n) } },
            &ve,
            runtime_metrics,
        )
        .to_string();
        assert!(rec_out.contains("compile_error"));
        assert!(!rec_out.contains("severity"));
    }
}

#[test]
fn test_runtime_metrics_flag_controls_counter_injection_and_preserves_static_checks() {
    let ve = quote! { ::verified_engine };
    let input = quote! {
        pub fn affine_load(xs: &mut [f64], scale: f64, bias: f64) -> f64 {
            xs[0] += bias;
            xs[0] * scale + bias
        }
    };

    let plain = verified_impl_with_mode(quote! {}, input.clone(), &ve, false);
    let plain_str = plain.to_string();
    assert_eq!(plain_str, input.to_string());
    assert!(!plain_str.contains("is_verification_enabled"));
    assert!(!plain_str.contains("increment_calls"));
    assert!(!plain_str.contains("increment_arithmetic"));
    assert!(!plain_str.contains("increment_memory_loads"));
    assert!(!plain_str.contains("increment_memory_stores"));

    let instrumented = verified_impl_with_mode(quote! {}, input.clone(), &ve, true).to_string();
    assert!(instrumented.contains("is_verification_enabled"));
    assert!(instrumented.contains("increment_calls"));
    assert!(instrumented.contains("increment_arithmetic"));
    assert!(instrumented.contains("increment_memory_loads"));
    assert!(instrumented.contains("increment_memory_stores"));

    let default_mode = verified_impl(quote! {}, input).to_string();
    assert_eq!(
        default_mode.contains("increment_calls"),
        cfg!(feature = "runtime-metrics")
    );

    let rec_plain = verified_impl_with_mode(
        quote! {},
        quote! { pub fn bad_rec(n: u32) -> u32 { bad_rec(n) } },
        &ve,
        false,
    )
    .to_string();
    assert!(rec_plain.contains("compile_error"));
}

#[test]
fn test_trait_signature_and_container_rejection() {
    let ve = quote! { ::verified_engine };
    for runtime_metrics in [false, true] {
        let sig_out = verified_impl_with_mode(
            quote! {},
            quote! { fn apply(&self, x: f64) -> f64; },
            &ve,
            runtime_metrics,
        )
        .to_string();
        assert!(!sig_out.contains("compile_error"));

        for bad in [
            quote! { struct S { a: i32 } },
            quote! { enum E { A } },
            quote! { mod m {} },
            quote! { impl S {} },
        ] {
            let err_out = verified_impl_with_mode(quote! {}, bad, &ve, runtime_metrics).to_string();
            assert!(err_out.contains("compile_error"));
            assert!(!err_out.contains("severity"));
        }
    }
}
