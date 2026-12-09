//! Procedural derive macro for zero-allocation `math_diagnostics::Diagnostic` implementations.
#![doc = include_str!("../README.md")]

mod leaf;
mod parse;
mod umbrella;

use proc_macro::TokenStream;
use syn::{DeriveInput, parse_macro_input};

/// Derives `math_diagnostics::Diagnostic` for leaf and umbrella error types.
///
/// # Example
/// ```rust
/// use core::fmt;
/// use math_diagnostics_derive::Diagnostic;
///
/// mod stub {
///     #[derive(Debug, Clone, Copy, PartialEq, Eq)]
///     pub enum Severity { Info, Warning, Error, Fatal }
///     pub trait DiagnosticVisitor {
///         fn record_str(&mut self, _key: &str, _val: &str) {}
///         fn record_display(&mut self, _key: &str, _val: &dyn core::fmt::Display) {}
///     }
///     pub trait Diagnostic: core::error::Error {
///         fn severity(&self) -> Severity;
///         fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor);
///     }
/// }
/// use stub::{Diagnostic, Severity};
///
/// #[derive(Debug, Diagnostic)]
/// #[diagnostic(crate = stub)]
/// pub enum ExampleError {
///     #[diagnostic(severity = "Warning")]
///     StaleCache,
/// }
///
/// impl fmt::Display for ExampleError {
///     fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
///         f.write_str("stale cache")
///     }
/// }
///
/// impl core::error::Error for ExampleError {}
///
/// assert_eq!(ExampleError::StaleCache.severity(), Severity::Warning);
/// ```
#[proc_macro_derive(Diagnostic, attributes(diagnostic))]
pub fn derive_diagnostic(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match expand_diagnostic(&input) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

fn expand_diagnostic(input: &DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let opts = parse::parse_container_attrs(&input.attrs)?;
    if opts.umbrella {
        umbrella::expand_umbrella(input, &opts)
    } else {
        leaf::expand_leaf(input, &opts)
    }
}

#[cfg(test)]
mod tests {
    use super::expand_diagnostic;
    use syn::parse_str;

    #[test]
    fn expands_leaf_enum_with_severity_record_extra_and_delegate() {
        let input: syn::DeriveInput = parse_str(
            r#"
            #[diagnostic(severity = "Warning", extra("domain" = "demo"), forward(Inner => [SubErr]))]
            pub enum DemoError {
                #[diagnostic(severity = "Fatal")]
                Bad { #[diagnostic(record)] code: usize },
                #[diagnostic(delegate)]
                Inner(InnerErr),
            }
            "#,
        )
        .expect("parse leaf enum");
        let out = expand_diagnostic(&input)
            .expect("expand leaf")
            .to_string();
        assert!(out.contains("impl :: math_diagnostics :: Diagnostic for DemoError"));
        assert!(out.contains("Severity :: Warning"));
        assert!(out.contains("Severity :: Fatal"));
        assert!(out.contains("\"domain\""));
        assert!(out.contains("\"demo\""));
        assert!(out.contains("\"code\""));
        assert!(out.contains("visit_fields"));
        assert!(out.contains("impl :: core :: convert :: From < SubErr > for DemoError"));
    }

    #[test]
    fn expands_umbrella_enum_and_rejects_adr_violations() {
        let ok_input: syn::DeriveInput = parse_str(
            r#"
            #[non_exhaustive]
            #[diagnostic(umbrella, forward(Sub => [LeafA, LeafB]))]
            pub enum GoodUmbrella {
                #[cfg(feature = "a")]
                #[error("{0}")]
                Sub(SubErr),
            }
            "#,
        )
        .expect("parse umbrella enum");
        let out = expand_diagnostic(&ok_input)
            .expect("expand umbrella")
            .to_string();
        assert!(out.contains("\"umbrella_type\""));
        assert!(out.contains("\"GoodUmbrella\""));
        assert!(out.contains("feature = \"a\""));
        assert!(out.contains("From < LeafA > for GoodUmbrella"));
        assert!(out.contains("From < LeafB > for GoodUmbrella"));

        let no_ne: syn::DeriveInput = parse_str(
            r#"
            #[diagnostic(umbrella)]
            pub enum MissingNonExhaustive {
                Sub(SubErr),
            }
            "#,
        )
        .expect("parse missing non_exhaustive");
        let err_ne = expand_diagnostic(&no_ne).expect_err("must reject missing #[non_exhaustive]");
        assert!(err_ne.to_string().contains("non_exhaustive"));

        let transparent: syn::DeriveInput = parse_str(
            r#"
            #[non_exhaustive]
            #[diagnostic(umbrella)]
            pub enum BadTransparent {
                #[error(transparent)]
                Sub(SubErr),
            }
            "#,
        )
        .expect("parse transparent");
        let err_tr = expand_diagnostic(&transparent).expect_err("must reject transparent");
        assert!(err_tr.to_string().contains("transparent"));

        let bad_sev: syn::DeriveInput = parse_str(
            r#"
            #[diagnostic(severity = "Unknown")]
            pub struct BadSev;
            "#,
        )
        .expect("parse bad severity");
        let err_sev = expand_diagnostic(&bad_sev).expect_err("must reject unknown severity");
        assert!(err_sev.to_string().contains("unknown"));
    }
}
