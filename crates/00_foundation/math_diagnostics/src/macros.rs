/// Declares a `#[non_exhaustive]` `#![no_std]` crate-level umbrella error enum with
/// `Display`, `core::error::Error::source`, direct and transitive `From` conversions,
/// and zero-allocation [`Diagnostic`](crate::Diagnostic) telemetry recording `"umbrella_type"`.
///
/// # Example
/// ```rust
/// use core::error::Error as CoreError;
/// use core::fmt;
/// use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity, define_umbrella_error};
///
/// #[derive(Debug, Clone, PartialEq)]
/// pub struct LeafError;
///
/// impl fmt::Display for LeafError {
///     fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
///         f.write_str("leaf error")
///     }
/// }
///
/// impl CoreError for LeafError {}
///
/// impl Diagnostic for LeafError {
///     fn severity(&self) -> Severity {
///         Severity::Warning
///     }
///
///     fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
///         visitor.record_str("error_type", "LeafError");
///     }
/// }
///
/// define_umbrella_error! {
///     /// Example umbrella error.
///     #[derive(Debug, Clone, PartialEq)]
///     pub enum ExampleUmbrellaError {
///         /// Wrapped leaf error.
///         Leaf(LeafError),
///     }
/// }
///
/// let err = ExampleUmbrellaError::from(LeafError);
/// assert!(err.source().is_some());
/// assert_eq!(err.severity(), Severity::Warning);
/// ```
#[macro_export]
macro_rules! define_umbrella_error {
    (
        $(#[$enum_meta:meta])*
        pub enum $name:ident {
            $(
                $(#[doc = $doc:expr])*
                $(#[cfg($($cfg:tt)*)])?
                $variant:ident($err_ty:ty)
            ),* $(,)?
        }
        method_attrs: [$(#[$m_attr:meta])*],
        $(transitive: {
            $(
                $(#[cfg($($t_cfg:tt)*)])?
                $src_ty:ty => $via_variant:ident($via_ty:ty)
            ),* $(,)?
        } $(,)?)?
    ) => {
        $crate::define_umbrella_error! {
            @expand
            method_attrs: [$(#[$m_attr])*],
            enum_meta: [$(#[$enum_meta])*],
            name: $name,
            variants: [
                $(
                    { $(#[doc = $doc])* $(#[cfg($($cfg)*)])? $variant($err_ty) }
                ),*
            ],
            transitive: [
                $($(
                    { $(#[cfg($($t_cfg)*)])? $src_ty => $via_variant($via_ty) }
                ),*)?
            ]
        }
    };
    (
        $(#[$enum_meta:meta])*
        pub enum $name:ident {
            $(
                $(#[doc = $doc:expr])*
                $(#[cfg($($cfg:tt)*)])?
                $variant:ident($err_ty:ty)
            ),* $(,)?
        }
        $(transitive: {
            $(
                $(#[cfg($($t_cfg:tt)*)])?
                $src_ty:ty => $via_variant:ident($via_ty:ty)
            ),* $(,)?
        } $(,)?)?
    ) => {
        $crate::define_umbrella_error! {
            @expand
            method_attrs: [],
            enum_meta: [$(#[$enum_meta])*],
            name: $name,
            variants: [
                $(
                    { $(#[doc = $doc])* $(#[cfg($($cfg)*)])? $variant($err_ty) }
                ),*
            ],
            transitive: [
                $($(
                    { $(#[cfg($($t_cfg)*)])? $src_ty => $via_variant($via_ty) }
                ),*)?
            ]
        }
    };
    (
        @expand
        method_attrs: $method_attrs:tt,
        enum_meta: [$(#[$enum_meta:meta])*],
        name: $name:ident,
        variants: [
            $(
                { $(#[doc = $doc:expr])* $(#[cfg($($cfg:tt)*)])? $variant:ident($err_ty:ty) }
            ),*
        ],
        transitive: [
            $(
                { $(#[cfg($($t_cfg:tt)*)])? $src_ty:ty => $via_variant:ident($via_ty:ty) }
            ),*
        ]
    ) => {
        #[non_exhaustive]
        $(#[$enum_meta])*
        pub enum $name {
            $(
                $(#[doc = $doc])*
                $(#[cfg($($cfg)*)])?
                $variant($err_ty),
            )*
        }

        $crate::define_umbrella_error! {
            @impl_core
            method_attrs: $method_attrs,
            name: $name,
            variants: [
                $(
                    { $(#[cfg($($cfg)*)])? $variant($err_ty) }
                ),*
            ]
        }

        $(
            $crate::define_umbrella_error! {
                @impl_from
                method_attrs: $method_attrs,
                name: $name,
                variant: { $(#[cfg($($cfg)*)])? $variant($err_ty) }
            }
        )*

        $(
            $crate::define_umbrella_error! {
                @impl_transitive
                method_attrs: $method_attrs,
                name: $name,
                entry: { $(#[cfg($($t_cfg)*)])? $src_ty => $via_variant($via_ty) }
            }
        )*
    };
    (
        @impl_core
        method_attrs: [$(#[$m_attr:meta])*],
        name: $name:ident,
        variants: [
            $(
                { $(#[cfg($($cfg:tt)*)])? $variant:ident($err_ty:ty) }
            ),*
        ]
    ) => {
        impl ::core::fmt::Display for $name {
            $(#[$m_attr])*
            fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                match self {
                    $(
                        $(#[cfg($($cfg)*)])?
                        Self::$variant(err) => ::core::fmt::Display::fmt(err, f),
                    )*
                }
            }
        }

        impl ::core::error::Error for $name {
            $(#[$m_attr])*
            fn source(&self) -> ::core::option::Option<&(dyn ::core::error::Error + 'static)> {
                match self {
                    $(
                        $(#[cfg($($cfg)*)])?
                        Self::$variant(err) => ::core::option::Option::Some(err),
                    )*
                }
            }
        }

        impl $name {
            $(#[$m_attr])*
            fn as_diagnostic(&self) -> &dyn $crate::Diagnostic {
                match self {
                    $(
                        $(#[cfg($($cfg)*)])?
                        Self::$variant(err) => err,
                    )*
                }
            }
        }

        impl $crate::Diagnostic for $name {
            $(#[$m_attr])*
            fn severity(&self) -> $crate::Severity {
                self.as_diagnostic().severity()
            }

            $(#[$m_attr])*
            fn visit_fields(&self, visitor: &mut dyn $crate::DiagnosticVisitor) {
                self.as_diagnostic().visit_fields(visitor);
                visitor.record_str("umbrella_type", ::core::stringify!($name));
            }
        }
    };
    (
        @impl_from
        method_attrs: [$(#[$m_attr:meta])*],
        name: $name:ident,
        variant: { $(#[cfg($($cfg:tt)*)])? $variant:ident($err_ty:ty) }
    ) => {
        $(#[cfg($($cfg)*)])?
        impl ::core::convert::From<$err_ty> for $name {
            $(#[$m_attr])*
            fn from(err: $err_ty) -> Self {
                Self::$variant(err)
            }
        }
    };
    (
        @impl_transitive
        method_attrs: [$(#[$m_attr:meta])*],
        name: $name:ident,
        entry: { $(#[cfg($($t_cfg:tt)*)])? $src_ty:ty => $via_variant:ident($via_ty:ty) }
    ) => {
        $(#[cfg($($t_cfg)*)])?
        impl ::core::convert::From<$src_ty> for $name {
            $(#[$m_attr])*
            fn from(err: $src_ty) -> Self {
                Self::$via_variant(<$via_ty as ::core::convert::From<$src_ty>>::from(err))
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use crate::{Diagnostic, DiagnosticVisitor, Severity};
    use core::error::Error as CoreError;
    use core::fmt;

    #[derive(Debug, Clone, PartialEq)]
    pub struct InnerAlphaError(u32);

    impl fmt::Display for InnerAlphaError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "alpha error {}", self.0)
        }
    }

    impl CoreError for InnerAlphaError {}

    impl Diagnostic for InnerAlphaError {
        fn severity(&self) -> Severity {
            Severity::Warning
        }

        fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
            visitor.record_str("error_type", "InnerAlphaError");
            visitor.record_u32("code_num", self.0);
        }
    }

    impl From<&'static str> for InnerAlphaError {
        fn from(_: &'static str) -> Self {
            Self(99)
        }
    }

    #[cfg(feature = "std")]
    #[derive(Debug, Clone, PartialEq)]
    pub struct InnerBetaError;

    #[cfg(feature = "std")]
    impl fmt::Display for InnerBetaError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("beta error")
        }
    }

    #[cfg(feature = "std")]
    impl CoreError for InnerBetaError {}

    #[cfg(feature = "std")]
    impl Diagnostic for InnerBetaError {
        fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
            visitor.record_str("error_type", "InnerBetaError");
        }
    }

    define_umbrella_error! {
        /// Synthetic umbrella for testing `define_umbrella_error!`.
        #[derive(Debug, Clone, PartialEq)]
        pub enum SyntheticUmbrellaError {
            /// Alpha variant.
            Alpha(InnerAlphaError),
            /// Feature-gated beta variant.
            #[cfg(feature = "std")]
            Beta(InnerBetaError),
        }
        transitive: {
            &'static str => Alpha(InnerAlphaError),
        }
    }

    struct UmbrellaFieldRecorder {
        umbrella_seen: bool,
        error_type_seen: bool,
        field_count: usize,
    }

    impl DiagnosticVisitor for UmbrellaFieldRecorder {
        fn record_str(&mut self, key: &str, value: &str) {
            if key == "umbrella_type" && value == "SyntheticUmbrellaError" {
                self.umbrella_seen = true;
            }
            if key == "error_type" && value == "InnerAlphaError" {
                self.error_type_seen = true;
            }
            self.field_count += 1;
        }

        fn record_display(&mut self, _key: &str, _value: &dyn fmt::Display) {
            self.field_count += 1;
        }
    }

    #[test]
    fn umbrella_macro_preserves_source_from_and_no_std_diagnostics() {
        let direct = SyntheticUmbrellaError::from(InnerAlphaError(7));
        assert!(direct.source().is_some());
        assert_eq!(direct.severity(), Severity::Warning);
        assert_eq!(
            direct.clone(),
            SyntheticUmbrellaError::Alpha(InnerAlphaError(7))
        );

        let transitive = SyntheticUmbrellaError::from("str reason");
        assert_eq!(
            transitive,
            SyntheticUmbrellaError::Alpha(InnerAlphaError(99))
        );
        assert!(transitive.source().is_some());

        let mut rec = UmbrellaFieldRecorder {
            umbrella_seen: false,
            error_type_seen: false,
            field_count: 0,
        };
        direct.visit_fields(&mut rec);
        assert!(rec.umbrella_seen);
        assert!(rec.error_type_seen);
        assert_eq!(rec.field_count, 3);
    }

    #[cfg(feature = "std")]
    #[test]
    fn umbrella_macro_allocates_zero_bytes_under_verified_engine() {
        let ((seen_umbrella, seen_source, sev), _metrics) =
            verified_engine::engine::VerifiedEngine::run_verified(|| {
                let err = SyntheticUmbrellaError::from("zero-alloc");
                let mut rec = UmbrellaFieldRecorder {
                    umbrella_seen: false,
                    error_type_seen: false,
                    field_count: 0,
                };
                err.visit_fields(&mut rec);
                (rec.umbrella_seen, err.source().is_some(), err.severity())
            });
        assert!(seen_umbrella);
        assert!(seen_source);
        assert_eq!(sev, Severity::Warning);

        let beta = SyntheticUmbrellaError::from(InnerBetaError);
        assert!(beta.source().is_some());
        let meta = beta.metadata();
        assert_eq!(
            meta.get("umbrella_type").map(std::string::String::as_str),
            Some("SyntheticUmbrellaError")
        );
    }
}
