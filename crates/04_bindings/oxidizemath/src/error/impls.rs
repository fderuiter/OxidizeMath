use diagnostics::{Diagnostic, DiagnosticVisitor, Severity};

pub(super) trait FacadeInnerError: std::error::Error + Diagnostic + 'static {
    fn as_std_error(&self) -> &(dyn std::error::Error + 'static);
    fn as_diagnostic(&self) -> &dyn Diagnostic;
}

impl<T: std::error::Error + Diagnostic + 'static> FacadeInnerError for T {
    #[verified_engine::verified]
    fn as_std_error(&self) -> &(dyn std::error::Error + 'static) {
        self
    }

    #[verified_engine::verified]
    fn as_diagnostic(&self) -> &dyn Diagnostic {
        self
    }
}

pub(super) enum InnerErrorRef<'a> {
    Domain(&'a dyn FacadeInnerError),
    Io(&'a std::io::Error),
}

pub(super) fn fmt_inner(
    inner: InnerErrorRef<'_>,
    f: &mut std::fmt::Formatter<'_>,
) -> std::fmt::Result {
    match inner {
        InnerErrorRef::Domain(err) => std::fmt::Display::fmt(err.as_std_error(), f),
        InnerErrorRef::Io(err) => std::fmt::Display::fmt(err, f),
    }
}

pub(super) fn source_inner(inner: InnerErrorRef<'_>) -> Option<&(dyn std::error::Error + 'static)> {
    match inner {
        InnerErrorRef::Domain(err) => Some(err.as_std_error()),
        InnerErrorRef::Io(err) => Some(err),
    }
}

pub(super) fn severity_inner(inner: InnerErrorRef<'_>) -> Severity {
    match inner {
        InnerErrorRef::Domain(err) => err.as_diagnostic().severity(),
        InnerErrorRef::Io(_) => Severity::Error,
    }
}

pub(super) fn visit_fields_inner(inner: InnerErrorRef<'_>, visitor: &mut dyn DiagnosticVisitor) {
    match inner {
        InnerErrorRef::Domain(err) => err.as_diagnostic().visit_fields(visitor),
        InnerErrorRef::Io(err) => {
            visitor.record_str("error_type", "IoError");
            visitor.record_display("description", err);
        }
    }
    visitor.record_str("umbrella_type", "oxidizemath::error::Error");
}

macro_rules! define_facade_error {
    (
        io: {
            $(#[doc = $io_doc:expr])*
            $io_variant:ident($io_ty:ty) $(,)?
        },
        variants: {
            $(
                $(#[doc = $doc:expr])*
                $(#[cfg($($cfg:tt)*)])?
                $variant:ident($err_ty:ty)
            ),* $(,)?
        }
    ) => {
        /// Feature-gated facade umbrella error converting any active leaf or crate umbrella error in one hop.
        #[non_exhaustive]
        #[derive(Debug)]
        pub enum Error {
            $(#[doc = $io_doc])*
            $io_variant($io_ty),
            $(
                $(#[doc = $doc])*
                $(#[cfg($($cfg)*)])?
                $variant($err_ty),
            )*
        }

        impl Error {
            #[verified_engine::verified]
            fn classify(&self) -> $crate::error::impls::InnerErrorRef<'_> {
                match self {
                    Self::$io_variant(err) => $crate::error::impls::InnerErrorRef::Io(err),
                    $(
                        $(#[cfg($($cfg)*)])?
                        Self::$variant(err) => $crate::error::impls::InnerErrorRef::Domain(err),
                    )*
                }
            }
        }

        impl From<$io_ty> for Error {
            #[verified_engine::verified]
            fn from(err: $io_ty) -> Self {
                Self::$io_variant(err)
            }
        }

        $(
            $(#[cfg($($cfg)*)])?
            impl From<$err_ty> for Error {
                #[verified_engine::verified]
                fn from(err: $err_ty) -> Self {
                    Self::$variant(err)
                }
            }
        )*

        impl std::fmt::Display for Error {
            #[verified_engine::verified]
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                $crate::error::impls::fmt_inner(self.classify(), f)
            }
        }

        impl std::error::Error for Error {
            #[verified_engine::verified]
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                $crate::error::impls::source_inner(self.classify())
            }
        }

        impl diagnostics::Diagnostic for Error {
            #[verified_engine::verified]
            fn severity(&self) -> diagnostics::Severity {
                $crate::error::impls::severity_inner(self.classify())
            }

            #[verified_engine::verified]
            fn visit_fields(&self, visitor: &mut dyn diagnostics::DiagnosticVisitor) {
                $crate::error::impls::visit_fields_inner(self.classify(), visitor);
            }
        }
    };
}

macro_rules! define_sharded_facade_error {
    (
        io: { $($io:tt)* },
        shards: [ $first:ident $(, $rest:ident)* $(,)? ]
    ) => {
        $first! {
            @chain [ $($rest),* ]
            io: { $($io)* },
            acc: {}
        }
    };
    (
        @chain [ $next:ident $(, $rest:ident)* ]
        io: { $($io:tt)* },
        acc: { $($acc:tt)* }
    ) => {
        $next! {
            @chain [ $($rest),* ]
            io: { $($io)* },
            acc: { $($acc)* }
        }
    };
    (
        @chain []
        io: { $($io:tt)* },
        acc: { $($acc:tt)* }
    ) => {
        define_facade_error! {
            io: { $($io)* },
            variants: { $($acc)* }
        }
    };
}
