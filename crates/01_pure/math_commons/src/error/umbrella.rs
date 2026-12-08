// [cite:math_commons]
use super::{
    ArenaError, Diagnostic, DiagnosticVisitor, IntBareissError, MathError, ScalarError, Severity,
    TransformError,
};
#[cfg(feature = "alloc")]
use super::{EvalError, GlslError, LexError, ParseError, ShaderEmitError};
use thiserror::Error;

/// Extensible crate-level umbrella error for `math_commons` workflows.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Error)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MathCommonsError {
    /// Core mathematical validation or dimension failure.
    #[error("{0}")]
    Math(#[from] MathError),
    /// Tier 0 `#![no_std]` byte-arena alignment or capacity failure.
    #[error("{0}")]
    Arena(#[from] ArenaError),
    /// Tier 0 scalar workspace or step-size validation failure.
    #[error("{0}")]
    Scalar(#[from] ScalarError),
    /// Discrete spectral transform validation failure.
    #[error("{0}")]
    Transform(#[from] TransformError),
    /// Exact integer Bareiss determinant overflow or division failure.
    #[error("{0}")]
    IntBareiss(#[from] IntBareissError),
    /// AST lexical analysis failure.
    #[cfg(feature = "alloc")]
    #[error("{0}")]
    Lex(#[from] LexError),
    /// AST syntax parsing failure.
    #[cfg(feature = "alloc")]
    #[error("{0}")]
    Parse(#[from] ParseError),
    /// AST runtime evaluation failure.
    #[cfg(feature = "alloc")]
    #[error("{0}")]
    Eval(#[from] EvalError),
    /// AST-to-GLSL transpilation failure.
    #[cfg(feature = "alloc")]
    #[error("{0}")]
    Glsl(#[from] GlslError),
    /// AST-to-WGSL/GLSL shader emission failure.
    #[cfg(feature = "alloc")]
    #[error("{0}")]
    ShaderEmit(#[from] ShaderEmitError),
}

impl MathCommonsError {
    fn as_diagnostic(&self) -> &dyn Diagnostic {
        match self {
            Self::Math(err) => err,
            Self::Arena(err) => err,
            Self::Scalar(err) => err,
            Self::Transform(err) => err,
            Self::IntBareiss(err) => err,
            #[cfg(feature = "alloc")]
            Self::Lex(err) => err,
            #[cfg(feature = "alloc")]
            Self::Parse(err) => err,
            #[cfg(feature = "alloc")]
            Self::Eval(err) => err,
            #[cfg(feature = "alloc")]
            Self::Glsl(err) => err,
            #[cfg(feature = "alloc")]
            Self::ShaderEmit(err) => err,
        }
    }
}

impl Diagnostic for MathCommonsError {
    fn severity(&self) -> Severity {
        self.as_diagnostic().severity()
    }

    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        self.as_diagnostic().visit_fields(visitor);
        visitor.record_str("umbrella_type", "MathCommonsError");
    }
}

impl From<&'static str> for MathCommonsError {
    fn from(reason: &'static str) -> Self {
        Self::Math(MathError::from(reason))
    }
}
