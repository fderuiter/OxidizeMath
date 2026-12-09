// [cite:math_commons]
use super::{
    ArenaError, Diagnostic, IntBareissError, MathError, ScalarError, TransformError,
};
#[cfg(feature = "alloc")]
use super::{EvalError, GlslError, LexError, ParseError, ShaderEmitError};
use thiserror::Error;

/// Extensible crate-level umbrella error for `math_commons` workflows.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Error, Diagnostic)]
#[diagnostic(umbrella, forward(Math => [&'static str]))]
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
