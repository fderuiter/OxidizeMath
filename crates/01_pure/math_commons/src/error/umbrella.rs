// [cite:math_commons]
use super::{ArenaError, IntBareissError, MathError, ScalarError, TransformError};
#[cfg(feature = "alloc")]
use super::{EvalError, GlslError, LexError, ParseError, ShaderEmitError};
use math_diagnostics::define_umbrella_error;

define_umbrella_error! {
    /// Extensible crate-level umbrella error for `math_commons` workflows.
    #[derive(Debug, Clone, PartialEq)]
    #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
    pub enum MathCommonsError {
        /// Core mathematical validation or dimension failure.
        Math(MathError),
        /// Tier 0 `#![no_std]` byte-arena alignment or capacity failure.
        Arena(ArenaError),
        /// Tier 0 scalar workspace or step-size validation failure.
        Scalar(ScalarError),
        /// Discrete spectral transform validation failure.
        Transform(TransformError),
        /// Exact integer Bareiss determinant overflow or division failure.
        IntBareiss(IntBareissError),
        /// AST lexical analysis failure.
        #[cfg(feature = "alloc")]
        Lex(LexError),
        /// AST syntax parsing failure.
        #[cfg(feature = "alloc")]
        Parse(ParseError),
        /// AST runtime evaluation failure.
        #[cfg(feature = "alloc")]
        Eval(EvalError),
        /// AST-to-GLSL transpilation failure.
        #[cfg(feature = "alloc")]
        Glsl(GlslError),
        /// AST-to-WGSL/GLSL shader emission failure.
        #[cfg(feature = "alloc")]
        ShaderEmit(ShaderEmitError),
    }
    transitive: {
        &'static str => Math(MathError),
    }
}
