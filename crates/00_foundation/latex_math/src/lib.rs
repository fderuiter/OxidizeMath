#![doc = include_str!("../README.md")]

pub mod ast;
mod commands;
pub mod delims;
pub mod env;
pub mod parser;
pub mod scanner;
pub mod symbols;

#[cfg(test)]
mod tests;

pub use ast::{
    LatexParseError, MathAccent, MathDelimiter, MathEnvKind, MathNode, MathSpace, MathStyle,
    ParseBudget, SymbolCategory,
};
pub use delims::contains_tall_math;
pub use parser::{parse_latex, parse_latex_with_budget};
pub use scanner::{read_command, read_group_arg, skip_whitespace};
pub use symbols::{
    SymbolEntry, accent_kind_from_cmd, is_delimiter_size_prefix, is_upright_function,
    lookup_delimiter_symbol, lookup_greek_or_ident, lookup_operator, lookup_symbol,
    map_blackboard_bold, resolve_text_escapes, style_from_cmd,
};
