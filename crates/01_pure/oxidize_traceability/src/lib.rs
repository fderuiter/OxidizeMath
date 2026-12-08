#![doc = include_str!("../README.md")]
/// Single-pass `syn` AST visitor for verification and traceability metrics.
#[cfg(feature = "ast-analysis")]
pub mod ast_visitor;
/// Cross-platform forward-slash path normalization utilities.
pub mod path_utils;
/// Unified workspace traceability engine, AST cache, and certificate schema.
pub mod traceability;
/// Asynchronous virtual file system abstraction across native and WebAssembly targets.
pub mod vfs;
/// Workspace `Cargo.toml` root discovery and member manifest parsers.
pub mod workspace;
