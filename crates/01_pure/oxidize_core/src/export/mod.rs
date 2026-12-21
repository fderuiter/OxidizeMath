//! Headless CSV/JSON escaping, UTF-8 BOM stripping, bounded delimited parsing,
//! and typed multi-column table serialization utilities.
//!
//! This module is strictly GUI-free and compiles on both native and `wasm32-unknown-unknown`
//! targets with zero UI or `serde_json` runtime dependencies.

/// Export capability declarations and shader export format/dialect descriptors.
pub mod capabilities;
/// Unified headless LaTeX, Rust, and Python code artifact representation.
pub mod code_artifact;
/// RFC 4180 + CWE-1236 CSV escaping, RFC 8259 JSON string escaping, and UTF-8 BOM stripping.
pub mod escape;
/// Bounded CSV/TSV delimited text reader with byte, row, and column ceilings.
pub mod reader;
/// Typed multi-column table and stride-bounded 2D matrix serializers.
pub mod tables;

#[cfg(test)]
mod tests;

pub use capabilities::{
    DEFAULT_AUDIO_DISABLED_REASON, ExportCapabilities, ShaderDialect, ShaderExportFormat,
};
pub use code_artifact::{CodeArtifact, CodeArtifactError};
pub use escape::{escape_csv_field, escape_json_string, strip_utf8_bom};
pub use reader::{
    BoundedDelimitedReader, DEFAULT_MAX_BYTES, DEFAULT_MAX_COLS, DEFAULT_MAX_ROWS, DelimitedRow,
    TabularError, split_delimited_line,
};
pub use tables::{
    ExportCell, ExportTable, MAX_RASTER_TABLE_ROWS, compute_grid_2d_stride, format_tables_csv,
    format_tables_json,
};
