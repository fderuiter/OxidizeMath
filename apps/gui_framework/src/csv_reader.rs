//! Bounded CSV/TSV delimited text reader for GUI data imports.
//!
//! Re-exports the canonical headless implementation from `oxidize_core::export`.

#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

pub use oxidizemath::export::{
    split_delimited_line, BoundedDelimitedReader, DelimitedRow, TabularError, DEFAULT_MAX_BYTES,
    DEFAULT_MAX_COLS, DEFAULT_MAX_ROWS,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tabular_error_converts_to_gui_error() {
        let reader = BoundedDelimitedReader::new().with_max_bytes(4);
        let err: crate::GuiError = reader.parse_rows("1,2,3,4,5").unwrap_err().into();
        assert!(err.contains("byte limit"));
    }
}
