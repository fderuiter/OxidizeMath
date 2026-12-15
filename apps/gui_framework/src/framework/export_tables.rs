//! Typed multi-column table and stride-bounded 2D matrix export types and serializers.
//!
//! Re-exports the canonical headless implementation from `oxidize_core::export`.

#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

pub use oxidizemath::export::{
    compute_grid_2d_stride, format_tables_csv, format_tables_json, ExportCell, ExportTable,
    MAX_RASTER_TABLE_ROWS,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_export_tables_json_parses_with_serde_json() {
        let t1 = ExportTable::new(
            "=EvilTable",
            vec!["+col_a".into(), "shared".into()],
            vec![vec![ExportCell::text("@cmd"), ExportCell::Float(1.5)]],
        );
        let t2 = ExportTable::new(
            "Second",
            vec!["shared".into(), "extra".into()],
            vec![vec![ExportCell::Float(f64::NAN), ExportCell::Bool(true)]],
        );
        let json = format_tables_json(&[t1, t2]).expect("JSON");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        let tables = parsed["tables"].as_object().expect("tables object");
        assert_eq!(tables.len(), 2);
        assert!(tables["Second"][0]["shared"].is_null());
    }
}
