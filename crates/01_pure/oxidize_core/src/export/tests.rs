//! Unit tests for `oxidize_core::export` (CWE-1236, RFC 4180, RFC 8259, bounded reader, tables).

use super::*;

#[test]
fn test_escape_csv_field_neutralizes_cwe1236_and_rfc4180() {
    assert_eq!(escape_csv_field("plain"), "plain");
    assert_eq!(escape_csv_field("=SUM(A1:A2)"), "\"'=SUM(A1:A2)\"");
    assert_eq!(escape_csv_field("+1+2"), "\"'+1+2\"");
    assert_eq!(escape_csv_field("-2+3"), "\"'-2+3\"");
    assert_eq!(escape_csv_field("@cmd"), "\"'@cmd\"");
    assert_eq!(escape_csv_field("\t=1+1"), "\"'\t=1+1\"");
    assert_eq!(escape_csv_field("\r=1+1"), "\"'\r=1+1\"");
    assert_eq!(
        escape_csv_field("  =HYPERLINK(\"x\")"),
        "\"'  =HYPERLINK(\"\"x\"\")\""
    );
    assert_eq!(escape_csv_field("  +cmd"), "\"'  +cmd\"");
    assert_eq!(escape_csv_field("  -cmd"), "\"'  -cmd\"");
    assert_eq!(escape_csv_field("  @cmd"), "\"'  @cmd\"");
    assert_eq!(escape_csv_field("hello, world"), "\"hello, world\"");
    assert_eq!(escape_csv_field("say \"hi\""), "\"say \"\"hi\"\"\"");
    assert_eq!(escape_csv_field("line1\nline2"), "\"line1\nline2\"");
    assert_eq!(escape_csv_field("a=b"), "\"a=b\"");
}

#[test]
fn test_escape_json_string_and_strip_utf8_bom() {
    assert_eq!(strip_utf8_bom("\u{feff}X,Y\n1,2"), "X,Y\n1,2");
    assert_eq!(strip_utf8_bom("X,Y\n1,2"), "X,Y\n1,2");
    assert_eq!(strip_utf8_bom(""), "");

    assert_eq!(
        escape_json_string("a\"b\\c\n\r\t\x08\x0C\x01"),
        "a\\\"b\\\\c\\n\\r\\t\\b\\f\\u0001"
    );
}

#[test]
fn test_bounded_reader_handles_csv_tsv_bom_comments_and_quotes() {
    let reader = BoundedDelimitedReader::new();
    let csv = "\u{feff}# comment\n\"Arm, \"\"A\"\"\", 12.5, 1\n\nControl, 8.0, 0\n";
    let rows = reader.parse_rows(csv).expect("valid csv");
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].line_number, 2);
    assert_eq!(rows[0].fields, vec!["Arm, \"A\"", "12.5", "1"]);
    assert_eq!(rows[1].line_number, 4);
    assert_eq!(rows[1].fields, vec!["Control", "8.0", "0"]);

    let tsv = "Treatment\t10.0\t1\nControl\t5.0\t0\n";
    let tsv_rows = reader.parse_rows(tsv).expect("valid tsv");
    assert_eq!(tsv_rows[0].fields, vec!["Treatment", "10.0", "1"]);
}

#[test]
fn test_bounded_reader_enforces_byte_row_column_and_quote_caps() {
    let byte_capped = BoundedDelimitedReader::new().with_max_bytes(8);
    assert_eq!(
        byte_capped.parse_rows("1,2,3,4,5,6"),
        Err(TabularError::PayloadTooLarge {
            max_bytes: 8,
            actual_bytes: 11,
        })
    );

    let row_capped = BoundedDelimitedReader::new().with_max_rows(2);
    assert_eq!(
        row_capped.parse_rows("1,2\n3,4\n5,6\n"),
        Err(TabularError::TooManyRows { max_rows: 2 })
    );

    let col_capped = BoundedDelimitedReader::new().with_max_cols(2);
    assert_eq!(
        col_capped.parse_rows("1,2,3\n"),
        Err(TabularError::TooManyColumns {
            line_number: 1,
            max_cols: 2,
        })
    );

    let reader = BoundedDelimitedReader::new();
    assert_eq!(
        reader.parse_rows("\"unterminated,1"),
        Err(TabularError::UnterminatedQuote { line_number: 1 })
    );
}

#[test]
fn test_bounded_grid_stride_and_multi_table_csv_json() {
    let large = ExportTable::from_bounded_grid_2d(
        "Large",
        512,
        512,
        vec!["x".into(), "y".into(), "v".into()],
        |x, y| {
            vec![
                ExportCell::Int(x as i64),
                ExportCell::Int(y as i64),
                ExportCell::Float(0.5),
            ]
        },
    );
    assert_eq!(large.rows.len(), MAX_RASTER_TABLE_ROWS);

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

    let csv = format_tables_csv(&[t1.clone(), t2.clone()]).expect("CSV");
    assert!(csv.starts_with("Table,\"'+col_a\",shared,extra\n"));
    assert!(csv.contains("\"'=EvilTable\",\"'@cmd\",1.5,\n"));
    assert!(csv.contains("Second,,,true\n"));

    let json = format_tables_json(&[t1, t2]).expect("JSON");
    assert!(json.contains("\"tables\""));
    assert!(json.contains("\"=EvilTable\""));
    assert!(json.contains("\"shared\": null"));
    assert!(json.contains("\"extra\": true"));
}
