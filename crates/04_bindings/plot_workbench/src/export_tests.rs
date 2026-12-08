use super::*;

#[test]
fn test_format_csv() {
    let datasets = vec![
        ("Series 1".to_string(), vec![[0.0, 1.0], [2.0, 3.0]]),
        ("Series 2".to_string(), vec![[4.0, 5.0]]),
    ];
    let csv = format_csv(&datasets);
    assert!(csv.contains("Dataset,X,Y"));
    assert!(csv.contains("Series 1,0,1"));
    assert!(csv.contains("Series 1,2,3"));
    assert!(csv.contains("Series 2,4,5"));
}

#[test]
fn test_format_json() {
    let datasets = vec![("Series 1".to_string(), vec![[0.0, 1.0]])];
    let json = format_json(&datasets);
    assert!(json.contains("\"dataset\": \"Series 1\""));
    assert!(json.contains("\"x\": 0"));
    assert!(json.contains("\"y\": 1"));
}

#[test]
fn test_escape_csv_field_neutralization_and_quoting() {
    // Formula characters at start are prefixed with single quote and wrapped in double quotes
    assert_eq!(escape_csv_field("=SUM(A1)"), "\"'=SUM(A1)\"");
    assert_eq!(escape_csv_field("+123"), "\"'+123\"");
    assert_eq!(escape_csv_field("-456"), "\"'-456\"");
    assert_eq!(escape_csv_field("@cmd"), "\"'@cmd\"");
    assert_eq!(escape_csv_field("\t=SUM"), "\"'\t=SUM\"");
    assert_eq!(escape_csv_field("  =SUM"), "\"'  =SUM\"");

    // Names containing only formula prefixes
    assert_eq!(escape_csv_field("="), "\"'=\"");
    assert_eq!(escape_csv_field("+"), "\"'+\"");
    assert_eq!(escape_csv_field("-"), "\"\'-\"");
    assert_eq!(escape_csv_field("@"), "\"'@\"");
    assert_eq!(escape_csv_field("==="), "\"'===\"");
    assert_eq!(escape_csv_field("+-@="), "\"'+-@=\"");

    // Commas, quotes, and repeated quotes
    assert_eq!(escape_csv_field("Series, 1"), "\"Series, 1\"");
    assert_eq!(escape_csv_field("Series \"A\""), "\"Series \"\"A\"\"\"");
    assert_eq!(
        escape_csv_field("\"\"\"quoted\"\"\""),
        "\"\"\"\"\"\"\"quoted\"\"\"\"\"\"\""
    );

    // Strings with embedded line breaks
    assert_eq!(escape_csv_field("Line 1\nLine 2"), "\"Line 1\nLine 2\"");
    assert_eq!(escape_csv_field("Line 1\r\nLine 2"), "\"Line 1\r\nLine 2\"");

    // Empty string and unmodified alphanumeric names
    assert_eq!(escape_csv_field(""), "");
    assert_eq!(escape_csv_field("Series 1"), "Series 1");
    assert_eq!(escape_csv_field("Test Series"), "Test Series");
    assert_eq!(escape_csv_field("Signal A"), "Signal A");
}

#[test]
fn test_escape_json_string_escaping() {
    assert_eq!(escape_json_string("Series \"1\""), "Series \\\"1\\\"");
    assert_eq!(escape_json_string("C:\\path\\file"), "C:\\\\path\\\\file");
    assert_eq!(
        escape_json_string("Line 1\nLine 2\tTab"),
        "Line 1\\nLine 2\\tTab"
    );
    assert_eq!(
        escape_json_string("\x00\x08\x0C\x1F"),
        "\\u0000\\b\\f\\u001f"
    );
    assert_eq!(escape_json_string(""), "");
    assert_eq!(escape_json_string("Series 1"), "Series 1");
}

#[test]
fn test_format_csv_with_sanitization() {
    let datasets = vec![
        ("=cmd|' /C calc'!A0".to_string(), vec![[0.0, 1.0]]),
        ("Series, 1".to_string(), vec![[2.0, 3.0]]),
        ("Normal Series".to_string(), vec![[4.0, 5.0]]),
    ];
    let csv = format_csv(&datasets);
    assert!(csv.starts_with("Dataset,X,Y\n"));
    assert!(csv.contains("\"'=cmd|' /C calc'!A0\",0,1\n"));
    assert!(csv.contains("\"Series, 1\",2,3\n"));
    assert!(csv.contains("Normal Series,4,5\n"));
}

#[test]
fn test_format_json_with_escaping() {
    let datasets = vec![(
        "Series \"Alpha\"\nSpecial\tData".to_string(),
        vec![[1.0, 2.0]],
    )];
    let json = format_json(&datasets);
    assert!(json.starts_with("[\n"));
    assert!(json.contains("\"dataset\": \"Series \\\"Alpha\\\"\\nSpecial\\tData\""));
    assert!(json.contains("\"x\": 1, \"y\": 2"));
}

#[test]
fn test_parse_csv_quoted_tokens() {
    let content = "Dataset,X,Y\n\"Series, A\",0.0,1.0\n\"Series \"\"Special\"\" B\",1.0,2.0\n\"'=SUM(A1)\",2.0,3.0\n";
    let datasets = parse_csv(content);
    assert_eq!(datasets.len(), 3);

    let series_a = datasets.iter().find(|d| d.name == "Series, A").unwrap();
    assert_eq!(series_a.points, vec![[0.0, 1.0]]);

    let series_b = datasets
        .iter()
        .find(|d| d.name == "Series \"Special\" B")
        .unwrap();
    assert_eq!(series_b.points, vec![[1.0, 2.0]]);

    let series_formula = datasets.iter().find(|d| d.name == "=SUM(A1)").unwrap();
    assert_eq!(series_formula.points, vec![[2.0, 3.0]]);
}

#[test]
fn test_split_line_comprehensive() {
    assert_eq!(split_line("", ','), vec![""]);
    assert_eq!(split_line("A,B,C", ','), vec!["A", "B", "C"]);
    assert_eq!(split_line("\"A,B\",C", ','), vec!["A,B", "C"]);
    assert_eq!(split_line("\"A\"\"B\",C", ','), vec!["A\"B", "C"]);
    assert_eq!(split_line("  \"A, B\"  ,  42  ", ','), vec!["A, B", "42"]);
    assert_eq!(split_line("\"A\tB\"\tC", '\t'), vec!["A\tB", "C"]);
    assert_eq!(split_line("A,B,", ','), vec!["A", "B", ""]);
    assert_eq!(split_line(",,", ','), vec!["", "", ""]);
    assert_eq!(split_line("\"unclosed,1,2", ','), vec!["unclosed,1,2"]);
}

#[test]
fn test_color32_image_to_png() {
    let image = egui::ColorImage::new([2, 2], vec![egui::Color32::RED; 4]);
    let png_bytes = color32_image_to_png(&image).expect("PNG encoding failed");
    assert!(!png_bytes.is_empty());
    assert_eq!(&png_bytes[1..4], b"PNG");
}

#[test]
fn test_export_custom_png_default() {
    let datasets = vec![
        (
            "Sine Wave".to_string(),
            (0..100)
                .map(|i| {
                    let x = i as f64 * 0.1;
                    [x, x.sin()]
                })
                .collect(),
        ),
        (
            "Cosine Wave".to_string(),
            (0..100)
                .map(|i| {
                    let x = i as f64 * 0.1;
                    [x, x.cos()]
                })
                .collect(),
        ),
    ];
    let options = ExportOptions {
        width: 800,
        height: 450,
        scale: 2.0,
        line_thickness: 3.0,
        ..Default::default()
    };
    let png_bytes = export_custom_png(&datasets, &options).expect("Offscreen export failed");
    assert!(!png_bytes.is_empty());
    assert_eq!(&png_bytes[1..4], b"PNG");
    let _ = std::fs::write("/tmp/high_res_plot.png", &png_bytes);
}

#[test]
fn test_export_custom_png_scaling() {
    let datasets = vec![("Data".to_string(), vec![[0.0, 0.0], [10.0, 10.0]])];
    let options = ExportOptions {
        width: 100,
        height: 100,
        scale: 2.0,
        aspect_ratio: AspectRatioOption::OneOne,
        ..Default::default()
    };
    let png_bytes = export_custom_png(&datasets, &options).expect("Export scaled failed");
    assert!(!png_bytes.is_empty());
    assert_eq!(&png_bytes[1..4], b"PNG");
}

#[test]
fn test_export_custom_png_transparent_bg() {
    let datasets = vec![("Points".to_string(), vec![[1.0, 2.0]])];
    let options = ExportOptions {
        width: 100,
        height: 100,
        background_opacity: 0.0,
        ..Default::default()
    };
    let png_bytes = export_custom_png(&datasets, &options).expect("Transparent bg export failed");
    assert!(!png_bytes.is_empty());
    assert_eq!(&png_bytes[1..4], b"PNG");
}

#[test]
fn test_export_custom_png_max_dimension_cap() {
    let datasets = vec![("Large".to_string(), vec![[0.0, 0.0]])];
    let options = ExportOptions {
        width: 5000,
        height: 5000,
        scale: 1.0,
        ..Default::default()
    };
    let result = export_custom_png(&datasets, &options);
    assert!(result.is_err());
    let err_msg = result.unwrap_err();
    assert!(err_msg.contains("exceed maximum limit"));
}

#[test]
fn test_export_custom_png_line_thickness() {
    let datasets = vec![("Thick Line".to_string(), vec![[0.0, 0.0], [1.0, 1.0]])];
    let options = ExportOptions {
        width: 200,
        height: 200,
        line_thickness: 5.0,
        ..Default::default()
    };
    let png_bytes = export_custom_png(&datasets, &options).expect("Thick line export failed");
    assert!(!png_bytes.is_empty());
    assert_eq!(&png_bytes[1..4], b"PNG");
}

#[test]
fn test_parse_csv_standard_export() {
    let content = "Dataset,X,Y\nSeries A,0.0,1.0\nSeries A,1.0,2.0\nSeries B,2.0,3.0\n";
    let datasets = parse_csv(content);
    assert_eq!(datasets.len(), 2);

    let series_a = datasets.iter().find(|d| d.name == "Series A").unwrap();
    assert_eq!(series_a.points, vec![[0.0, 1.0], [1.0, 2.0]]);

    let series_b = datasets.iter().find(|d| d.name == "Series B").unwrap();
    assert_eq!(series_b.points, vec![[2.0, 3.0]]);
}

#[test]
fn test_parse_csv_two_column_headerless() {
    let content = "0.0, 10.0\n1.0, 20.0\n2.0, 30.0\n";
    let datasets = parse_csv(content);
    assert_eq!(datasets.len(), 1);
    assert_eq!(datasets[0].name, "Imported Dataset");
    assert_eq!(
        datasets[0].points,
        vec![[0.0, 10.0], [1.0, 20.0], [2.0, 30.0]]
    );
}

#[test]
fn test_parse_csv_tab_separated() {
    let content = "Time\tTemperature\n0.0\t15.5\n1.0\t18.2\n2.0\t21.0\n";
    let datasets = parse_csv(content);
    assert_eq!(datasets.len(), 1);
    assert_eq!(datasets[0].name, "Temperature");
    assert_eq!(
        datasets[0].points,
        vec![[0.0, 15.5], [1.0, 18.2], [2.0, 21.0]]
    );
}

#[test]
fn test_parse_csv_missing_values() {
    let content = "X,Y\n0.0,1.0\n1.0,\ninvalid,data\n2.0,3.0\n,4.0\n3.0,5.0\n";
    let datasets = parse_csv(content);
    assert_eq!(datasets.len(), 1);
    assert_eq!(datasets[0].points, vec![[0.0, 1.0], [2.0, 3.0], [3.0, 5.0]]);
}

#[test]
fn test_parse_csv_corrupted_text() {
    let content = "Not a CSV file at all\nJust some random text\nWith no numbers anywhere\n";
    let datasets = parse_csv(content);
    assert!(datasets.is_empty());
}

#[test]
fn test_export_custom_svg_structure_and_escaping() {
    let datasets = vec![(
        "Dataset & \"Special <Name>\"".to_string(),
        vec![[0.0, 1.0], [1.0, 2.0], [2.0, 4.0]],
    )];
    let options = ExportOptions::default();
    let svg = export_custom_svg(&datasets, &options).expect("SVG export failed");

    assert!(svg.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"));
    assert!(svg.contains("<svg "));
    assert!(svg.contains("xmlns=\"http://www.w3.org/2000/svg\""));
    assert!(svg.contains("<rect "));
    assert!(svg.contains("<polyline points="));
    assert!(svg.contains("<circle cx="));

    // Verify XML character escaping in dataset name attribute
    assert!(svg.contains("data-name=\"Dataset &amp; &quot;Special &lt;Name&gt;&quot;\""));
}

#[test]
fn test_export_custom_svg_stroke_width_options() {
    let datasets = vec![("Test".to_string(), vec![[0.0, 0.0], [1.0, 1.0]])];
    let options = ExportOptions {
        line_thickness: 4.5,
        scale: 2.0,
        ..Default::default()
    };
    let svg = export_custom_svg(&datasets, &options).expect("SVG export failed");
    assert!(svg.contains("stroke-width=\"9.00\""));
}

#[test]
fn test_export_custom_svg_non_finite_splitting() {
    let datasets = vec![(
        "NonFinite".to_string(),
        vec![
            [0.0, 0.0],
            [1.0, 1.0],
            [f64::NAN, 2.0],
            [3.0, f64::INFINITY],
            [4.0, 4.0],
            [5.0, 5.0],
        ],
    )];
    let options = ExportOptions::default();
    let svg = export_custom_svg(&datasets, &options).expect("SVG export failed");
    assert!(svg.contains("<polyline points="));
    // Verify no NaN or inf leaked into SVG string
    assert!(!svg.contains("NaN"));
    assert!(!svg.contains("inf"));
}

#[test]
fn test_export_custom_svg_empty_and_zero_points() {
    let datasets: Vec<(String, Vec<[f64; 2]>)> = vec![
        ("Empty".to_string(), vec![]),
        ("ZeroPoints".to_string(), vec![]),
    ];
    let options = ExportOptions::default();
    let svg = export_custom_svg(&datasets, &options).expect("SVG empty plot failed");
    assert!(svg.contains("<svg "));
    assert!(svg.contains("<rect "));
    assert!(!svg.contains("<polyline"));
}
