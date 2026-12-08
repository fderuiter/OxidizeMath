//! Cross-platform dataset and canvas snapshot export utilities.

#[path = "export_clipboard.rs"]
mod clipboard;
#[path = "export_image.rs"]
mod image;

pub use crate::gif_stream::{
    DEFAULT_GIF_SPEED, GifAnimationSummary, MAX_GIF_SPEED, MIN_GIF_SPEED, StreamingGifEncoder,
    clamp_gif_speed, color32_images_to_gif_with_speed, decode_gif_animation_summary,
    gif_frame_delay,
};

/// Maximum resolution dimension (width or height) allowed for offscreen rendering.
pub const MAX_EXPORT_DIMENSION: u32 = 4096;

/// Default color palette used when drawing multiple datasets offscreen.
pub const EXPORT_PALETTE: &[egui::Color32] = &[
    egui::Color32::from_rgb(31, 119, 180),  // Blue
    egui::Color32::from_rgb(255, 127, 14),  // Orange
    egui::Color32::from_rgb(44, 160, 44),   // Green
    egui::Color32::from_rgb(214, 39, 40),   // Red
    egui::Color32::from_rgb(148, 103, 189), // Purple
    egui::Color32::from_rgb(140, 86, 75),   // Brown
    egui::Color32::from_rgb(227, 119, 194), // Pink
    egui::Color32::from_rgb(127, 127, 127), // Gray
];

/// Named dataset slice of 2D plot points.
pub type ExportDataset = (String, Vec<[f64; 2]>);

/// Frame snapshot containing multiple named plot datasets.
pub type DatasetFrame = Vec<ExportDataset>;

/// Preset choices for export canvas aspect ratio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum AspectRatioOption {
    /// Use user-specified width and height directly.
    Free,
    /// Standard 16:9 widescreen ratio.
    SixteenNine,
    /// Standard 4:3 ratio.
    FourThree,
    /// Square 1:1 ratio.
    OneOne,
}

impl AspectRatioOption {
    /// Return the numeric width-to-height aspect ratio, if fixed.
    pub fn ratio(&self) -> Option<f32> {
        match self {
            Self::Free => None,
            Self::SixteenNine => Some(16.0 / 9.0),
            Self::FourThree => Some(4.0 / 3.0),
            Self::OneOne => Some(1.0),
        }
    }
}

/// Options controlling high-resolution plot PNG export rendering.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct ExportOptions {
    /// Base output image width in pixels.
    pub width: u32,
    /// Base output image height in pixels.
    pub height: u32,
    /// Resolution multiplier scale factor (1.0, 2.0, 4.0, etc.).
    pub scale: f32,
    /// Thickness of rendered dataset plot lines in pixels.
    pub line_thickness: f32,
    /// Background opacity from 0.0 (transparent) to 1.0 (opaque).
    pub background_opacity: f32,
    /// Background color of the rendered plot image.
    pub background_color: egui::Color32,
    /// Target aspect ratio option.
    pub aspect_ratio: AspectRatioOption,
    /// Project X coordinates in base-10 logarithmic space.
    #[cfg_attr(feature = "serde", serde(default))]
    pub log_x: bool,
    /// Project Y coordinates in base-10 logarithmic space.
    #[cfg_attr(feature = "serde", serde(default))]
    pub log_y: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            scale: 1.0,
            line_thickness: 2.0,
            background_opacity: 1.0,
            background_color: egui::Color32::from_rgb(18, 18, 18),
            aspect_ratio: AspectRatioOption::SixteenNine,
            log_x: false,
            log_y: false,
        }
    }
}

pub use egui_plot::ImportedDataset;

pub use crate::csv_import::{
    CsvImportError, CsvImportOutcome, MAX_CSV_IMPORT_BYTES, MAX_CSV_IMPORT_ROWS,
    MAX_CSV_IMPORT_SERIES, parse_csv, parse_csv_bounded, split_line, unescape_formula_label,
};

pub use crate::file_io::{
    drain_import_status, drain_imported_datasets, infer_mime_type, sanitize_download_filename,
    save_file_dialog, strip_utf8_bom, trigger_import_csv_for_plot,
};

#[cfg(target_arch = "wasm32")]
pub use crate::file_io::{
    PickerOutcome, download_browser_file, open_browser_file_picker, request_browser_repaint,
};

/// Helper function to sanitize a CSV field value under RFC 4180 and mitigate formula injection (CWE-1236).
///
/// Prefixes formula trigger characters (`=`, `+`, `-`, `@`, `\t`, `\r`) with a single quote,
/// and wraps fields containing commas, double quotes, formula characters, or line breaks in RFC 4180 double quotes.
pub fn escape_csv_field(field: &str) -> String {
    let starts_with_formula = field.starts_with(['=', '+', '-', '@', '\t', '\r'])
        || (field.starts_with(char::is_whitespace)
            && field.trim_start().starts_with(['=', '+', '-', '@']));
    let has_formula_char = field.contains(['=', '+', '-', '@']);

    let content = if starts_with_formula {
        format!("'{field}")
    } else {
        field.to_string()
    };

    let needs_quotes = starts_with_formula
        || has_formula_char
        || field.contains(',')
        || field.contains('"')
        || field.contains('\n')
        || field.contains('\r');

    if needs_quotes {
        let escaped = content.replace('"', "\"\"");
        format!("\"{escaped}\"")
    } else {
        content
    }
}

/// Helper function to escape special JSON characters under RFC 8259.
pub fn escape_json_string(input: &str) -> String {
    let mut escaped = String::with_capacity(input.len());
    for c in input.chars() {
        match c {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            '\x08' => escaped.push_str("\\b"),
            '\x0C' => escaped.push_str("\\f"),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(escaped, "\\u{:04x}", c as u32);
            }
            c => escaped.push(c),
        }
    }
    escaped
}

/// Format dataset points to CSV string.
pub fn format_csv(datasets: &[(String, Vec<[f64; 2]>)]) -> String {
    let mut csv = String::from("Dataset,X,Y\n");
    for (name, pts) in datasets {
        let escaped_name = escape_csv_field(name);
        for p in pts {
            csv.push_str(&format!("{escaped_name},{},{}\n", p[0], p[1]));
        }
    }
    csv
}

/// Format dataset points to JSON string.
pub fn format_json(datasets: &[(String, Vec<[f64; 2]>)]) -> String {
    let mut json = String::from("[\n");
    let mut first = true;
    for (name, pts) in datasets {
        let escaped_name = escape_json_string(name);
        for p in pts {
            if !first {
                json.push_str(",\n");
            }
            first = false;
            json.push_str(&format!(
                "  {{\"dataset\": \"{}\", \"x\": {}, \"y\": {}}}",
                escaped_name, p[0], p[1]
            ));
        }
    }
    json.push_str("\n]");
    json
}

/// Format 3D dataset world points `(X, Y, Z)` to CSV string.
pub fn format_csv_3d(datasets: &[(String, Vec<[f64; 3]>)]) -> String {
    let mut csv = String::from("Dataset,X,Y,Z\n");
    for (name, pts) in datasets {
        let escaped_name = escape_csv_field(name);
        for p in pts {
            csv.push_str(&format!("{escaped_name},{},{},{}\n", p[0], p[1], p[2]));
        }
    }
    csv
}

/// Format 3D dataset world points `(x, y, z)` to JSON string.
pub fn format_json_3d(datasets: &[(String, Vec<[f64; 3]>)]) -> String {
    let mut json = String::from("[\n");
    let mut first = true;
    for (name, pts) in datasets {
        let escaped_name = escape_json_string(name);
        for p in pts {
            if !first {
                json.push_str(",\n");
            }
            first = false;
            json.push_str(&format!(
                "  {{\"dataset\": \"{}\", \"x\": {}, \"y\": {}, \"z\": {}}}",
                escaped_name, p[0], p[1], p[2]
            ));
        }
    }
    json.push_str("\n]");
    json
}

fn export_csv_3d_filename(datasets: &[(String, Vec<[f64; 3]>)], filename: &str) {
    let csv = format_csv_3d(datasets);
    save_file_dialog(filename, csv.as_bytes(), "CSV File", &["csv"]);
}

/// Export 3D dataset points to CSV and initiate download or file save dialog.
pub fn export_csv_3d(datasets: &[(String, Vec<[f64; 3]>)]) {
    export_csv_3d_filename(datasets, "export.csv");
}

fn export_json_3d_filename(datasets: &[(String, Vec<[f64; 3]>)], filename: &str) {
    let json = format_json_3d(datasets);
    save_file_dialog(filename, json.as_bytes(), "JSON File", &["json"]);
}

/// Export 3D dataset points to JSON and initiate download or file save dialog.
pub fn export_json_3d(datasets: &[(String, Vec<[f64; 3]>)]) {
    export_json_3d_filename(datasets, "export.json");
}

fn export_csv_filename(datasets: &[(String, Vec<[f64; 2]>)], filename: &str) {
    let csv = format_csv(datasets);
    save_file_dialog(filename, csv.as_bytes(), "CSV File", &["csv"]);
}

/// Export dataset points to CSV string and initiate download or file save dialog.
pub fn export_csv(datasets: &[(String, Vec<[f64; 2]>)]) {
    export_csv_filename(datasets, "export.csv");
}

fn export_json_filename(datasets: &[(String, Vec<[f64; 2]>)], filename: &str) {
    let json = format_json(datasets);
    save_file_dialog(filename, json.as_bytes(), "JSON File", &["json"]);
}

/// Export dataset points to JSON string and initiate download or file save dialog.
pub fn export_json(datasets: &[(String, Vec<[f64; 2]>)]) {
    export_json_filename(datasets, "export.json");
}

#[cfg(all(not(target_arch = "wasm32"), not(test)))]
pub(crate) use clipboard::has_native_display_clipboard;
#[cfg(test)]
pub(crate) use clipboard::set_test_clipboard_read_override;
pub use clipboard::{
    copy_image_to_clipboard, copy_image_to_clipboard_with_callback, copy_text_to_clipboard,
    copy_text_to_clipboard_with_callback, read_text_from_clipboard_with_callback,
};
pub use image::{
    color32_image_to_png, color32_images_to_gif, compute_dataset_frames_bounds, export_custom_gif,
    export_custom_image, export_custom_image_with_bounds, export_custom_png, export_custom_svg,
    sample_progressive_frames,
};

#[cfg(test)]
#[path = "export_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "export_clipboard_tests.rs"]
mod clipboard_tests;

#[cfg(all(test, target_arch = "wasm32"))]
#[path = "export_wasm_tests.rs"]
mod wasm_tests;
