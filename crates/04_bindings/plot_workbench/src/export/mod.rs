//! Cross-platform dataset and canvas snapshot export utilities.

mod clipboard;
mod image;

#[cfg(all(not(test), not(target_arch = "wasm32")))]
pub(crate) use clipboard::has_native_display_clipboard;
pub use clipboard::{
    copy_image_to_clipboard, copy_image_to_clipboard_with_callback, copy_text_to_clipboard,
    copy_text_to_clipboard_with_callback, read_text_from_clipboard_with_callback,
};

pub use image::{
    color32_image_to_png, color32_images_to_gif, compute_dataset_frames_bounds, export_custom_gif,
    export_custom_image, export_custom_image_with_bounds, export_custom_png, export_custom_svg,
    sample_progressive_frames,
};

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

pub use crate::gif_stream::{
    DEFAULT_GIF_SPEED, GifAnimationSummary, MAX_GIF_SPEED, MIN_GIF_SPEED, StreamingGifEncoder,
    clamp_gif_speed, color32_images_to_gif_with_speed, decode_gif_animation_summary,
    gif_frame_delay,
};

pub use egui_plot::export_types::ImportedDataset;
pub use oxidize_core::export::{escape_csv_field, escape_json_string};

/// Maximum resolution dimension (width or height) allowed for offscreen rendering.
pub const MAX_EXPORT_DIMENSION: u32 = 4096;

/// Default color palette used when drawing multiple datasets offscreen (`>= 6.0:1` on white).
pub const EXPORT_PALETTE: &[egui::Color32] = &[
    egui::Color32::from_rgb(13, 71, 161),  // Deep Blue
    egui::Color32::from_rgb(166, 68, 0),   // Burnt Orange
    egui::Color32::from_rgb(27, 110, 44),  // Forest Green
    egui::Color32::from_rgb(186, 26, 26),  // Crimson Red
    egui::Color32::from_rgb(112, 42, 172), // Deep Purple
    egui::Color32::from_rgb(128, 72, 52),  // Dark Brown
    egui::Color32::from_rgb(164, 34, 118), // Deep Magenta
    egui::Color32::from_rgb(82, 88, 98),   // Slate Gray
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

/// Export 3D dataset points to CSV and initiate download or file save dialog.
pub fn export_csv_3d(datasets: &[(String, Vec<[f64; 3]>)]) {
    let csv = format_csv_3d(datasets);
    save_file_dialog("export.csv", csv.as_bytes(), "CSV File", &["csv"]);
}

/// Export 3D dataset points to JSON and initiate download or file save dialog.
pub fn export_json_3d(datasets: &[(String, Vec<[f64; 3]>)]) {
    let json = format_json_3d(datasets);
    save_file_dialog("export.json", json.as_bytes(), "JSON File", &["json"]);
}

/// Export dataset points to CSV string and initiate download or file save dialog.
pub fn export_csv(datasets: &[(String, Vec<[f64; 2]>)]) {
    let csv = format_csv(datasets);
    save_file_dialog("export.csv", csv.as_bytes(), "CSV File", &["csv"]);
}

/// Export dataset points to JSON string and initiate download or file save dialog.
pub fn export_json(datasets: &[(String, Vec<[f64; 2]>)]) {
    let json = format_json(datasets);
    save_file_dialog("export.json", json.as_bytes(), "JSON File", &["json"]);
}

#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests {
    #[wasm_bindgen_test::wasm_bindgen_test]
    fn wasm_export_reexports_browser_repaint() {
        super::request_browser_repaint();
    }
}
