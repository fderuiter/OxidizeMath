//! Cross-platform and WebAssembly browser file I/O helpers for downloads and text file imports.
//!
//! Centralizes MIME inference, download filename sanitization, UTF-8 BOM stripping,
//! hidden `<input type="file">` + `FileReader` browser pickers, `Blob` + `<a download>`
//! browser file downloads, and plot-scoped asynchronous CSV dataset import queues.

mod queue;
#[cfg(target_arch = "wasm32")]
mod wasm;

pub use self::queue::{
    drain_import_status, drain_imported_datasets, enqueue_csv_text_import,
    parse_immediate_csv_overlay, process_plot_csv_import,
};
#[cfg(target_arch = "wasm32")]
pub(crate) use self::wasm::import_browser_csv_file;
#[cfg(target_arch = "wasm32")]
pub use self::wasm::{
    PickerOutcome, download_browser_file, open_browser_file_picker, request_browser_repaint,
};
pub use oxidize_core::export::strip_utf8_bom;

/// Infers a standard IANA HTTP MIME media type from a target filename extension.
#[must_use]
pub fn infer_mime_type(filename: &str) -> &'static str {
    let lower = filename.trim().to_ascii_lowercase();
    if lower.ends_with(".json") || lower.ends_with(".mws") {
        "application/json"
    } else if lower.ends_with(".csv") {
        "text/csv"
    } else if lower.ends_with(".tsv") {
        "text/tab-separated-values"
    } else if lower.ends_with(".txt") || lower.ends_with(".frag") || lower.ends_with(".glsl") {
        "text/plain"
    } else if lower.ends_with(".tex") {
        "text/x-tex"
    } else if lower.ends_with(".rs") {
        "text/x-rust"
    } else if lower.ends_with(".py") {
        "text/x-python"
    } else if lower.ends_with(".svg") {
        "image/svg+xml"
    } else if lower.ends_with(".png") {
        "image/png"
    } else if lower.ends_with(".gif") {
        "image/gif"
    } else if lower.ends_with(".wgsl") {
        "text/wgsl"
    } else if lower.ends_with(".wav") {
        "audio/wav"
    } else if lower.ends_with(".stl") {
        "model/stl"
    } else if lower.ends_with(".ply") {
        "model/ply"
    } else if lower.ends_with(".obj") {
        "model/obj"
    } else {
        "application/octet-stream"
    }
}

fn clean_leaf_filename(raw: &str) -> Option<String> {
    let stripped: String = raw.chars().filter(|c| !c.is_control()).collect();
    let trimmed = stripped.trim().trim_matches(['/', '\\']);
    let leaf = trimmed.rsplit(['/', '\\']).next()?.trim();
    if leaf.is_empty() || leaf == "." || leaf == ".." || leaf.ends_with(':') {
        return None;
    }
    std::path::Path::new(leaf)
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "." && *s != "..")
        .map(ToOwned::to_owned)
}

/// Normalizes a candidate download filename to a safe, non-empty leaf name without path components.
#[must_use]
pub fn sanitize_download_filename(filename: &str, fallback: &str) -> String {
    clean_leaf_filename(filename)
        .or_else(|| clean_leaf_filename(fallback))
        .unwrap_or_else(|| "download.bin".to_string())
}

#[cfg(test)]
std::thread_local! {
    static TEST_IMPORT_DIALOG_TRIGGERS: std::cell::RefCell<Vec<egui::Id>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
pub(crate) fn take_test_import_triggers() -> Vec<egui::Id> {
    TEST_IMPORT_DIALOG_TRIGGERS.with(|triggers| std::mem::take(&mut *triggers.borrow_mut()))
}

/// Triggers a CSV/TSV file import dialog scoped to a specific target `plot_id`.
pub fn trigger_import_csv_for_plot(ctx: &egui::Context, plot_id: egui::Id) {
    #[cfg(test)]
    {
        #[cfg(not(target_arch = "wasm32"))]
        let _ = ctx;
        TEST_IMPORT_DIALOG_TRIGGERS.with(|triggers| triggers.borrow_mut().push(plot_id));
    }

    #[cfg(all(not(test), not(target_arch = "wasm32")))]
    {
        if std::env::var_os("CI").is_some()
            || std::env::var_os("RUST_TEST_THREADS").is_some()
            || std::env::var_os("NEXTEST").is_some()
            || std::thread::current().name().is_some_and(|n| n != "main")
        {
            return;
        }
        let ctx_clone = ctx.clone();
        std::thread::spawn(move || {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("CSV / TSV File", &["csv", "tsv", "txt"])
                .pick_file()
            {
                let name = sanitize_download_filename(&path.to_string_lossy(), "dataset.csv");
                let res = read_bounded_csv_path(&path, &name).map_err(|e| e.to_string());
                process_plot_csv_import(&ctx_clone, plot_id, res);
            }
        });
    }

    #[cfg(target_arch = "wasm32")]
    {
        let ctx_clone = ctx.clone();
        open_browser_file_picker(
            ".csv,.tsv,.txt,text/csv,text/tab-separated-values,text/plain",
            move |outcome| match outcome {
                Some(res) => {
                    process_plot_csv_import(&ctx_clone, plot_id, res);
                }
                None => {
                    ctx_clone.request_repaint();
                }
            },
        );
    }
}

/// Triggers a cross-platform file save dialog on desktop or immediate browser download on WebAssembly.
pub fn save_file_dialog(filename: &str, content: &[u8], _filter_name: &str, _filter_ext: &[&str]) {
    #[cfg(test)]
    {
        let _ = (filename, content, _filter_name, _filter_ext);
    }

    #[cfg(all(not(test), not(target_arch = "wasm32")))]
    {
        if std::env::var_os("CI").is_some()
            || std::env::var_os("RUST_TEST_THREADS").is_some()
            || std::env::var_os("NEXTEST").is_some()
            || std::thread::current().name().is_some_and(|n| n != "main")
        {
            return;
        }

        let safe_name = sanitize_download_filename(filename, "export.bin");
        let builder = rfd::FileDialog::new()
            .set_file_name(&safe_name)
            .add_filter(_filter_name, _filter_ext);
        if let Some(path) = builder.save_file() {
            let _ = std::fs::write(path, content);
        }
    }

    #[cfg(all(not(test), target_arch = "wasm32"))]
    {
        let _ = download_browser_file(filename, content);
    }
}

/// Reads a bounded CSV/TSV file from disk, rejecting files larger than `MAX_CSV_IMPORT_BYTES`.
///
/// # Errors
/// Returns [`crate::PlotWorkbenchError::Io`] if metadata inspection or reading fails, or
/// [`crate::PlotWorkbenchError::Validation`] if the file exceeds `MAX_CSV_IMPORT_BYTES`.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_bounded_csv_path(
    path: &std::path::Path,
    display_name: &str,
) -> Result<(String, String), crate::PlotWorkbenchError> {
    let meta = std::fs::metadata(path)
        .map_err(|e| crate::PlotWorkbenchError::io(format!("Failed to inspect CSV file: {e}")))?;
    if meta.len() > crate::csv_import::MAX_CSV_IMPORT_BYTES as u64 {
        return Err(crate::PlotWorkbenchError::validation(format!(
            "CSV file {display_name} ({:.2} MiB) exceeds maximum allowed size of 2.0 MiB.",
            meta.len() as f64 / (1024.0 * 1024.0)
        )));
    }
    std::fs::read_to_string(path)
        .map(|content| (display_name.to_owned(), content))
        .map_err(|e| crate::PlotWorkbenchError::io(format!("Failed to read CSV file: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trigger_import_and_sanitize_filename() {
        let ctx = egui::Context::default();
        let plot_id = egui::Id::unique("csv_import_test");
        let _ = take_test_import_triggers();
        trigger_import_csv_for_plot(&ctx, plot_id);
        assert_eq!(take_test_import_triggers(), vec![plot_id]);
        assert_eq!(
            sanitize_download_filename("../evil/plot.csv", "fallback.csv"),
            "plot.csv"
        );
        assert_eq!(
            sanitize_download_filename("..", "fallback.csv"),
            "fallback.csv"
        );
    }
}

#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests {
    use super::{
        PickerOutcome, drain_import_status, drain_imported_datasets, open_browser_file_picker,
        trigger_import_csv_for_plot,
    };
    use std::cell::RefCell;
    use std::rc::Rc;
    use wasm_bindgen::JsCast as _;
    use wasm_bindgen_test::wasm_bindgen_test;
    use web_sys::{Event, HtmlInputElement};

    #[wasm_bindgen_test]
    fn wasm_file_picker_cancel_and_trigger_import_cleanup() {
        let doc = web_sys::window()
            .expect("browser window must exist")
            .document()
            .expect("browser document must exist");
        let cancel_slot: Rc<RefCell<Option<PickerOutcome>>> = Rc::new(RefCell::new(None));
        let slot_for_cancel = Rc::clone(&cancel_slot);
        open_browser_file_picker(".tsv", move |outcome| {
            *slot_for_cancel.borrow_mut() = Some(outcome);
        });

        let cancel_input = doc
            .query_selector("input[type='file'][accept*='.tsv']")
            .expect("query_selector")
            .expect("hidden file input")
            .dyn_into::<HtmlInputElement>()
            .expect("HtmlInputElement");
        let cancel_evt = Event::new("cancel").expect("cancel event");
        cancel_input
            .dispatch_event(&cancel_evt)
            .expect("dispatch cancel event");

        assert_eq!(*cancel_slot.borrow(), Some(None));
        assert!(
            doc.query_selector("input[type='file'][accept='.tsv']")
                .expect("query_selector")
                .is_none()
        );

        let ctx = egui::Context::default();
        let plot_id = egui::Id::unique("wasm_browser_csv_import_plot");
        let _ = drain_imported_datasets(plot_id);
        let _ = drain_import_status(plot_id);
        trigger_import_csv_for_plot(&ctx, plot_id);
        if let Some(plot_input) = doc
            .query_selector("input[type='file'][accept*='text/csv']")
            .expect("query_selector")
            .and_then(|el| el.dyn_into::<HtmlInputElement>().ok())
        {
            let _ = plot_input.dispatch_event(&Event::new("cancel").expect("cancel event"));
        }
    }
}
