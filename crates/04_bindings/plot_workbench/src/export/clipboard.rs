//! Native and WASM system clipboard read/write helpers for plot images and text.

use crate::csv_import::MAX_CSV_IMPORT_BYTES;

#[cfg(not(target_arch = "wasm32"))]
use crate::gif_stream::pack_color_image_rgba;

#[cfg(target_arch = "wasm32")]
use super::color32_image_to_png;

#[cfg(not(target_arch = "wasm32"))]
static NATIVE_CLIPBOARD: std::sync::Mutex<Option<arboard::Clipboard>> = std::sync::Mutex::new(None);

#[cfg(not(target_arch = "wasm32"))]
fn has_non_empty_display_vars(
    display: Option<&std::ffi::OsStr>,
    wayland: Option<&std::ffi::OsStr>,
) -> bool {
    display.is_some_and(|v| !v.is_empty()) || wayland.is_some_and(|v| !v.is_empty())
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn has_native_display_clipboard() -> bool {
    cfg!(any(target_os = "macos", target_os = "windows"))
        || has_non_empty_display_vars(
            std::env::var_os("DISPLAY").as_deref(),
            std::env::var_os("WAYLAND_DISPLAY").as_deref(),
        )
}

#[cfg(not(target_arch = "wasm32"))]
fn with_native_clipboard<F>(mut op: F) -> Result<(), crate::PlotWorkbenchError>
where
    F: FnMut(&mut arboard::Clipboard) -> Result<(), arboard::Error>,
{
    let max_attempts = if has_native_display_clipboard() { 3 } else { 1 };
    let mut slot = NATIVE_CLIPBOARD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut last_err = None;
    for attempt in 0..max_attempts {
        if slot.is_none() {
            match arboard::Clipboard::new() {
                Ok(cb) => *slot = Some(cb),
                Err(err) => {
                    last_err = Some(err.to_string());
                    if attempt + 1 < max_attempts {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    continue;
                }
            }
        }
        if let Some(clipboard) = slot.as_mut() {
            match op(clipboard) {
                Ok(()) => return Ok(()),
                Err(err) => {
                    last_err = Some(err.to_string());
                    *slot = None;
                    if attempt + 1 < max_attempts {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                }
            }
        }
    }
    Err(crate::PlotWorkbenchError::clipboard(
        last_err.unwrap_or_else(|| "Clipboard write failed".to_string()),
    ))
}

/// Copy an `egui::ColorImage` to the system clipboard.
pub fn copy_image_to_clipboard(image: &egui::ColorImage) -> Result<(), crate::PlotWorkbenchError> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let rgba = pack_color_image_rgba(image);
        let width = image.width();
        let height = image.height();
        with_native_clipboard(|clipboard| {
            let img_data = arboard::ImageData {
                width,
                height,
                bytes: std::borrow::Cow::Borrowed(&rgba),
            };
            clipboard.set_image(img_data)
        })
    }

    #[cfg(target_arch = "wasm32")]
    {
        copy_image_to_clipboard_with_callback(image, |_| {})
    }
}

/// Copy an `egui::ColorImage` to the system clipboard, invoking `on_complete` upon resolution.
pub fn copy_image_to_clipboard_with_callback<F>(
    image: &egui::ColorImage,
    on_complete: F,
) -> Result<(), crate::PlotWorkbenchError>
where
    F: FnOnce(Result<(), String>) + 'static,
{
    #[cfg(not(target_arch = "wasm32"))]
    {
        let res = copy_image_to_clipboard(image);
        on_complete(res.as_ref().copied().map_err(ToString::to_string));
        res
    }

    #[cfg(target_arch = "wasm32")]
    {
        copy_image_to_clipboard_wasm(image, on_complete)
    }
}

#[cfg(target_arch = "wasm32")]
fn browser_clipboard(fallback_hint: &str) -> Result<web_sys::Clipboard, crate::PlotWorkbenchError> {
    let window = web_sys::window().ok_or_else(|| {
        crate::PlotWorkbenchError::clipboard(format!(
            "Clipboard API unavailable (no window object). {fallback_hint}"
        ))
    })?;
    if !window.is_secure_context() {
        return Err(crate::PlotWorkbenchError::clipboard(format!(
            "Clipboard API unavailable in insecure context. {fallback_hint}"
        )));
    }
    let clipboard = window.navigator().clipboard();
    if clipboard.is_undefined() || clipboard.is_null() {
        return Err(crate::PlotWorkbenchError::clipboard(format!(
            "Clipboard API is not supported in this browser. {fallback_hint}"
        )));
    }
    Ok(clipboard)
}

#[cfg(target_arch = "wasm32")]
fn js_error_message(err: &wasm_bindgen::JsValue, fallback: &str) -> String {
    err.as_string()
        .or_else(|| {
            js_sys::Reflect::get(err, &wasm_bindgen::JsValue::from_str("message"))
                .ok()
                .and_then(|m| m.as_string())
        })
        .unwrap_or_else(|| fallback.to_string())
}

#[cfg(target_arch = "wasm32")]
fn build_png_clipboard_items(png_bytes: &[u8]) -> Result<js_sys::Array, crate::PlotWorkbenchError> {
    use web_sys::{Blob, BlobPropertyBag, ClipboardItem};

    let uint8_array = js_sys::Uint8Array::from(png_bytes);
    let array = js_sys::Array::new();
    array.push(&uint8_array);
    let blob_props = BlobPropertyBag::new();
    blob_props.set_type("image/png");
    let blob = Blob::new_with_u8_array_sequence_and_options(&array, &blob_props).map_err(|e| {
        crate::PlotWorkbenchError::clipboard(format!("Failed to create PNG blob: {e:?}"))
    })?;

    let item_record = js_sys::Object::new();
    js_sys::Reflect::set(
        &item_record,
        &wasm_bindgen::JsValue::from_str("image/png"),
        &blob,
    )
    .map_err(|e| {
        crate::PlotWorkbenchError::clipboard(format!("Failed to set ClipboardItem property: {e:?}"))
    })?;

    let clipboard_item = ClipboardItem::new_with_record_from_str_to_blob_promise(&item_record)
        .map_err(|e| {
            crate::PlotWorkbenchError::clipboard(format!("Failed to create ClipboardItem: {e:?}"))
        })?;

    let items = js_sys::Array::new();
    items.push(&clipboard_item);
    Ok(items)
}

#[cfg(target_arch = "wasm32")]
fn copy_image_to_clipboard_wasm<F>(
    image: &egui::ColorImage,
    on_complete: F,
) -> Result<(), crate::PlotWorkbenchError>
where
    F: FnOnce(Result<(), String>) + 'static,
{
    let clipboard = browser_clipboard("Please use direct file download (Save PNG).")?;
    let png_bytes = color32_image_to_png(image)
        .map_err(|e| crate::PlotWorkbenchError::clipboard(format!("PNG encoding failed: {e}")))?;
    let items = build_png_clipboard_items(&png_bytes)?;
    let promise = clipboard.write(&items);

    wasm_bindgen_futures::spawn_local(async move {
        let res = match wasm_bindgen_futures::JsFuture::from(promise).await {
            Ok(_) => Ok(()),
            Err(e) => {
                let err_msg = js_error_message(&e, "Unknown error writing to clipboard");
                Err(format!("Clipboard write failed: {err_msg}"))
            }
        };
        on_complete(res);
    });

    Ok(())
}

/// Copy UTF-8 text (such as serialized CSV or JSON datasets) to the system clipboard.
pub fn copy_text_to_clipboard(text: &str) -> Result<(), crate::PlotWorkbenchError> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        with_native_clipboard(|clipboard| clipboard.set_text(text.to_owned()))
    }

    #[cfg(target_arch = "wasm32")]
    {
        copy_text_to_clipboard_with_callback(text, |_| {})
    }
}

/// Copy UTF-8 text to the system clipboard, invoking `on_complete` upon resolution.
pub fn copy_text_to_clipboard_with_callback<F>(
    text: &str,
    on_complete: F,
) -> Result<(), crate::PlotWorkbenchError>
where
    F: FnOnce(Result<(), String>) + 'static,
{
    #[cfg(not(target_arch = "wasm32"))]
    {
        let res = copy_text_to_clipboard(text);
        on_complete(res.as_ref().copied().map_err(ToString::to_string));
        res
    }

    #[cfg(target_arch = "wasm32")]
    {
        copy_text_to_clipboard_wasm(text, on_complete)
    }
}

#[cfg(target_arch = "wasm32")]
fn copy_text_to_clipboard_wasm<F>(
    text: &str,
    on_complete: F,
) -> Result<(), crate::PlotWorkbenchError>
where
    F: FnOnce(Result<(), String>) + 'static,
{
    let clipboard = browser_clipboard("Please use direct file download (Export CSV).")?;
    let promise = clipboard.write_text(text);

    wasm_bindgen_futures::spawn_local(async move {
        let res = match wasm_bindgen_futures::JsFuture::from(promise).await {
            Ok(_) => Ok(()),
            Err(e) => {
                let err_msg = js_error_message(&e, "Unknown error writing text to clipboard");
                Err(format!(
                    "Clipboard write failed: {err_msg}. Please use direct file download (Export CSV)."
                ))
            }
        };
        on_complete(res);
    });

    Ok(())
}

#[cfg(test)]
std::thread_local! {
    static TEST_CLIPBOARD_READ_OVERRIDE: std::cell::RefCell<Option<String>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_test_clipboard_read_override(text: Option<String>) {
    TEST_CLIPBOARD_READ_OVERRIDE.with(|slot| *slot.borrow_mut() = text);
}

fn validate_clipboard_payload_size(text: String) -> Result<String, String> {
    if text.len() > MAX_CSV_IMPORT_BYTES {
        Err(format!(
            "Clipboard payload ({:.2} MiB) exceeds maximum allowed size of 2.0 MiB.",
            text.len() as f64 / (1024.0 * 1024.0)
        ))
    } else {
        Ok(text)
    }
}

/// Read UTF-8 text from the system clipboard, enforcing [`MAX_CSV_IMPORT_BYTES`] and invoking `on_complete`.
pub fn read_text_from_clipboard_with_callback<F>(
    on_complete: F,
) -> Result<(), crate::PlotWorkbenchError>
where
    F: FnOnce(Result<String, String>) + 'static,
{
    #[cfg(test)]
    if let Some(mock_text) = TEST_CLIPBOARD_READ_OVERRIDE.with(|slot| slot.borrow().clone()) {
        let checked = validate_clipboard_payload_size(mock_text);
        let outcome = checked
            .as_ref()
            .map(|_| ())
            .map_err(|e| crate::PlotWorkbenchError::clipboard(e.clone()));
        on_complete(checked);
        return outcome;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut out_text = String::new();
        let res = with_native_clipboard(|clipboard| {
            out_text = clipboard.get_text()?;
            Ok(())
        });
        let checked = match res {
            Ok(()) => validate_clipboard_payload_size(out_text),
            Err(err) => Err(format!("Clipboard read failed: {err}")),
        };
        let outcome = checked
            .as_ref()
            .map(|_| ())
            .map_err(|e| crate::PlotWorkbenchError::clipboard(e.clone()));
        on_complete(checked);
        outcome
    }

    #[cfg(target_arch = "wasm32")]
    {
        read_text_from_clipboard_wasm(on_complete)
    }
}

#[cfg(target_arch = "wasm32")]
fn read_text_from_clipboard_wasm<F>(on_complete: F) -> Result<(), crate::PlotWorkbenchError>
where
    F: FnOnce(Result<String, String>) + 'static,
{
    let clipboard = browser_clipboard("Please press Ctrl+V or use Import CSV.")?;
    let promise = clipboard.read_text();
    wasm_bindgen_futures::spawn_local(async move {
        let res = match wasm_bindgen_futures::JsFuture::from(promise).await {
            Ok(js_val) => match js_val.as_string() {
                Some(s) => validate_clipboard_payload_size(s),
                None => Err("Clipboard content did not decode as UTF-8 text.".to_string()),
            },
            Err(e) => {
                let reason = e
                    .as_string()
                    .unwrap_or_else(|| "Permission denied or clipboard unavailable".to_string());
                Err(format!(
                    "Clipboard read failed: {reason}. Press Ctrl+V or use Import CSV."
                ))
            }
        };
        on_complete(res);
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clipboard_read_override_and_size_limit() {
        set_test_clipboard_read_override(Some("x,y\n1,2\n".to_owned()));
        let captured = std::rc::Rc::new(std::cell::RefCell::new(None));
        let cap_clone = std::rc::Rc::clone(&captured);
        let res = read_text_from_clipboard_with_callback(move |r| {
            *cap_clone.borrow_mut() = Some(r);
        });
        assert!(res.is_ok());
        assert_eq!(
            captured.borrow().as_ref().and_then(|r| r.as_ref().ok()),
            Some(&"x,y\n1,2\n".to_owned())
        );

        let oversized = "a".repeat(MAX_CSV_IMPORT_BYTES + 1);
        set_test_clipboard_read_override(Some(oversized));
        let res_err = read_text_from_clipboard_with_callback(|_| {});
        assert!(res_err.is_err());
        set_test_clipboard_read_override(None);
    }
}

#[cfg(all(test, target_arch = "wasm32"))]
#[path = "clipboard_wasm_tests.rs"]
mod wasm_tests;
