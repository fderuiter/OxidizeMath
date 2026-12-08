//! Native and WASM clipboard image/text helpers for [`crate::export`].

use crate::{csv_import::MAX_CSV_IMPORT_BYTES, gif_stream};

pub(super) fn color_image_to_rgba_bytes(image: &egui::ColorImage) -> Vec<u8> {
    gif_stream::pack_color_image_rgba(image)
}

#[cfg(not(target_arch = "wasm32"))]
static NATIVE_CLIPBOARD: std::sync::Mutex<Option<arboard::Clipboard>> = std::sync::Mutex::new(None);

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn has_non_empty_display_vars(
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
fn with_native_clipboard<F>(mut op: F) -> Result<(), String>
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
    Err(last_err.unwrap_or_else(|| "Clipboard write failed".to_string()))
}

/// Copy an `egui::ColorImage` to the system clipboard.
pub fn copy_image_to_clipboard(image: &egui::ColorImage) -> Result<(), String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let rgba = color_image_to_rgba_bytes(image);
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
) -> Result<(), String>
where
    F: FnOnce(Result<(), String>) + 'static,
{
    #[cfg(not(target_arch = "wasm32"))]
    {
        let res = copy_image_to_clipboard(image);
        on_complete(res.clone());
        res
    }

    #[cfg(target_arch = "wasm32")]
    {
        copy_image_to_clipboard_wasm(image, on_complete)
    }
}

#[cfg(target_arch = "wasm32")]
fn copy_image_to_clipboard_wasm<F>(image: &egui::ColorImage, on_complete: F) -> Result<(), String>
where
    F: FnOnce(Result<(), String>) + 'static,
{
    use web_sys::{Blob, BlobPropertyBag, ClipboardItem};

    let window = web_sys::window().ok_or_else(|| {
        "Clipboard API unavailable (no window object). Please use direct file download (Save PNG)."
            .to_string()
    })?;

    if !window.is_secure_context() {
        return Err(
            "Clipboard API unavailable in insecure context. Please use HTTPS or direct file download (Save PNG)."
                .to_string(),
        );
    }

    let navigator = window.navigator();
    let clipboard = navigator.clipboard();
    if clipboard.is_undefined() || clipboard.is_null() {
        return Err(
            "Clipboard API is not supported in this browser. Please use direct file download (Save PNG)."
                .to_string(),
        );
    }

    let png_bytes =
        crate::color32_image_to_png(image).map_err(|e| format!("PNG encoding failed: {e}"))?;

    let uint8_array = js_sys::Uint8Array::from(png_bytes.as_slice());
    let array = js_sys::Array::new();
    array.push(&uint8_array);
    let blob_props = BlobPropertyBag::new();
    blob_props.set_type("image/png");
    let blob = Blob::new_with_u8_array_sequence_and_options(&array, &blob_props)
        .map_err(|e| format!("Failed to create PNG blob: {e:?}"))?;

    let item_record = js_sys::Object::new();
    js_sys::Reflect::set(
        &item_record,
        &wasm_bindgen::JsValue::from_str("image/png"),
        &blob,
    )
    .map_err(|e| format!("Failed to set ClipboardItem property: {e:?}"))?;

    let clipboard_item = ClipboardItem::new_with_record_from_str_to_blob_promise(&item_record)
        .map_err(|e| format!("Failed to create ClipboardItem: {e:?}"))?;

    let items = js_sys::Array::new();
    items.push(&clipboard_item);

    let promise = clipboard.write(&items);

    wasm_bindgen_futures::spawn_local(async move {
        let res = match wasm_bindgen_futures::JsFuture::from(promise).await {
            Ok(_) => Ok(()),
            Err(e) => {
                let err_msg = e
                    .as_string()
                    .or_else(|| {
                        js_sys::Reflect::get(&e, &wasm_bindgen::JsValue::from_str("message"))
                            .ok()
                            .and_then(|m| m.as_string())
                    })
                    .unwrap_or_else(|| "Unknown error writing to clipboard".to_string());
                Err(format!("Clipboard write failed: {err_msg}"))
            }
        };
        on_complete(res);
    });

    Ok(())
}

/// Copy UTF-8 text (such as serialized CSV or JSON datasets) to the system clipboard.
pub fn copy_text_to_clipboard(text: &str) -> Result<(), String> {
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
pub fn copy_text_to_clipboard_with_callback<F>(text: &str, on_complete: F) -> Result<(), String>
where
    F: FnOnce(Result<(), String>) + 'static,
{
    #[cfg(not(target_arch = "wasm32"))]
    {
        let res = copy_text_to_clipboard(text);
        on_complete(res.clone());
        res
    }

    #[cfg(target_arch = "wasm32")]
    {
        copy_text_to_clipboard_wasm(text, on_complete)
    }
}

#[cfg(target_arch = "wasm32")]
fn copy_text_to_clipboard_wasm<F>(text: &str, on_complete: F) -> Result<(), String>
where
    F: FnOnce(Result<(), String>) + 'static,
{
    let window = web_sys::window().ok_or_else(|| {
        "Clipboard API unavailable (no window object). Please use direct file download (Export CSV)."
            .to_string()
    })?;

    if !window.is_secure_context() {
        return Err(
            "Clipboard API unavailable in insecure context. Please use HTTPS or direct file download (Export CSV)."
                .to_string(),
        );
    }

    let navigator = window.navigator();
    let clipboard = navigator.clipboard();
    if clipboard.is_undefined() || clipboard.is_null() {
        return Err(
            "Clipboard API is not supported in this browser. Please use direct file download (Export CSV)."
                .to_string(),
        );
    }

    let promise = clipboard.write_text(text);

    wasm_bindgen_futures::spawn_local(async move {
        let res = match wasm_bindgen_futures::JsFuture::from(promise).await {
            Ok(_) => Ok(()),
            Err(e) => {
                let err_msg = e
                    .as_string()
                    .or_else(|| {
                        js_sys::Reflect::get(&e, &wasm_bindgen::JsValue::from_str("message"))
                            .ok()
                            .and_then(|m| m.as_string())
                    })
                    .unwrap_or_else(|| "Unknown error writing text to clipboard".to_string());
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

/// Read UTF-8 text from the system clipboard, enforcing [`MAX_CSV_IMPORT_BYTES`] and invoking `on_complete`.
pub fn read_text_from_clipboard_with_callback<F>(on_complete: F) -> Result<(), String>
where
    F: FnOnce(Result<String, String>) + 'static,
{
    #[cfg(test)]
    if let Some(mock_text) = TEST_CLIPBOARD_READ_OVERRIDE.with(|slot| slot.borrow().clone()) {
        if mock_text.len() > MAX_CSV_IMPORT_BYTES {
            let err = format!(
                "Clipboard payload ({:.2} MiB) exceeds maximum allowed size of 2.0 MiB.",
                mock_text.len() as f64 / (1024.0 * 1024.0)
            );
            on_complete(Err(err.clone()));
            return Err(err);
        }
        on_complete(Ok(mock_text));
        return Ok(());
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut out_text = String::new();
        let res = with_native_clipboard(|clipboard| {
            out_text = clipboard.get_text()?;
            Ok(())
        });
        match res {
            Ok(()) if out_text.len() > MAX_CSV_IMPORT_BYTES => {
                let err = format!(
                    "Clipboard payload ({:.2} MiB) exceeds maximum allowed size of 2.0 MiB.",
                    out_text.len() as f64 / (1024.0 * 1024.0)
                );
                on_complete(Err(err.clone()));
                Err(err)
            }
            Ok(()) => {
                on_complete(Ok(out_text));
                Ok(())
            }
            Err(err) => {
                let msg = format!("Clipboard read failed: {err}");
                on_complete(Err(msg.clone()));
                Err(msg)
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    {
        read_text_from_clipboard_wasm(on_complete)
    }
}

#[cfg(target_arch = "wasm32")]
fn read_text_from_clipboard_wasm<F>(on_complete: F) -> Result<(), String>
where
    F: FnOnce(Result<String, String>) + 'static,
{
    let window = web_sys::window().ok_or_else(|| {
        "Clipboard API unavailable (no window object). Please press Ctrl+V or use Import CSV."
            .to_string()
    })?;
    if !window.is_secure_context() {
        return Err(
            "Clipboard API unavailable in insecure context. Please press Ctrl+V or use Import CSV."
                .to_string(),
        );
    }
    let clipboard = window.navigator().clipboard();
    if clipboard.is_undefined() || clipboard.is_null() {
        return Err(
            "Clipboard API is not supported in this browser. Please press Ctrl+V or use Import CSV."
                .to_string(),
        );
    }
    let promise = clipboard.read_text();
    wasm_bindgen_futures::spawn_local(async move {
        let res = match wasm_bindgen_futures::JsFuture::from(promise).await {
            Ok(js_val) => match js_val.as_string() {
                Some(s) if s.len() > MAX_CSV_IMPORT_BYTES => Err(format!(
                    "Clipboard payload ({:.2} MiB) exceeds maximum allowed size of 2.0 MiB.",
                    s.len() as f64 / (1024.0 * 1024.0)
                )),
                Some(s) => Ok(s),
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
