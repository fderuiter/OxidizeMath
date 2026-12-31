//! `window.localStorage` backend implementing [`eframe::Storage`] for the custom WASM runner.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
/// Browser `localStorage` adapter implementing [`eframe::Storage`].
#[derive(Default)]
pub(crate) struct WebLocalStorage;

impl WebLocalStorage {
    fn browser_storage() -> Option<web_sys::Storage> {
        web_sys::window()?.local_storage().ok().flatten()
    }
}

impl eframe::Storage for WebLocalStorage {
    fn get_string(&self, key: &str) -> Option<String> {
        Self::browser_storage()?.get_item(key).ok().flatten()
    }

    fn set_string(&mut self, key: &str, value: String) {
        if let Some(storage) = Self::browser_storage() {
            let _ = storage.set_item(key, &value);
        }
    }

    fn remove_string(&mut self, key: &str) {
        if let Some(storage) = Self::browser_storage() {
            let _ = storage.remove_item(key);
        }
    }

    fn flush(&mut self) {}
}
