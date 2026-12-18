//! Cross-platform browser `Location` / `History` bindings and clipboard share-link helpers.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::codec::CANONICAL_WEB_BASE_URL;
use super::history_bridge::{
    has_share_query_params, normalize_hash_fragment, record_self_synced_fragment,
};
use eframe::egui;
#[cfg(not(any(test, feature = "test-support")))]
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(target_arch = "wasm32")]
const SELF_SYNC_STATE_FLAG: &str = "__oxidize_self_sync";
#[cfg(target_arch = "wasm32")]
const SELF_SYNC_FRAGMENT_KEY: &str = "fragment";
#[cfg(target_arch = "wasm32")]
const SELF_SYNC_TIMESTAMP_MS_KEY: &str = "synced_at_ms";
#[cfg(target_arch = "wasm32")]
const SELF_SYNC_REVISION_KEY: &str = "revision";

#[cfg(not(any(test, feature = "test-support")))]
static SELF_SYNC_REVISION: AtomicU64 = AtomicU64::new(0);

#[cfg(any(test, feature = "test-support"))]
std::thread_local! {
    static TEST_SELF_SYNC_REVISION: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Returns the latest monotonic self-sync revision recorded by this session.
#[must_use]
pub fn current_self_sync_revision() -> u64 {
    #[cfg(not(any(test, feature = "test-support")))]
    {
        SELF_SYNC_REVISION.load(Ordering::Relaxed)
    }
    #[cfg(any(test, feature = "test-support"))]
    {
        TEST_SELF_SYNC_REVISION.with(std::cell::Cell::get)
    }
}

/// Ensures the session self-sync revision counter is at least `floor` (e.g. after loading storage).
pub fn bump_self_sync_revision_floor(floor: u64) {
    #[cfg(not(any(test, feature = "test-support")))]
    {
        let _ = SELF_SYNC_REVISION.fetch_max(floor, Ordering::Relaxed);
    }
    #[cfg(any(test, feature = "test-support"))]
    {
        TEST_SELF_SYNC_REVISION.with(|c| c.set(c.get().max(floor)));
    }
}

/// Metadata recovered from `History.state` when the current URL was self-synced by this tab.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelfSyncHistoryMetadata {
    /// Monotonic self-sync revision written when `History.replaceState` updated the URL.
    pub revision: Option<u64>,
    /// Epoch milliseconds written when `History.replaceState` updated the URL.
    pub synced_at_ms: Option<i64>,
}

#[cfg(any(test, feature = "test-support"))]
std::thread_local! {
    static LAST_COPIED_SHARE_URL: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    static MOCK_WEB_BASE_URL: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    static LAST_REPLACED_BROWSER_FRAGMENT: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    static MOCK_SELF_SYNCED_STATE: std::cell::RefCell<Option<(String, SelfSyncHistoryMetadata)>> = const { std::cell::RefCell::new(None) };
    static MOCK_BROWSER_LOCATION: std::cell::RefCell<Option<(String, String)>> = const { std::cell::RefCell::new(None) };
}

/// Resets all thread-local browser URL/clipboard mocks, self-sync revision, and history bridge state for tests.
#[cfg(any(test, feature = "test-support"))]
pub fn reset_browser_mocks_for_test() {
    TEST_SELF_SYNC_REVISION.with(|c| c.set(0));
    LAST_COPIED_SHARE_URL.with(|slot| *slot.borrow_mut() = None);
    MOCK_WEB_BASE_URL.with(|slot| *slot.borrow_mut() = None);
    LAST_REPLACED_BROWSER_FRAGMENT.with(|slot| *slot.borrow_mut() = None);
    MOCK_SELF_SYNCED_STATE.with(|slot| *slot.borrow_mut() = None);
    MOCK_BROWSER_LOCATION.with(|slot| *slot.borrow_mut() = None);
    super::history_bridge::reset_history_bridge_for_test();
}

/// Returns and clears the most recently copied share URL in unit tests.
#[cfg(any(test, feature = "test-support"))]
#[must_use]
pub fn take_last_copied_share_url() -> Option<String> {
    LAST_COPIED_SHARE_URL.with(|slot| slot.borrow_mut().take())
}

/// Returns the most recent fragment written via [`replace_browser_url_fragment`] in tests.
#[cfg(any(test, feature = "test-support"))]
#[must_use]
pub fn last_replaced_browser_fragment() -> Option<String> {
    LAST_REPLACED_BROWSER_FRAGMENT.with(|slot| slot.borrow().clone())
}

/// Temporarily overrides [`read_browser_location_parts`] with `(hash, search)` in unit tests.
#[cfg(any(test, feature = "test-support"))]
pub fn with_mock_browser_location<R>(hash: &str, search: &str, f: impl FnOnce() -> R) -> R {
    MOCK_BROWSER_LOCATION
        .with(|slot| *slot.borrow_mut() = Some((hash.to_string(), search.to_string())));
    let out = f();
    MOCK_BROWSER_LOCATION.with(|slot| *slot.borrow_mut() = None);
    out
}

/// Temporarily simulates `History.state` self-sync metadata for `fragment` in native unit tests.
#[cfg(any(test, feature = "test-support"))]
pub fn with_mock_self_synced_fragment<R>(fragment: &str, f: impl FnOnce() -> R) -> R {
    with_mock_self_synced_metadata(fragment, None, None, f)
}

/// Temporarily simulates `History.state` self-sync metadata with explicit `(revision, synced_at_ms)`.
#[cfg(any(test, feature = "test-support"))]
pub fn with_mock_self_synced_metadata<R>(
    fragment: &str,
    revision: Option<u64>,
    synced_at_ms: Option<i64>,
    f: impl FnOnce() -> R,
) -> R {
    let norm = normalize_hash_fragment(fragment);
    let meta = SelfSyncHistoryMetadata {
        revision,
        synced_at_ms,
    };
    MOCK_SELF_SYNCED_STATE.with(|slot| *slot.borrow_mut() = Some((norm, meta)));
    let out = f();
    MOCK_SELF_SYNCED_STATE.with(|slot| *slot.borrow_mut() = None);
    out
}

/// Temporarily overrides the base URL origin used by [`build_share_url_from_fragment`] in tests.
#[cfg(any(test, feature = "test-support"))]
pub fn with_mock_web_base_url<R>(base_url: &str, f: impl FnOnce() -> R) -> R {
    MOCK_WEB_BASE_URL.with(|slot| *slot.borrow_mut() = Some(base_url.to_string()));
    let out = f();
    MOCK_WEB_BASE_URL.with(|slot| *slot.borrow_mut() = None);
    out
}

/// Reads `(location.hash, location.search)` from the active browser `Window` on `wasm32`,
/// returning `None` on native desktop builds.
#[must_use]
pub fn read_browser_location_parts() -> Option<(String, String)> {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(parts) = MOCK_BROWSER_LOCATION.with(|slot| slot.borrow().clone()) {
        return Some(parts);
    }
    #[cfg(target_arch = "wasm32")]
    {
        let window = web_sys::window()?;
        let location = window.location();
        let hash = location.hash().unwrap_or_default();
        let search = location.search().unwrap_or_default();
        Some((hash, search))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        None
    }
}

#[cfg(any(target_arch = "wasm32", test, feature = "test-support"))]
fn retain_non_share_query(search: &str) -> String {
    let raw = search.strip_prefix('?').unwrap_or(search).trim();
    if raw.is_empty() {
        return String::new();
    }
    let kept: Vec<&str> = raw
        .split('&')
        .filter(|pair| {
            !pair.is_empty() && {
                let key = pair.split_once('=').map_or(*pair, |(k, _)| k);
                !matches!(
                    key,
                    "ws" | "tab" | "tool" | "state" | "preset" | "challenge" | "step" | "pipe"
                )
            }
        })
        .collect();
    if kept.is_empty() {
        String::new()
    } else {
        format!("?{}", kept.join("&"))
    }
}

#[cfg(target_arch = "wasm32")]
fn build_self_sync_history_state(
    hash_part: &str,
    revision: u64,
    synced_at_ms: i64,
) -> wasm_bindgen::JsValue {
    let state_obj = js_sys::Object::new();
    let _ = js_sys::Reflect::set(
        &state_obj,
        &wasm_bindgen::JsValue::from_str(SELF_SYNC_STATE_FLAG),
        &wasm_bindgen::JsValue::from_str("1"),
    );
    let _ = js_sys::Reflect::set(
        &state_obj,
        &wasm_bindgen::JsValue::from_str(SELF_SYNC_FRAGMENT_KEY),
        &wasm_bindgen::JsValue::from_str(hash_part),
    );
    let _ = js_sys::Reflect::set(
        &state_obj,
        &wasm_bindgen::JsValue::from_str(SELF_SYNC_REVISION_KEY),
        &wasm_bindgen::JsValue::from_f64(revision as f64),
    );
    let _ = js_sys::Reflect::set(
        &state_obj,
        &wasm_bindgen::JsValue::from_str(SELF_SYNC_TIMESTAMP_MS_KEY),
        &wasm_bindgen::JsValue::from_f64(synced_at_ms as f64),
    );
    state_obj.into()
}

/// Updates the browser address bar in place via `History::replaceState` without pushing a history
/// entry, tagging `History.state` with self-sync metadata so reloads preserve `localStorage`.
pub fn replace_browser_url_fragment(fragment: &str) -> Result<(), crate::GuiError> {
    let hash_part = normalize_hash_fragment(fragment);
    record_self_synced_fragment(&hash_part);
    #[cfg(not(any(test, feature = "test-support")))]
    let revision = SELF_SYNC_REVISION.fetch_add(1, Ordering::Relaxed) + 1;
    #[cfg(any(test, feature = "test-support"))]
    let revision = TEST_SELF_SYNC_REVISION.with(|c| {
        let next = c.get().wrapping_add(1);
        c.set(next);
        next
    });

    #[cfg(any(test, feature = "test-support"))]
    LAST_REPLACED_BROWSER_FRAGMENT.with(|slot| *slot.borrow_mut() = Some(hash_part.clone()));

    #[cfg(target_arch = "wasm32")]
    {
        let window = web_sys::window().ok_or_else(|| "Browser window unavailable".to_string())?;
        let history = window
            .history()
            .map_err(|_| "Browser History API unavailable".to_string())?;
        let location = window.location();
        let pathname = location.pathname().unwrap_or_else(|_| "/".to_string());
        let search = location.search().unwrap_or_default();
        let clean_query = retain_non_share_query(&search);
        let next_url = format!("{pathname}{clean_query}{hash_part}");
        let synced_at_ms = js_sys::Date::now() as i64;
        let state_val = build_self_sync_history_state(&hash_part, revision, synced_at_ms);
        history
            .replace_state_with_url(&state_val, "", Some(&next_url))
            .map_err(|_| "History.replaceState failed".to_string())?;
    }
    #[cfg(not(target_arch = "wasm32"))]
    let _ = revision;
    Ok(())
}

/// Reads `History.state` self-sync metadata when `(hash, search)` was written by this tab's own
/// `History::replaceState` synchronization rather than an external user navigation.
#[must_use]
pub fn read_self_synced_history_metadata(
    hash: &str,
    search: &str,
) -> Option<SelfSyncHistoryMetadata> {
    if has_share_query_params(search) {
        return None;
    }
    let normalized = normalize_hash_fragment(hash);

    #[cfg(any(test, feature = "test-support"))]
    if let Some((mock_frag, meta)) = MOCK_SELF_SYNCED_STATE.with(|slot| slot.borrow().clone()) {
        return (mock_frag == normalized).then_some(meta);
    }

    #[cfg(target_arch = "wasm32")]
    {
        let window = web_sys::window()?;
        let history = window.history().ok()?;
        let state = history.state().ok()?;
        if state.is_null() || state.is_undefined() || !state.is_object() {
            return None;
        }
        let is_self = js_sys::Reflect::get(
            &state,
            &wasm_bindgen::JsValue::from_str(SELF_SYNC_STATE_FLAG),
        )
        .ok()
        .is_some_and(|v| v.as_bool() == Some(true) || v.as_string().as_deref() == Some("1"));
        if !is_self {
            return None;
        }
        let recorded = js_sys::Reflect::get(
            &state,
            &wasm_bindgen::JsValue::from_str(SELF_SYNC_FRAGMENT_KEY),
        )
        .ok()
        .and_then(|v| v.as_string());
        if recorded.as_deref() != Some(normalized.as_str()) {
            return None;
        }
        let revision = js_sys::Reflect::get(
            &state,
            &wasm_bindgen::JsValue::from_str(SELF_SYNC_REVISION_KEY),
        )
        .ok()
        .and_then(|v| v.as_f64())
        .filter(|n| n.is_finite() && *n >= 0.0)
        .map(|n| n as u64);
        let synced_at_ms = js_sys::Reflect::get(
            &state,
            &wasm_bindgen::JsValue::from_str(SELF_SYNC_TIMESTAMP_MS_KEY),
        )
        .ok()
        .and_then(|v| v.as_f64())
        .filter(|n| n.is_finite())
        .map(|n| n as i64);
        Some(SelfSyncHistoryMetadata {
            revision,
            synced_at_ms,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = normalized;
        None
    }
}

/// Returns `true` when `History.state` proves that `(hash, search)` was written by this tab's own
/// `History::replaceState` synchronization rather than an external user navigation.
#[cfg(any(test, feature = "test-support"))]
#[must_use]
pub fn is_browser_location_self_synced(hash: &str, search: &str) -> bool {
    read_self_synced_history_metadata(hash, search).is_some()
}

/// Resolves a full shareable web URL (`https://...#tab=...`) from a `#tab=...` fragment:
/// - In the browser (`wasm32`), uses `window.location.origin` + `pathname` (preserving non-share query params).
/// - On native desktop builds, uses [`CANONICAL_WEB_BASE_URL`] (`https://fderuiter.github.io/OxidizeMath/`).
#[must_use]
pub fn build_share_url_from_fragment(fragment: &str) -> String {
    let hash_part = if fragment.starts_with('#') || fragment.is_empty() {
        fragment
    } else {
        return format!("{}{}", base_share_origin(), format_args!("#{fragment}"));
    };
    format!("{}{hash_part}", base_share_origin())
}

fn base_share_origin() -> String {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(mock) = MOCK_WEB_BASE_URL.with(|slot| slot.borrow().clone()) {
        let (before_hash, _) = mock.split_once('#').unwrap_or((&mock, ""));
        let (path_part, query_part) = before_hash
            .split_once('?')
            .map_or((before_hash, ""), |(p, q)| (p, q));
        let clean_query = retain_non_share_query(query_part);
        return format!("{path_part}{clean_query}");
    }

    #[cfg(target_arch = "wasm32")]
    if let Some(window) = web_sys::window() {
        let loc = window.location();
        let origin = loc.origin().unwrap_or_default();
        let pathname = loc.pathname().unwrap_or_else(|_| "/".to_string());
        let search = loc.search().unwrap_or_default();
        if !origin.is_empty() && origin != "null" {
            let clean_query = retain_non_share_query(&search);
            return format!("{origin}{pathname}{clean_query}");
        }
    }

    CANONICAL_WEB_BASE_URL.to_string()
}

/// Copies `share_url` to the system/browser clipboard and invokes `on_result` exactly once.
pub fn copy_share_url_to_clipboard(
    ctx: &egui::Context,
    share_url: String,
    on_result: impl FnOnce(Result<(), String>) + 'static,
) {
    #[cfg(any(test, feature = "test-support"))]
    {
        LAST_COPIED_SHARE_URL.with(|slot| *slot.borrow_mut() = Some(share_url));
        on_result(Ok(()));
        ctx.request_repaint();
    }

    #[cfg(not(any(test, feature = "test-support")))]
    {
        let ctx_clone = ctx.clone();
        let cb_cell = std::rc::Rc::new(std::cell::RefCell::new(Some(on_result)));
        let cb_inner = std::rc::Rc::clone(&cb_cell);
        let sync_res =
            plot_workbench::export::copy_text_to_clipboard_with_callback(&share_url, move |res| {
                if let Some(cb) = cb_inner.borrow_mut().take() {
                    cb(res);
                }
                ctx_clone.request_repaint();
            });
        if let Err(err) = sync_res {
            if let Some(cb) = cb_cell.borrow_mut().take() {
                cb(Err(err.to_string()));
            }
            ctx.request_repaint();
        }
    }
}

#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test]
    fn wasm_url_browser_mock_reset_and_replace_succeed() {
        reset_browser_mocks_for_test();
        assert!(replace_browser_url_fragment("#tab=ode").is_ok());
    }
}
