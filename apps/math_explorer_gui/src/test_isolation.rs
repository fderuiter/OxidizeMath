#![cfg(test)]
#![cfg_attr(any(), verified(opt_out = "tests"))]

use std::cell::Cell;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

static TELEMETRY_REGISTRY_TEST_LOCK: RwLock<()> = RwLock::new(());
static PLOT_LIVE_ANNOUNCER_TEST_MUTEX: Mutex<()> = Mutex::new(());
static NEXT_TEMP_ARTIFACT_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static OWNS_TELEMETRY_REGISTRY_LOCK: Cell<bool> = const { Cell::new(false) };
}

/// Guard holding exclusive test access to `federated_registry::global_registry()`.
pub(crate) struct TelemetryRegistryTestGuard {
    _guard: RwLockWriteGuard<'static, ()>,
}

impl Drop for TelemetryRegistryTestGuard {
    fn drop(&mut self) {
        let _ = OWNS_TELEMETRY_REGISTRY_LOCK.try_with(|c| c.set(false));
    }
}

/// Resets thread-local GUI mock state (`TEST_ANNOUNCEMENTS`, `LIVE_REGION`,
/// `TEST_FORCE_MUTE_EPOCH`, `AUDIO_CONTROLLER`, and `url_state::browser` slots)
/// at test entry without acquiring any process-global lock.
pub(crate) fn reset_thread_local_gui_mocks() {
    crate::accessibility::clear_test_announcements();
    crate::audio::reset_audio_controller_for_test();
    crate::url_state::reset_browser_mocks_for_test();
}

/// Acquires the narrow lock strictly for tests that inspect or drain
/// `federated_registry::global_registry()`.
pub(crate) fn lock_telemetry_registry_test() -> TelemetryRegistryTestGuard {
    let guard = TELEMETRY_REGISTRY_TEST_LOCK
        .write()
        .unwrap_or_else(|e| e.into_inner());
    OWNS_TELEMETRY_REGISTRY_LOCK.with(|c| c.set(true));
    TelemetryRegistryTestGuard { _guard: guard }
}

/// Returns `true` when the calling thread holds [`lock_telemetry_registry_test`].
pub(crate) fn holds_telemetry_registry_lock() -> bool {
    OWNS_TELEMETRY_REGISTRY_LOCK
        .try_with(Cell::get)
        .unwrap_or(false)
}

/// Acquires a shared read guard for `poll_app_telemetry` when the calling thread
/// does not already hold the exclusive telemetry test write lock.
pub(crate) fn read_telemetry_registry_for_poll() -> Option<RwLockReadGuard<'static, ()>> {
    if holds_telemetry_registry_lock() {
        None
    } else {
        Some(
            TELEMETRY_REGISTRY_TEST_LOCK
                .read()
                .unwrap_or_else(|e| e.into_inner()),
        )
    }
}

/// Acquires the narrow lock strictly for tests that exercise the process-global
/// `egui_plot::PLOT_LIVE_ANNOUNCER` callback registration.
pub(crate) fn lock_plot_live_announcer_test() -> MutexGuard<'static, ()> {
    PLOT_LIVE_ANNOUNCER_TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Returns a unique per-test temporary file path inside `std::env::temp_dir()`
/// so parallel tests never overwrite shared `/tmp/...` artifact files.
pub(crate) fn unique_temp_artifact_path(filename: &str) -> PathBuf {
    let seq = NEXT_TEMP_ARTIFACT_ID.fetch_add(1, Ordering::Relaxed);
    #[cfg(not(target_arch = "wasm32"))]
    let pid = std::process::id();
    #[cfg(target_arch = "wasm32")]
    let pid = 0u32;
    let leaf = std::path::Path::new(filename)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    std::env::temp_dir().join(format!("oxidize_gui_{pid}_{seq}_{leaf}"))
}

/// Writes `data` to a unique per-test temporary artifact path, ignoring I/O errors.
pub(crate) fn write_temp_artifact(filename: &str, data: impl AsRef<[u8]>) {
    let _ = std::fs::write(unique_temp_artifact_path(filename), data);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reset_thread_local_gui_mocks_clears_state() {
        crate::accessibility::announce_status("stale status");
        crate::url_state::bump_self_sync_revision_floor(42);
        reset_thread_local_gui_mocks();
        assert!(crate::accessibility::all_announcements().is_empty());
        assert_eq!(crate::url_state::current_self_sync_revision(), 0);
        assert!(crate::url_state::take_last_copied_share_url().is_none());
        assert!(crate::url_state::last_replaced_browser_fragment().is_none());
    }

    #[test]
    fn test_unique_temp_artifact_paths_are_distinct() {
        let a = unique_temp_artifact_path("sample.png");
        let b = unique_temp_artifact_path("sample.png");
        assert_ne!(a, b);
    }

    #[test]
    fn test_scoped_locks_are_independently_acquirable() {
        let g1 = lock_telemetry_registry_test();
        drop(g1);
        let g2 = lock_plot_live_announcer_test();
        drop(g2);
    }
}
