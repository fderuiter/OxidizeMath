#![cfg(any(test, feature = "test-support"))]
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
pub struct TelemetryRegistryTestGuard {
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
pub fn reset_thread_local_gui_mocks() {
    crate::accessibility::clear_test_announcements();
    crate::audio::reset_audio_controller_for_test();
    crate::url_state::reset_browser_mocks_for_test();
    egui_plot::clear_pending_callouts();
}

/// Acquires the narrow lock strictly for tests that inspect or drain
/// `federated_registry::global_registry()`.
pub fn lock_telemetry_registry_test() -> TelemetryRegistryTestGuard {
    let guard = TELEMETRY_REGISTRY_TEST_LOCK
        .write()
        .unwrap_or_else(|e| e.into_inner());
    OWNS_TELEMETRY_REGISTRY_LOCK.with(|c| c.set(true));
    TelemetryRegistryTestGuard { _guard: guard }
}

/// Returns `true` when the calling thread holds [`lock_telemetry_registry_test`].
#[oxidizemath::verified_engine::verified]
pub fn holds_telemetry_registry_lock() -> bool {
    OWNS_TELEMETRY_REGISTRY_LOCK
        .try_with(Cell::get)
        .unwrap_or(false)
}

/// Acquires a shared read guard for `poll_app_telemetry` when the calling thread
/// does not already hold the exclusive telemetry test write lock.
#[oxidizemath::verified_engine::verified]
pub fn read_telemetry_registry_for_poll() -> Option<RwLockReadGuard<'static, ()>> {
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
#[oxidizemath::verified_engine::verified]
pub fn lock_plot_live_announcer_test() -> MutexGuard<'static, ()> {
    PLOT_LIVE_ANNOUNCER_TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Returns a unique per-test temporary file path inside `std::env::temp_dir()`
/// so parallel tests never overwrite shared `/tmp/...` artifact files.
#[oxidizemath::verified_engine::verified]
pub fn unique_temp_artifact_path(filename: &str) -> PathBuf {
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
#[oxidizemath::verified_engine::verified]
pub fn write_temp_artifact(filename: &str, data: impl AsRef<[u8]>) {
    let _ = std::fs::write(unique_temp_artifact_path(filename), data);
}

/// Recursively extracts all rendered text strings from an `egui` shape slice.
pub fn collect_shape_texts(shapes: &[eframe::egui::epaint::Shape], out: &mut Vec<String>) {
    for shape in shapes {
        match shape {
            eframe::egui::epaint::Shape::Text(text_shape) => {
                out.push(text_shape.galley.text().to_string());
            }
            eframe::egui::epaint::Shape::Vec(nested) => collect_shape_texts(nested, out),
            _ => {}
        }
    }
}

/// Decodes an 8-bit RGBA PNG byte buffer into `[r, g, b, a]` pixels for visual export tests.
#[oxidizemath::verified_engine::verified]
pub fn decode_rgba_pixels(png_bytes: &[u8]) -> Result<Vec<[u8; 4]>, crate::GuiError> {
    let mut reader = png::Decoder::new(std::io::Cursor::new(png_bytes))
        .read_info()
        .map_err(|e| crate::GuiError::codec(format!("Failed to parse PNG header: {e}")))?;
    let buf_len = reader
        .output_buffer_size()
        .ok_or_else(|| crate::GuiError::codec("PNG buffer size overflow"))?;
    let mut buf = vec![0_u8; buf_len];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| crate::GuiError::codec(format!("Failed to decode PNG frame: {e}")))?;
    if info.color_type != png::ColorType::Rgba || info.bit_depth != png::BitDepth::Eight {
        return Err(crate::GuiError::codec(format!(
            "Expected 8-bit RGBA PNG, got {:?} {:?}",
            info.color_type, info.bit_depth
        )));
    }
    let (pixels, rem) = buf[..info.buffer_size()].as_chunks::<4>();
    if !rem.is_empty() {
        return Err(crate::GuiError::codec("Misaligned RGBA pixel buffer"));
    }
    Ok(pixels.to_vec())
}

/// Counts `(open_boundary_edges, non_manifold_edges)` across all triangle half-edges of `mesh`.
#[oxidizemath::verified_engine::verified]
pub fn count_open_and_nonmanifold_edges(mesh: &oxidizemath::mesh::Mesh) -> (usize, usize) {
    let mut directed: std::collections::HashMap<(usize, usize), usize> =
        std::collections::HashMap::new();
    let mut undirected: std::collections::HashMap<(usize, usize), usize> =
        std::collections::HashMap::new();
    for &[i0, i1, i2] in mesh.indices.as_chunks::<3>().0 {
        for &(a, b) in &[(i0, i1), (i1, i2), (i2, i0)] {
            *directed.entry((a, b)).or_insert(0) += 1;
            let key = if a <= b { (a, b) } else { (b, a) };
            *undirected.entry(key).or_insert(0) += 1;
        }
    }
    let mut open_edges = 0_usize;
    let mut non_manifold = 0_usize;
    for (&(u, v), &total) in &undirected {
        let fwd = directed.get(&(u, v)).copied().unwrap_or(0);
        let rev = directed.get(&(v, u)).copied().unwrap_or(0);
        if total == 1 {
            open_edges += 1;
        } else if total != 2 || fwd != 1 || rev != 1 {
            non_manifold += 1;
        }
    }
    (open_edges, non_manifold)
}

/// Computes the signed volume (`> 0` for outward-wound closed manifolds) of `mesh`.
#[oxidizemath::verified_engine::verified]
pub fn signed_volume(mesh: &oxidizemath::mesh::Mesh) -> f64 {
    let mut sum = 0.0_f64;
    for &[i0, i1, i2] in mesh.indices.as_chunks::<3>().0 {
        let (a, b, c) = (mesh.vertices[i0], mesh.vertices[i1], mesh.vertices[i2]);
        let (ax, ay, az) = (a.x as f64, a.y as f64, a.z as f64);
        let (bx, by, bz) = (b.x as f64, b.y as f64, b.z as f64);
        let (cx, cy, cz) = (c.x as f64, c.y as f64, c.z as f64);
        sum += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
    }
    sum / 6.0
}

/// Fallibly computes the Hann-windowed mono FFT magnitude spectrum from interleaved stereo PCM samples.
#[cfg(any(test, feature = "test-support"))]
#[oxidizemath::verified_engine::verified]
pub fn try_compute_mono_fft_magnitudes(
    interleaved_stereo: &[f32],
    fft_len: usize,
) -> Result<Vec<f32>, crate::GuiError> {
    use oxidizemath::engine_spectral::{fft_1d_workspace_bytes, try_fft_1d_inplace};
    use oxidizemath::math_memory::OwnedByteArena;
    use oxidizemath::math_scalars::Complex;
    let mut buf: Vec<Complex<f32>> = (0..fft_len)
        .map(|i| {
            let l = interleaved_stereo.get(i * 2).copied().unwrap_or(0.0);
            let r = interleaved_stereo.get(i * 2 + 1).copied().unwrap_or(0.0);
            let hann = 0.5 * (1.0 - (std::f32::consts::TAU * (i as f32) / (fft_len as f32)).cos());
            Complex::new(0.5 * (l + r) * hann, 0.0)
        })
        .collect();
    let ws_bytes = fft_1d_workspace_bytes::<f32>(buf.len()).saturating_add(64);
    let mut arena = OwnedByteArena::try_with_capacity(ws_bytes)
        .map_err(|e| crate::GuiError::message(format!("audio test arena: {e}")))?;
    try_fft_1d_inplace(&mut buf, &mut arena)
        .map_err(|e| crate::GuiError::message(format!("audio test FFT: {e}")))?;
    Ok(buf[..fft_len / 2].iter().map(|c| c.norm()).collect())
}

/// Computes the Hann-windowed mono FFT magnitude spectrum from interleaved stereo PCM samples.
#[cfg(any(test, feature = "test-support"))]
#[oxidizemath::verified_engine::verified]
pub fn compute_mono_fft_magnitudes(interleaved_stereo: &[f32], fft_len: usize) -> Vec<f32> {
    try_compute_mono_fft_magnitudes(interleaved_stereo, fft_len).expect("audio test FFT")
}

/// Returns the peak magnitude near `target_hz` within `±radius_bins` FFT bins.
#[cfg(any(test, feature = "test-support"))]
#[oxidizemath::verified_engine::verified]
pub fn peak_magnitude_around(
    mags: &[f32],
    sample_rate: u32,
    fft_len: usize,
    target_hz: f32,
) -> f32 {
    let bin = ((target_hz * (fft_len as f32)) / (sample_rate as f32)).round() as isize;
    let lo = (bin - 2).max(1) as usize;
    let hi = ((bin + 2) as usize).min(mags.len().saturating_sub(1));
    mags[lo..=hi].iter().copied().fold(0.0_f32, f32::max)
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
