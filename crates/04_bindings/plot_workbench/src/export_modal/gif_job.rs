//! Non-blocking standalone animated GIF export job tracking for [`super::ExportModalState`].

#[cfg(target_arch = "wasm32")]
use std::collections::VecDeque;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use crate::export::{
    DatasetFrame, ExportOptions, StreamingGifEncoder, compute_dataset_frames_bounds,
    export_custom_image_with_bounds, save_file_dialog,
};
use crate::export_primitives::bounds::resolve_canvas_dimensions;

#[cfg(not(target_arch = "wasm32"))]
enum ModalGifEvent {
    Progress { completed: usize, total: usize },
    Finished(Result<Vec<u8>, String>),
}

#[cfg(not(target_arch = "wasm32"))]
struct NativeModalGifJob {
    rx: mpsc::Receiver<ModalGifEvent>,
    cancel: Arc<AtomicBool>,
    completed: usize,
    total: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for NativeModalGifJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

#[cfg(target_arch = "wasm32")]
struct WasmModalGifJob {
    frames: VecDeque<DatasetFrame>,
    custom_bounds: Option<[f64; 4]>,
    options: ExportOptions,
    encoder: Option<StreamingGifEncoder>,
    completed: usize,
    total: usize,
}

enum ModalGifJobInner {
    #[cfg(not(target_arch = "wasm32"))]
    Native(NativeModalGifJob),
    #[cfg(target_arch = "wasm32")]
    Wasm(WasmModalGifJob),
}

/// Shared handle tracking an in-flight standalone GIF export job inside [`super::ExportModalState`].
///
/// Cloning shares the underlying job state across `egui` frame snapshots, while `serde`
/// skips transient background job handles cleanly.
#[derive(Clone, Default)]
pub struct ModalGifJobHandle {
    inner: Option<Arc<Mutex<ModalGifJobInner>>>,
}

impl std::fmt::Debug for ModalGifJobHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModalGifJobHandle")
            .field("active", &self.is_active())
            .field("progress", &self.progress())
            .finish()
    }
}

impl PartialEq for ModalGifJobHandle {
    fn eq(&self, other: &Self) -> bool {
        match (&self.inner, &other.inner) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl ModalGifJobHandle {
    /// Return `true` while a standalone GIF export job is actively encoding frames.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.inner.is_some()
    }

    /// Return `(completed_frames, total_frames)` when a standalone GIF export is active.
    #[must_use]
    pub fn progress(&self) -> Option<(usize, usize)> {
        let arc = self.inner.as_ref()?;
        let guard = arc.lock().unwrap_or_else(|p| p.into_inner());
        match &*guard {
            #[cfg(not(target_arch = "wasm32"))]
            ModalGifJobInner::Native(job) => Some((job.completed, job.total)),
            #[cfg(target_arch = "wasm32")]
            ModalGifJobInner::Wasm(job) => Some((job.completed, job.total)),
        }
    }

    /// Abort any active standalone GIF export job and release buffered inputs immediately.
    pub fn cancel(&mut self) -> bool {
        let Some(arc) = self.inner.take() else {
            return false;
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let guard = arc.lock().unwrap_or_else(|p| p.into_inner());
            let ModalGifJobInner::Native(job) = &*guard;
            job.cancel.store(true, Ordering::Relaxed);
        }
        #[cfg(target_arch = "wasm32")]
        let _ = arc;
        true
    }

    pub(crate) fn start(
        &mut self,
        ctx: &egui::Context,
        frames: Vec<DatasetFrame>,
        options: &ExportOptions,
        fps: u32,
        status_message: &mut Option<String>,
    ) {
        if self.is_active() {
            return;
        }
        if let Err(err) = validate_standalone_gif_inputs(&frames, options) {
            let msg = format!("GIF export failed: {err}");
            crate::a11y::emit_plot_live_message(ctx, msg.clone(), true);
            *status_message = Some(msg);
            return;
        }
        let total = frames.len();
        let bounds = compute_dataset_frames_bounds(&frames, options);
        match build_job_inner(ctx, frames, bounds, options.clone(), fps, total) {
            Ok(inner) => {
                self.inner = Some(Arc::new(Mutex::new(inner)));
                let msg = format!("Encoding GIF frame 0/{total}...");
                crate::a11y::emit_plot_live_message(ctx, msg.clone(), false);
                *status_message = Some(msg);
                ctx.request_repaint();
            }
            Err(err) => {
                let msg = format!("GIF export failed: {err}");
                crate::a11y::emit_plot_live_message(ctx, msg.clone(), true);
                *status_message = Some(msg);
            }
        }
    }

    pub(crate) fn poll(
        &mut self,
        ctx: &egui::Context,
        filename: &str,
        status_message: &mut Option<String>,
    ) {
        let Some(arc) = self.inner.clone() else {
            return;
        };
        let finished = {
            let mut guard = arc.lock().unwrap_or_else(|p| p.into_inner());
            match &mut *guard {
                #[cfg(not(target_arch = "wasm32"))]
                ModalGifJobInner::Native(job) => poll_native_job(ctx, job, status_message),
                #[cfg(target_arch = "wasm32")]
                ModalGifJobInner::Wasm(job) => step_wasm_job(ctx, job, status_message),
            }
        };
        if let Some(result) = finished {
            self.inner = None;
            finalize_modal_gif(ctx, filename, result, status_message);
        }
    }
}

fn validate_standalone_gif_inputs(
    frames: &[DatasetFrame],
    options: &ExportOptions,
) -> Result<(), String> {
    if frames.is_empty() {
        return Err("No dataset frames provided for GIF export".to_string());
    }
    resolve_canvas_dimensions(options).map(|_| ())
}

fn finalize_modal_gif(
    ctx: &egui::Context,
    filename: &str,
    result: Result<Vec<u8>, String>,
    status_message: &mut Option<String>,
) {
    let (msg, assertive) = match result {
        Ok(gif_bytes) => {
            save_file_dialog(filename, &gif_bytes, "GIF Animation", &["gif"]);
            ("GIF animation saved successfully.".to_string(), false)
        }
        Err(err) => (format!("GIF export failed: {err}"), true),
    };
    crate::a11y::emit_plot_live_message(ctx, msg.clone(), assertive);
    *status_message = Some(msg);
    ctx.request_repaint();
}

#[cfg(not(target_arch = "wasm32"))]
struct StandaloneGifTask {
    frames: Vec<DatasetFrame>,
    bounds: Option<[f64; 4]>,
    options: ExportOptions,
    fps: u32,
    total: usize,
}

#[cfg(not(target_arch = "wasm32"))]
fn build_job_inner(
    ctx: &egui::Context,
    frames: Vec<DatasetFrame>,
    bounds: Option<[f64; 4]>,
    options: ExportOptions,
    fps: u32,
    total: usize,
) -> Result<ModalGifJobInner, String> {
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let worker_cancel = Arc::clone(&cancel);
    let worker_ctx = ctx.clone();
    let task = StandaloneGifTask {
        frames,
        bounds,
        options,
        fps,
        total,
    };
    std::thread::spawn(move || {
        run_native_modal_gif_worker(task, &worker_cancel, &tx, &worker_ctx);
    });
    Ok(ModalGifJobInner::Native(NativeModalGifJob {
        rx,
        cancel,
        completed: 0,
        total,
    }))
}

#[cfg(not(target_arch = "wasm32"))]
fn run_native_modal_gif_worker(
    task: StandaloneGifTask,
    cancel: &AtomicBool,
    tx: &mpsc::Sender<ModalGifEvent>,
    ctx: &egui::Context,
) {
    let mut encoder = match StreamingGifEncoder::new(task.fps) {
        Ok(enc) => enc,
        Err(err) => {
            let _ = tx.send(ModalGifEvent::Finished(Err(err.to_string())));
            ctx.request_repaint();
            return;
        }
    };
    for (idx, frame) in task.frames.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return;
        }
        let img = match export_custom_image_with_bounds(&frame, &task.options, task.bounds) {
            Ok(img) => img,
            Err(err) => {
                let _ = tx.send(ModalGifEvent::Finished(Err(err.to_string())));
                ctx.request_repaint();
                return;
            }
        };
        if cancel.load(Ordering::Relaxed) {
            return;
        }
        if let Err(err) = encoder.encode_color_image(img) {
            let _ = tx.send(ModalGifEvent::Finished(Err(err.to_string())));
            ctx.request_repaint();
            return;
        }
        let _ = tx.send(ModalGifEvent::Progress {
            completed: idx + 1,
            total: task.total,
        });
        ctx.request_repaint();
    }
    if cancel.load(Ordering::Relaxed) {
        return;
    }
    let _ = tx.send(ModalGifEvent::Finished(
        encoder.finish().map_err(|e| e.to_string()),
    ));
    ctx.request_repaint();
}

#[cfg(not(target_arch = "wasm32"))]
fn poll_native_job(
    ctx: &egui::Context,
    job: &mut NativeModalGifJob,
    status_message: &mut Option<String>,
) -> Option<Result<Vec<u8>, String>> {
    let mut updated_progress = false;
    loop {
        match job.rx.try_recv() {
            Ok(ModalGifEvent::Progress { completed, total }) => {
                job.completed = completed;
                job.total = total;
                updated_progress = true;
            }
            Ok(ModalGifEvent::Finished(res)) => return Some(res),
            Err(mpsc::TryRecvError::Empty) => break,
            Err(mpsc::TryRecvError::Disconnected) => {
                return Some(Err("GIF worker disconnected unexpectedly".to_string()));
            }
        }
    }
    if updated_progress {
        *status_message = Some(format!(
            "Encoding GIF frame {}/{}...",
            job.completed, job.total
        ));
    }
    ctx.request_repaint();
    None
}

#[cfg(target_arch = "wasm32")]
fn build_job_inner(
    _ctx: &egui::Context,
    frames: Vec<DatasetFrame>,
    bounds: Option<[f64; 4]>,
    options: ExportOptions,
    fps: u32,
    total: usize,
) -> Result<ModalGifJobInner, String> {
    let encoder = StreamingGifEncoder::new(fps).map_err(|e| e.to_string())?;
    Ok(ModalGifJobInner::Wasm(WasmModalGifJob {
        frames: frames.into_iter().collect(),
        custom_bounds: bounds,
        options,
        encoder: Some(encoder),
        completed: 0,
        total,
    }))
}

#[cfg(target_arch = "wasm32")]
fn step_wasm_job(
    ctx: &egui::Context,
    job: &mut WasmModalGifJob,
    status_message: &mut Option<String>,
) -> Option<Result<Vec<u8>, String>> {
    let Some(frame) = job.frames.pop_front() else {
        let enc = job
            .encoder
            .take()
            .ok_or_else(|| "GIF encoder missing".to_string());
        return Some(enc.and_then(|e| e.finish().map_err(|err| err.to_string())));
    };
    let img = match export_custom_image_with_bounds(&frame, &job.options, job.custom_bounds) {
        Ok(img) => img,
        Err(err) => return Some(Err(err.to_string())),
    };
    if let Some(enc) = job.encoder.as_mut() {
        if let Err(err) = enc.encode_color_image(img) {
            return Some(Err(err.to_string()));
        }
    } else {
        return Some(Err("GIF encoder already finalized".to_string()));
    }
    job.completed += 1;
    if job.frames.is_empty() {
        let enc = job
            .encoder
            .take()
            .ok_or_else(|| "GIF encoder missing".to_string());
        return Some(enc.and_then(|e| e.finish().map_err(|err| err.to_string())));
    }
    *status_message = Some(format!(
        "Encoding GIF frame {}/{}...",
        job.completed, job.total
    ));
    ctx.request_repaint();
    None
}

#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests {
    use super::ModalGifJobHandle;
    use crate::export::ExportOptions;

    #[wasm_bindgen_test::wasm_bindgen_test]
    fn wasm_modal_gif_job_handle_steps_incrementally_and_cancels() {
        let ctx = egui::Context::default();
        let mut handle = ModalGifJobHandle::default();
        let mut status = None;
        let opts = ExportOptions {
            width: 120,
            height: 90,
            ..Default::default()
        };
        let frames = crate::export::sample_progressive_frames(
            &[("W".to_string(), vec![[0.0, 0.0], [1.0, 1.0], [2.0, 0.5]])],
            3,
        );
        handle.start(&ctx, frames, &opts, 15, &mut status);
        assert_eq!(handle.progress(), Some((0, 3)));
        handle.poll(&ctx, "w.gif", &mut status);
        assert_eq!(handle.progress(), Some((1, 3)));
        assert!(handle.cancel());
        assert_eq!(handle.progress(), None);
    }
}
