//! Off-main-thread Web Worker simulation bridge supporting `SharedArrayBuffer` zero-copy frames
//! when `crossOriginIsolated == true` and transferable `ArrayBuffer` `postMessage` frames on
//! standard non-isolated static hosts (such as GitHub Pages).

use crate::web_io::PlatformInstant;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::OnceLock;

/// Runtime transport selected for off-main-thread volumetric simulation stepping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerTransportMode {
    /// `crossOriginIsolated == true` with `SharedArrayBuffer` + `Atomics` zero-copy double buffering.
    SharedArrayBufferRing,
    /// Dedicated `Blob`-backed `Worker` exchanging transferable `Float32Array` `ArrayBuffer`s.
    DedicatedWorkerPostMessage,
    /// Cooperative main-thread slice fallback when `Worker` construction is unavailable.
    CooperativeMainThread,
    /// Native OS background `std::thread` channel bridge on desktop targets.
    NativeBackgroundThread,
}

impl WorkerTransportMode {
    /// Concise telemetry label describing the active execution transport.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SharedArrayBufferRing => "SAB Worker",
            Self::DedicatedWorkerPostMessage => "Web Worker",
            Self::CooperativeMainThread => "Coop Slice",
            Self::NativeBackgroundThread => "Native Worker",
        }
    }
}

/// Capability snapshot probed from the active browser or desktop runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WebWorkerCapabilities {
    /// Whether `self.crossOriginIsolated === true` in the current browsing context.
    pub cross_origin_isolated: bool,
    /// Whether `typeof SharedArrayBuffer !== "undefined"` in the global scope.
    pub shared_array_buffer_available: bool,
    /// Whether `typeof Worker !== "undefined"` and `Blob` URLs are available.
    pub dedicated_worker_available: bool,
    /// Transport mode selected from the probed capabilities.
    pub selected_transport: WorkerTransportMode,
}

/// Pure selection rule mapping runtime isolation/API flags to a [`WorkerTransportMode`].
#[must_use]
pub const fn select_wasm_transport(
    cross_origin_isolated: bool,
    shared_array_buffer_available: bool,
    dedicated_worker_available: bool,
) -> WorkerTransportMode {
    if cross_origin_isolated && shared_array_buffer_available && dedicated_worker_available {
        WorkerTransportMode::SharedArrayBufferRing
    } else if dedicated_worker_available {
        WorkerTransportMode::DedicatedWorkerPostMessage
    } else {
        WorkerTransportMode::CooperativeMainThread
    }
}

/// Probes `crossOriginIsolated`, `SharedArrayBuffer`, and `Worker` support in the current runtime.
#[must_use]
#[oxidizemath::verified_engine::verified]
pub fn probe_web_worker_capabilities() -> WebWorkerCapabilities {
    #[cfg(target_arch = "wasm32")]
    {
        wasm_impl::probe_capabilities_wasm()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        WebWorkerCapabilities {
            cross_origin_isolated: false,
            shared_array_buffer_available: false,
            dedicated_worker_available: true,
            selected_transport: WorkerTransportMode::NativeBackgroundThread,
        }
    }
}

/// Parameters for a 3D Schnakenberg reaction-diffusion batch step on a cubic `dim^3` grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumetricStepJob {
    /// Cubic grid side length (`16..=128`).
    pub dim: usize,
    /// Explicit integration step `dt`.
    pub dt: f32,
    /// Activator diffusion coefficient `D_u`.
    pub du: f32,
    /// Inhibitor diffusion coefficient `D_v`.
    pub dv: f32,
    /// Schnakenberg feed rate `a`.
    pub a: f32,
    /// Schnakenberg feed rate `b`.
    pub b: f32,
    /// Number of explicit substeps executed per worker dispatch (`1..=8`).
    pub substeps: u32,
}

/// Domain-agnostic callback executing a 3D volumetric step on `(u, v)` with scratch buffers.
pub type VolumetricStepFn = fn(VolumetricStepJob, &mut [f32], &mut [f32], &mut [f32], &mut [f32]);

/// Static volumetric step kernel provider registered by domain workbenches via [`inventory`].
#[doc(hidden)]
pub struct VolumetricStepProvider {
    /// Function executing a 3D reaction-diffusion batch step.
    pub step: VolumetricStepFn,
}

inventory::collect!(VolumetricStepProvider);

static REGISTERED_STEPPER: OnceLock<VolumetricStepFn> = OnceLock::new();

/// Registers a process-wide volumetric step kernel for [`VolumetricWorkerBridge`].
pub fn register_volumetric_stepper(step: VolumetricStepFn) {
    let _ = REGISTERED_STEPPER.set(step);
}

fn noop_step(
    _job: VolumetricStepJob,
    _u: &mut [f32],
    _v: &mut [f32],
    _u_next: &mut [f32],
    _v_next: &mut [f32],
) {
}

fn resolve_registered_stepper() -> VolumetricStepFn {
    if let Some(&step) = REGISTERED_STEPPER.get() {
        return step;
    }
    inventory::iter::<VolumetricStepProvider>
        .into_iter()
        .next()
        .map(|provider| provider.step)
        .unwrap_or(noop_step)
}

/// Executes `job.substeps` 3D volumetric sweeps via the registered [`VolumetricStepFn`].
pub fn step_schnakenberg_3d_f32(
    job: VolumetricStepJob,
    u: &mut [f32],
    v: &mut [f32],
    u_next: &mut [f32],
    v_next: &mut [f32],
) {
    (resolve_registered_stepper())(job, u, v, u_next, v_next);
}

/// Non-blocking off-main-thread bridge for high-resolution 3D volumetric stepping.
pub struct VolumetricWorkerBridge {
    caps: WebWorkerCapabilities,
    #[cfg(target_arch = "wasm32")]
    inner: wasm_impl::WasmVolumetricWorker,
    #[cfg(not(target_arch = "wasm32"))]
    inner: NativeVolumetricWorker,
}

impl Default for VolumetricWorkerBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl VolumetricWorkerBridge {
    /// Creates a new off-main-thread worker bridge using the registered volumetric stepper.
    #[must_use]
    pub fn new() -> Self {
        Self::with_stepper(resolve_registered_stepper())
    }

    /// Creates a new off-main-thread worker bridge using an explicit [`VolumetricStepFn`].
    #[must_use]
    pub fn with_stepper(stepper: VolumetricStepFn) -> Self {
        let caps = probe_web_worker_capabilities();
        #[cfg(target_arch = "wasm32")]
        let (caps, inner) = wasm_impl::WasmVolumetricWorker::spawn(caps, stepper);
        #[cfg(not(target_arch = "wasm32"))]
        let inner = NativeVolumetricWorker::spawn(stepper);
        Self { caps, inner }
    }

    /// Probed browser/host capabilities and active transport mode.
    #[must_use]
    pub const fn capabilities(&self) -> WebWorkerCapabilities {
        self.caps
    }

    /// Active worker transport mode.
    #[must_use]
    pub const fn transport_mode(&self) -> WorkerTransportMode {
        self.caps.selected_transport
    }

    /// Returns `true` while an asynchronous worker step is currently in flight.
    #[must_use]
    pub fn is_step_in_flight(&self) -> bool {
        self.inner.is_in_flight()
    }

    /// Submits a non-blocking 3D Turing step to the background worker.
    /// Returns `false` without blocking if a previous step is still in flight.
    pub fn submit_turing_step(&mut self, job: VolumetricStepJob, u: &[f32], v: &[f32]) -> bool {
        self.inner.submit(job, u, v)
    }

    /// Polls for a completed step without blocking, copying `u` and `v` into the destination slices
    /// and returning the elapsed step duration in milliseconds when ready.
    pub fn poll_completed_step(&mut self, u_out: &mut [f32], v_out: &mut [f32]) -> Option<f64> {
        self.inner.poll(u_out, v_out)
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct NativeJobPayload {
    job: VolumetricStepJob,
    u: Vec<f32>,
    v: Vec<f32>,
}

#[cfg(not(target_arch = "wasm32"))]
struct NativeJobResult {
    u: Vec<f32>,
    v: Vec<f32>,
    elapsed_ms: f64,
}

#[cfg(not(target_arch = "wasm32"))]
struct NativeVolumetricWorker {
    tx: SyncSender<NativeJobPayload>,
    rx: Receiver<NativeJobResult>,
    recycled_u: Vec<f32>,
    recycled_v: Vec<f32>,
    in_flight: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl NativeVolumetricWorker {
    fn spawn(stepper: VolumetricStepFn) -> Self {
        let (tx, job_rx) = mpsc::sync_channel::<NativeJobPayload>(1);
        let (res_tx, rx) = mpsc::sync_channel::<NativeJobResult>(1);
        let _ = std::thread::Builder::new()
            .name("volumetric-3d-worker".into())
            .spawn(move || {
                let mut u_scratch = Vec::new();
                let mut v_scratch = Vec::new();
                while let Ok(mut payload) = job_rx.recv() {
                    let t0 = PlatformInstant::now();
                    let n = payload.u.len();
                    if u_scratch.len() < n {
                        u_scratch.resize(n, 0.0);
                        v_scratch.resize(n, 0.0);
                    }
                    stepper(
                        payload.job,
                        &mut payload.u,
                        &mut payload.v,
                        &mut u_scratch[..n],
                        &mut v_scratch[..n],
                    );
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
                    if res_tx
                        .send(NativeJobResult {
                            u: payload.u,
                            v: payload.v,
                            elapsed_ms,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            });
        Self {
            tx,
            rx,
            recycled_u: Vec::new(),
            recycled_v: Vec::new(),
            in_flight: false,
        }
    }

    const fn is_in_flight(&self) -> bool {
        self.in_flight
    }

    fn submit(&mut self, job: VolumetricStepJob, u: &[f32], v: &[f32]) -> bool {
        if self.in_flight || u.len() != v.len() {
            return false;
        }
        let mut u_buf = std::mem::take(&mut self.recycled_u);
        let mut v_buf = std::mem::take(&mut self.recycled_v);
        u_buf.resize(u.len(), 0.0);
        v_buf.resize(v.len(), 0.0);
        u_buf.copy_from_slice(u);
        v_buf.copy_from_slice(v);
        match self.tx.try_send(NativeJobPayload {
            job,
            u: u_buf,
            v: v_buf,
        }) {
            Ok(()) => {
                self.in_flight = true;
                true
            }
            Err(TrySendError::Full(p) | TrySendError::Disconnected(p)) => {
                self.recycled_u = p.u;
                self.recycled_v = p.v;
                false
            }
        }
    }

    fn poll(&mut self, u_out: &mut [f32], v_out: &mut [f32]) -> Option<f64> {
        let Ok(done) = self.rx.try_recv() else {
            return None;
        };
        self.in_flight = false;
        let len = done.u.len().min(u_out.len()).min(v_out.len());
        u_out[..len].copy_from_slice(&done.u[..len]);
        v_out[..len].copy_from_slice(&done.v[..len]);
        self.recycled_u = done.u;
        self.recycled_v = done.v;
        Some(done.elapsed_ms)
    }
}

#[cfg(target_arch = "wasm32")]
#[path = "web_worker_wasm.rs"]
mod wasm_impl;

#[cfg(test)]
#[path = "web_worker_tests.rs"]
mod tests;
