//! Thin `web-sys` / `wasm-bindgen` WebGPU `@compute` dispatcher (`GpuAdapter`, `GpuDevice`,
//! `GpuComputePipeline`, persistent GPU-resident ping-pong/basis buffers, WGSL extraction
//! downsampling, and `442,368`-byte double-buffered `MAP_READ` staging `GpuBuffer`s) alongside
//! `async_sim::wasm` while leaving `eframe::WebRunner` on WebGL2.

/// WebGPU `GPUBufferUsage.MAP_READ` bitflag (`0x0001`).
pub const GPU_BUFFER_USAGE_MAP_READ: u32 = 0x0001;
/// WebGPU `GPUBufferUsage.COPY_SRC` bitflag (`0x0004`).
pub const GPU_BUFFER_USAGE_COPY_SRC: u32 = 0x0004;
/// WebGPU `GPUBufferUsage.COPY_DST` bitflag (`0x0008`).
pub const GPU_BUFFER_USAGE_COPY_DST: u32 = 0x0008;
/// WebGPU `GPUBufferUsage.UNIFORM` bitflag (`0x0040`).
pub const GPU_BUFFER_USAGE_UNIFORM: u32 = 0x0040;
/// WebGPU `GPUBufferUsage.STORAGE` bitflag (`0x0080`).
pub const GPU_BUFFER_USAGE_STORAGE: u32 = 0x0080;
/// WebGPU `GPUMapMode.READ` bitflag (`0x0001`).
pub const GPU_MAP_MODE_READ: u32 = 0x0001;

/// Maximum extracted cubic grid dimension (`48^3 = 110,592` voxels) matching `MAX_VOLUMETRIC_GRID`.
pub const MAX_EXTRACTED_VOLUMETRIC_DIM: usize = 48;
/// Maximum `f32` scalar count read back per `MAP_READ` staging slot (`48^3 = 110,592` scalars).
pub const MAX_STAGING_READBACK_SCALARS: usize =
    MAX_EXTRACTED_VOLUMETRIC_DIM * MAX_EXTRACTED_VOLUMETRIC_DIM * MAX_EXTRACTED_VOLUMETRIC_DIM;
/// Byte capacity of each double-buffered `MAP_READ` staging `GpuBuffer` (`442,368` bytes).
pub const MAX_STAGING_READBACK_BYTES: usize = MAX_STAGING_READBACK_SCALARS * 4;
/// Maximum localized WGSL activator pulses encoded in a single command submission.
pub const MAX_PULSES_PER_SUBMIT: usize = 4;

mod specs;
pub use specs::*;

/// Thin `web-sys` / `wasm-bindgen` WebGPU `@compute` pipeline & double-buffered staging dispatcher.
pub struct WebGpuComputeDispatcher {
    #[cfg(target_arch = "wasm32")]
    inner: wasm_impl::WasmWebGpuDispatcher,
    #[cfg(not(target_arch = "wasm32"))]
    host: HostWebGpuStub,
}

impl Default for WebGpuComputeDispatcher {
    #[oxidizemath::verified_engine::verified]
    fn default() -> Self {
        Self::new()
    }
}

impl WebGpuComputeDispatcher {
    /// Creates a new lazily initialized WebGPU compute dispatcher.
    #[must_use]
    pub fn new() -> Self {
        Self {
            #[cfg(target_arch = "wasm32")]
            inner: wasm_impl::WasmWebGpuDispatcher::new(),
            #[cfg(not(target_arch = "wasm32"))]
            host: HostWebGpuStub::new(),
        }
    }

    /// Returns `true` when `window.navigator.gpu` is present in the active runtime.
    #[must_use]
    pub fn has_navigator_gpu() -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            wasm_impl::has_navigator_gpu()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            std::env::var("OXIDIZE_FORCE_WEBGPU_PROBE").ok().as_deref() == Some("gpu")
        }
    }

    /// Current lifecycle state (`Uninitialized`, `Initializing`, `Ready`, or `Unavailable`).
    #[must_use]
    pub fn state(&self) -> WebGpuDispatcherState {
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.state()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.host.state
        }
    }

    /// Active staging ring index (`0` or `1`) for double-buffered `MAP_READ` readback.
    #[must_use]
    pub fn active_staging_slot(&self) -> usize {
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.active_staging_slot()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.host.staging_slot
        }
    }

    /// Active Turing ping-pong parity (`0` or `1`) on the resident GPU state pair.
    #[must_use]
    pub fn turing_ping_pong_parity(&self) -> usize {
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.turing_ping_pong_parity()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.host.turing_parity
        }
    }

    /// Byte count copied into the `MAP_READ` staging buffer on the most recent submission.
    #[must_use]
    pub fn last_staging_copy_bytes(&self) -> usize {
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.last_staging_copy_bytes()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.host.last_copy_bytes
        }
    }

    /// Returns `true` when an active `GpuDevice` requires uploading `(u, v)` for `(seed_revision, dim)`.
    #[must_use]
    pub fn needs_turing_seed(&self, seed_revision: u64, dim: usize) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.needs_turing_seed(seed_revision, dim)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = (seed_revision, dim);
            false
        }
    }

    /// Returns `true` when an active `GpuDevice` requires uploading `quantum_basis_uv` for `(basis_key, dim)`.
    #[must_use]
    pub fn needs_quantum_basis(&self, basis_key: u64, dim: usize) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.needs_quantum_basis(basis_key, dim)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = (basis_key, dim);
            false
        }
    }

    /// Submits a standalone `@compute` pass and schedules `mapAsync` staging readback (`<= 442,368` B).
    pub fn submit_compute(&mut self, spec: WebGpuDispatchSpec<'_>) -> bool {
        if spec.output_len == 0
            || spec.output_len > MAX_STAGING_READBACK_SCALARS
            || spec.wgsl_source.is_empty()
        {
            return false;
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.submit_compute(spec)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.host.submit_stub(spec.output_len * 4, false)
        }
    }

    /// Submits a GPU-resident 3D Turing step + optional WGSL pulses + WGSL extraction (`<= 442,368` B).
    pub fn submit_turing_resident(&mut self, spec: WebGpuTuringStepSpec<'_>) -> bool {
        let out_scalars = spec.extract.output_scalars();
        if out_scalars == 0
            || out_scalars > MAX_STAGING_READBACK_SCALARS
            || spec.wgsl_source.is_empty()
        {
            return false;
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.submit_turing_resident(spec)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.host
                .submit_stub(spec.extract.output_bytes(), spec.advance_time)
        }
    }

    /// Submits a GPU-resident 3D quantum step (`32` uniform bytes on cached basis) + WGSL extraction.
    pub fn submit_quantum_resident(&mut self, spec: WebGpuQuantumStepSpec<'_>) -> bool {
        let out_scalars = spec.extract.output_scalars();
        if out_scalars == 0
            || out_scalars > MAX_STAGING_READBACK_SCALARS
            || spec.wgsl_source.is_empty()
        {
            return false;
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.submit_quantum_resident(spec)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.host.submit_stub(spec.extract.output_bytes(), false)
        }
    }

    /// Submits a GPU-resident 3D implicit/AST pass (`48` uniform bytes) + WGSL extraction.
    pub fn submit_formula_resident(&mut self, spec: WebGpuFormulaStepSpec<'_>) -> bool {
        let out_scalars = spec.extract.output_scalars();
        if out_scalars == 0
            || out_scalars > MAX_STAGING_READBACK_SCALARS
            || spec.wgsl_source.is_empty()
        {
            return false;
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.submit_formula_resident(spec)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.host.submit_stub(spec.extract.output_bytes(), false)
        }
    }

    /// Returns `true` when async adapter setup or a `MAP_READ` staging readback is in flight.
    #[must_use]
    pub fn has_pending_readback(&self) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.has_pending_readback()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = self;
            false
        }
    }

    /// Returns `true` when a completed `MAP_READ` staging readback is ready to copy.
    #[must_use]
    pub fn has_completed_readback(&self) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.has_completed_readback()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            #[cfg(any(test, feature = "test-support"))]
            {
                self.host.completed_readback.is_some()
            }
            #[cfg(not(any(test, feature = "test-support")))]
            {
                let _ = self;
                false
            }
        }
    }

    /// Stored fault reason when WebGPU initialization failed or a `Ready` session retired.
    #[must_use]
    pub fn fault_reason(&self) -> Option<String> {
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.fault_reason()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.host.fault_reason.clone()
        }
    }

    /// Returns `true` after a `Ready` WebGPU session has retired one-way to `Unavailable`.
    #[must_use]
    pub fn is_retired(&self) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.is_retired()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.host.retired_from_ready
        }
    }

    /// Drains the one-shot screen-reader fallback announcement queued upon `Ready -> Unavailable` retirement.
    pub fn take_retirement_announcement(&mut self) -> Option<String> {
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.take_retirement_announcement()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.host.pending_retirement_announcement.take()
        }
    }

    /// Forces the host WebGPU dispatcher into the ready state for unit tests.
    #[cfg(all(any(test, feature = "test-support"), not(target_arch = "wasm32")))]
    #[oxidizemath::verified_engine::verified]
    pub fn force_ready_for_test(&mut self) {
        self.host.state = WebGpuDispatcherState::Ready;
        self.host.fault_reason = None;
        self.host.retired_from_ready = false;
        self.host.pending_retirement_announcement = None;
    }

    /// Simulates a WebGPU fault retirement on the host dispatcher for unit tests.
    #[cfg(all(any(test, feature = "test-support"), not(target_arch = "wasm32")))]
    #[oxidizemath::verified_engine::verified]
    pub fn retire_with_fault_for_test(&mut self, reason: &str) {
        self.host.retire_with_fault(reason);
    }

    /// Simulates a WebGPU adapter initialization failure on the host dispatcher for unit tests.
    #[cfg(all(any(test, feature = "test-support"), not(target_arch = "wasm32")))]
    #[oxidizemath::verified_engine::verified]
    pub fn fail_adapter_init_for_test(&mut self, reason: &str) {
        self.host.state = WebGpuDispatcherState::Unavailable;
        if self.host.fault_reason.is_none() {
            self.host.fault_reason = Some(reason.to_string());
        }
    }

    /// Enables simulated async GPU dispatch acceptance on the host dispatcher for unit tests.
    #[cfg(all(any(test, feature = "test-support"), not(target_arch = "wasm32")))]
    #[oxidizemath::verified_engine::verified]
    pub fn enable_async_dispatch_for_test(&mut self) {
        self.force_ready_for_test();
        self.host.accept_async_submit = true;
    }

    /// Stages a simulated completed `MAP_READ` payload on the host dispatcher for unit tests.
    #[cfg(all(any(test, feature = "test-support"), not(target_arch = "wasm32")))]
    #[oxidizemath::verified_engine::verified]
    pub fn complete_readback_for_test(&mut self, values: Vec<f32>, elapsed_ms: f64) {
        self.host.completed_readback = Some((values, elapsed_ms));
    }

    /// Polls any completed `MAP_READ` staging buffer into `dst`, returning elapsed milliseconds.
    pub fn poll_readback(&mut self, dst: &mut [f32]) -> Option<f64> {
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.poll_readback(dst)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            #[cfg(any(test, feature = "test-support"))]
            {
                let (vals, ms) = self.host.completed_readback.take()?;
                let n = dst.len().min(vals.len());
                dst[..n].copy_from_slice(&vals[..n]);
                Some(ms)
            }
            #[cfg(not(any(test, feature = "test-support")))]
            {
                let _ = dst;
                None
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct HostWebGpuStub {
    state: WebGpuDispatcherState,
    staging_slot: usize,
    turing_parity: usize,
    last_copy_bytes: usize,
    fault_reason: Option<String>,
    retired_from_ready: bool,
    pending_retirement_announcement: Option<String>,
    #[cfg(any(test, feature = "test-support"))]
    accept_async_submit: bool,
    #[cfg(any(test, feature = "test-support"))]
    completed_readback: Option<(Vec<f32>, f64)>,
}

#[cfg(not(target_arch = "wasm32"))]
impl HostWebGpuStub {
    fn new() -> Self {
        let state = if WebGpuComputeDispatcher::has_navigator_gpu() {
            WebGpuDispatcherState::Uninitialized
        } else {
            WebGpuDispatcherState::Unavailable
        };
        Self {
            state,
            staging_slot: 0,
            turing_parity: 0,
            last_copy_bytes: 0,
            fault_reason: None,
            retired_from_ready: false,
            pending_retirement_announcement: None,
            #[cfg(any(test, feature = "test-support"))]
            accept_async_submit: false,
            #[cfg(any(test, feature = "test-support"))]
            completed_readback: None,
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    #[oxidizemath::verified_engine::verified]
    fn retire_with_fault(&mut self, reason: &str) {
        let was_ready = self.state == WebGpuDispatcherState::Ready;
        self.state = WebGpuDispatcherState::Unavailable;
        if self.fault_reason.is_none() {
            self.fault_reason = Some(reason.to_string());
        }
        if was_ready {
            self.retired_from_ready = true;
            self.pending_retirement_announcement =
                Some(format!("{reason}. Clamped to 48 cubed CPU fallback."));
            oxidizemath::diagnostics::global_bus().emit(
                oxidizemath::diagnostics::DiagnosticEvent {
                    severity: oxidizemath::diagnostics::Severity::Warning,
                    message: format!(
                        "WebGPU compute session retired ({reason}); clamped to 48³ CPU fallback."
                    ),
                    metadata: std::collections::HashMap::from([(
                        "source".to_string(),
                        "WasmWebGpuDispatcher".to_string(),
                    )]),
                    thread_name: None,
                },
            );
        }
    }

    fn submit_stub(&mut self, copy_bytes: usize, flip_turing: bool) -> bool {
        self.staging_slot ^= 1;
        if flip_turing {
            self.turing_parity ^= 1;
        }
        self.last_copy_bytes = copy_bytes;
        if self.state == WebGpuDispatcherState::Uninitialized {
            self.state = WebGpuDispatcherState::Unavailable;
        }
        #[cfg(any(test, feature = "test-support"))]
        {
            self.accept_async_submit && self.state == WebGpuDispatcherState::Ready
        }
        #[cfg(not(any(test, feature = "test-support")))]
        {
            false
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm_impl;

#[cfg(test)]
mod tests;

#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test]
    fn wasm_webgpu_dispatcher_initializes_and_reports_state() {
        let dispatcher = WebGpuComputeDispatcher::new();
        assert!(!dispatcher.has_pending_readback());
        assert!(!dispatcher.has_completed_readback());
        assert!(!dispatcher.is_retired());
    }
}
