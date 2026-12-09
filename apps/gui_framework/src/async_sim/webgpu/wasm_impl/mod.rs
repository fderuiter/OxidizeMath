//! Thin `wasm-bindgen` / `web-sys` WebGPU (`navigator.gpu`) bindings, adapter/device setup,
//! and zero-allocation recycled `MAP_READ` staging readbacks for `wasm32-unknown-unknown`.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
mod buffers;
mod lifecycle;

use super::{
    WebGpuDispatchSpec, WebGpuDispatcherState, WebGpuFormulaStepSpec, WebGpuQuantumStepSpec,
    WebGpuTuringStepSpec, GPU_MAP_MODE_READ, MAX_STAGING_READBACK_SCALARS,
};
use crate::web_io::PlatformInstant;
use buffers::ResidentGpuWorkspace;
use lifecycle::{attach_device_fault_listeners, extract_js_error_message, retire_shared};
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::{prelude::*, JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_name = Object)]
    #[derive(Clone)]
    type Gpu;
    #[wasm_bindgen(method, catch, js_name = requestAdapter)]
    fn request_adapter(this: &Gpu) -> Result<js_sys::Promise, JsValue>;

    #[wasm_bindgen(js_name = Object)]
    #[derive(Clone)]
    type GpuAdapter;
    #[wasm_bindgen(method, catch, js_name = requestDevice)]
    fn request_device(this: &GpuAdapter) -> Result<js_sys::Promise, JsValue>;

    #[wasm_bindgen(js_name = Object)]
    #[derive(Clone)]
    pub(self) type GpuDevice;
    #[wasm_bindgen(method, getter)]
    fn queue(this: &GpuDevice) -> GpuQueue;
    #[wasm_bindgen(method, getter)]
    fn lost(this: &GpuDevice) -> JsValue;
    #[wasm_bindgen(method, catch, js_name = addEventListener)]
    fn add_event_listener(
        this: &GpuDevice,
        event_type: &str,
        listener: &js_sys::Function,
    ) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch, js_name = removeEventListener)]
    fn remove_event_listener(
        this: &GpuDevice,
        event_type: &str,
        listener: &js_sys::Function,
    ) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch, js_name = createShaderModule)]
    fn create_shader_module(this: &GpuDevice, desc: &JsValue) -> Result<GpuShaderModule, JsValue>;
    #[wasm_bindgen(method, catch, js_name = createComputePipeline)]
    fn create_compute_pipeline(
        this: &GpuDevice,
        desc: &JsValue,
    ) -> Result<GpuComputePipeline, JsValue>;
    #[wasm_bindgen(method, catch, js_name = createBuffer)]
    fn create_buffer(this: &GpuDevice, desc: &JsValue) -> Result<GpuBuffer, JsValue>;
    #[wasm_bindgen(method, catch, js_name = createBindGroup)]
    fn create_bind_group(this: &GpuDevice, desc: &JsValue) -> Result<GpuBindGroup, JsValue>;
    #[wasm_bindgen(method, catch, js_name = createCommandEncoder)]
    fn create_command_encoder(this: &GpuDevice) -> Result<GpuCommandEncoder, JsValue>;

    #[wasm_bindgen(js_name = Object)]
    #[derive(Clone)]
    pub(self) type GpuQueue;
    #[wasm_bindgen(method, catch, js_name = writeBuffer)]
    fn write_buffer(
        this: &GpuQueue,
        buffer: &GpuBuffer,
        offset: f64,
        data: &JsValue,
    ) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch)]
    fn submit(this: &GpuQueue, command_buffers: &js_sys::Array) -> Result<(), JsValue>;

    #[wasm_bindgen(js_name = Object)]
    type GpuShaderModule;

    #[wasm_bindgen(js_name = Object)]
    #[derive(Clone)]
    pub(self) type GpuComputePipeline;
    #[wasm_bindgen(method, catch, js_name = getBindGroupLayout)]
    fn get_bind_group_layout(this: &GpuComputePipeline, index: u32) -> Result<JsValue, JsValue>;

    #[wasm_bindgen(js_name = Object)]
    #[derive(Clone)]
    pub(self) type GpuBuffer;
    #[wasm_bindgen(method, catch, js_name = mapAsync)]
    fn map_async(this: &GpuBuffer, mode: u32) -> Result<js_sys::Promise, JsValue>;
    #[wasm_bindgen(method, catch, js_name = getMappedRange)]
    fn get_mapped_range(this: &GpuBuffer) -> Result<js_sys::ArrayBuffer, JsValue>;
    #[wasm_bindgen(method, catch)]
    fn unmap(this: &GpuBuffer) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch)]
    fn destroy(this: &GpuBuffer) -> Result<(), JsValue>;

    #[wasm_bindgen(js_name = Object)]
    pub(self) type GpuBindGroup;

    #[wasm_bindgen(js_name = Object)]
    pub(self) type GpuCommandEncoder;
    #[wasm_bindgen(method, catch, js_name = beginComputePass)]
    fn begin_compute_pass(this: &GpuCommandEncoder) -> Result<GpuComputePassEncoder, JsValue>;
    #[wasm_bindgen(method, catch, js_name = copyBufferToBuffer)]
    fn copy_buffer_to_buffer(
        this: &GpuCommandEncoder,
        src: &GpuBuffer,
        src_offset: f64,
        dst: &GpuBuffer,
        dst_offset: f64,
        size: f64,
    ) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch)]
    fn finish(this: &GpuCommandEncoder) -> Result<JsValue, JsValue>;

    #[wasm_bindgen(js_name = Object)]
    type GpuComputePassEncoder;
    #[wasm_bindgen(method, catch, js_name = setPipeline)]
    fn set_pipeline(
        this: &GpuComputePassEncoder,
        pipeline: &GpuComputePipeline,
    ) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch, js_name = setBindGroup)]
    fn set_bind_group(
        this: &GpuComputePassEncoder,
        index: u32,
        bind_group: &GpuBindGroup,
    ) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch, js_name = dispatchWorkgroups)]
    fn dispatch_workgroups(
        this: &GpuComputePassEncoder,
        x: u32,
        y: u32,
        z: u32,
    ) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch)]
    fn end(this: &GpuComputePassEncoder) -> Result<(), JsValue>;
}

struct ReadyGpuContext {
    _adapter: GpuAdapter,
    device: GpuDevice,
    workspace: ResidentGpuWorkspace,
    on_uncaptured_error: Option<Closure<dyn FnMut(JsValue)>>,
}

struct SharedDispatcherSlot {
    state: WebGpuDispatcherState,
    ctx: Option<ReadyGpuContext>,
    staging_in_flight: [bool; 2],
    last_copy_bytes: usize,
    readback_buf: Vec<f32>,
    completed_len: usize,
    completed_elapsed_ms: f64,
    has_completed: bool,
    fault_reason: Option<String>,
    retired_from_ready: bool,
    pending_retirement_announcement: Option<String>,
}

pub(super) struct WasmWebGpuDispatcher {
    shared: Rc<RefCell<SharedDispatcherSlot>>,
    staging_slot: usize,
}

fn lookup_navigator_gpu() -> Option<Gpu> {
    let win = js_sys::global().dyn_into::<web_sys::Window>().ok()?;
    let gpu = js_sys::Reflect::get(&win.navigator(), &JsValue::from_str("gpu")).ok()?;
    if gpu.is_undefined() || gpu.is_null() {
        return None;
    }
    Some(gpu.unchecked_into::<Gpu>())
}

pub(super) fn has_navigator_gpu() -> bool {
    lookup_navigator_gpu().is_some()
}

impl WasmWebGpuDispatcher {
    pub(super) fn new() -> Self {
        let initial_state = if has_navigator_gpu() {
            WebGpuDispatcherState::Uninitialized
        } else {
            WebGpuDispatcherState::Unavailable
        };
        Self {
            shared: Rc::new(RefCell::new(SharedDispatcherSlot {
                state: initial_state,
                ctx: None,
                staging_in_flight: [false, false],
                last_copy_bytes: 0,
                readback_buf: Vec::new(),
                completed_len: 0,
                completed_elapsed_ms: 0.0,
                has_completed: false,
                fault_reason: None,
                retired_from_ready: false,
                pending_retirement_announcement: None,
            })),
            staging_slot: 0,
        }
    }

    pub(super) fn state(&self) -> WebGpuDispatcherState {
        self.shared.borrow().state
    }

    pub(super) fn fault_reason(&self) -> Option<String> {
        self.shared.borrow().fault_reason.clone()
    }

    pub(super) fn is_retired(&self) -> bool {
        self.shared.borrow().retired_from_ready
    }

    pub(super) fn take_retirement_announcement(&mut self) -> Option<String> {
        self.shared
            .borrow_mut()
            .pending_retirement_announcement
            .take()
    }

    pub(super) fn has_completed_readback(&self) -> bool {
        self.shared.borrow().has_completed
    }

    pub(super) const fn active_staging_slot(&self) -> usize {
        self.staging_slot
    }

    pub(super) fn turing_ping_pong_parity(&self) -> usize {
        self.shared
            .borrow()
            .ctx
            .as_ref()
            .map_or(0, |c| c.workspace.turing_parity())
    }

    pub(super) fn last_staging_copy_bytes(&self) -> usize {
        self.shared.borrow().last_copy_bytes
    }

    pub(super) fn needs_turing_seed(&self, seed_revision: u64, dim: usize) -> bool {
        let guard = self.shared.borrow();
        guard.state == WebGpuDispatcherState::Ready
            && guard
                .ctx
                .as_ref()
                .is_some_and(|c| c.workspace.needs_turing_seed(seed_revision, dim))
    }

    pub(super) fn needs_quantum_basis(&self, basis_key: u64, dim: usize) -> bool {
        let guard = self.shared.borrow();
        guard.state == WebGpuDispatcherState::Ready
            && guard
                .ctx
                .as_ref()
                .is_some_and(|c| c.workspace.needs_quantum_basis(basis_key, dim))
    }

    fn start_async_init(&self) {
        let Some(gpu) = lookup_navigator_gpu() else {
            self.shared.borrow_mut().state = WebGpuDispatcherState::Unavailable;
            return;
        };
        self.shared.borrow_mut().state = WebGpuDispatcherState::Initializing;
        let shared = Rc::clone(&self.shared);
        wasm_bindgen_futures::spawn_local(async move {
            let adapter_val = match gpu.request_adapter() {
                Ok(p) => JsFuture::from(p).await.ok(),
                Err(_) => None,
            };
            let Some(adapter_js) = adapter_val.filter(|v| !v.is_null() && !v.is_undefined()) else {
                retire_shared(&shared, "WebGPU adapter unavailable");
                return;
            };
            let adapter: GpuAdapter = adapter_js.unchecked_into();
            let device_val = match adapter.request_device() {
                Ok(p) => JsFuture::from(p).await.ok(),
                Err(_) => None,
            };
            let Some(device_js) = device_val.filter(|v| !v.is_null() && !v.is_undefined()) else {
                retire_shared(&shared, "WebGPU device request failed");
                return;
            };
            let device: GpuDevice = device_js.unchecked_into();
            let on_uncaptured_error = attach_device_fault_listeners(&device, &shared);
            let mut guard = shared.borrow_mut();
            if guard.state != WebGpuDispatcherState::Initializing {
                if let Some(cb) = on_uncaptured_error {
                    let _ = device
                        .remove_event_listener("uncapturederror", cb.as_ref().unchecked_ref());
                }
                return;
            }
            guard.readback_buf.resize(MAX_STAGING_READBACK_SCALARS, 0.0);
            guard.ctx = Some(ReadyGpuContext {
                _adapter: adapter,
                device,
                workspace: ResidentGpuWorkspace::new(),
                on_uncaptured_error,
            });
            guard.state = WebGpuDispatcherState::Ready;
        });
    }

    fn prepare_slot(&self) -> Option<usize> {
        let state = self.state();
        if state == WebGpuDispatcherState::Uninitialized {
            self.start_async_init();
            return None;
        }
        if state != WebGpuDispatcherState::Ready {
            return None;
        }
        let slot_idx = self.staging_slot;
        if self.shared.borrow().staging_in_flight[slot_idx] {
            return None;
        }
        Some(slot_idx)
    }

    fn finalize_submission(
        &mut self,
        slot_idx: usize,
        staging: GpuBuffer,
        out_len: usize,
        bytes: usize,
    ) {
        {
            let mut guard = self.shared.borrow_mut();
            guard.staging_in_flight[slot_idx] = true;
            guard.last_copy_bytes = bytes;
        }
        self.staging_slot ^= 1;
        self.spawn_staging_readback(staging, slot_idx, out_len);
    }

    pub(super) fn submit_compute(&mut self, spec: WebGpuDispatchSpec<'_>) -> bool {
        let Some(slot_idx) = self.prepare_slot() else {
            return false;
        };
        let encoded = {
            let mut guard = self.shared.borrow_mut();
            let Some(ctx) = guard.ctx.as_mut() else {
                return false;
            };
            ctx.workspace.encode_generic(&ctx.device, spec, slot_idx)
        };
        let Some((staging, out_len, bytes)) = encoded else {
            retire_shared(&self.shared, "WebGPU compute pass encoding failed");
            return false;
        };
        self.finalize_submission(slot_idx, staging, out_len, bytes);
        true
    }

    pub(super) fn submit_turing_resident(&mut self, spec: WebGpuTuringStepSpec<'_>) -> bool {
        let Some(slot_idx) = self.prepare_slot() else {
            return false;
        };
        let encoded = {
            let mut guard = self.shared.borrow_mut();
            let Some(ctx) = guard.ctx.as_mut() else {
                return false;
            };
            ctx.workspace
                .encode_turing_resident(&ctx.device, spec, slot_idx)
        };
        let Some((staging, out_len, bytes)) = encoded else {
            retire_shared(&self.shared, "WebGPU Turing compute pass failed");
            return false;
        };
        self.finalize_submission(slot_idx, staging, out_len, bytes);
        true
    }

    pub(super) fn submit_quantum_resident(&mut self, spec: WebGpuQuantumStepSpec<'_>) -> bool {
        let Some(slot_idx) = self.prepare_slot() else {
            return false;
        };
        let encoded = {
            let mut guard = self.shared.borrow_mut();
            let Some(ctx) = guard.ctx.as_mut() else {
                return false;
            };
            ctx.workspace
                .encode_quantum_resident(&ctx.device, spec, slot_idx)
        };
        let Some((staging, out_len, bytes)) = encoded else {
            retire_shared(&self.shared, "WebGPU quantum compute pass failed");
            return false;
        };
        self.finalize_submission(slot_idx, staging, out_len, bytes);
        true
    }

    pub(super) fn submit_formula_resident(&mut self, spec: WebGpuFormulaStepSpec<'_>) -> bool {
        let Some(slot_idx) = self.prepare_slot() else {
            return false;
        };
        let encoded = {
            let mut guard = self.shared.borrow_mut();
            let Some(ctx) = guard.ctx.as_mut() else {
                return false;
            };
            ctx.workspace
                .encode_formula_resident(&ctx.device, spec, slot_idx)
        };
        let Some((staging, out_len, bytes)) = encoded else {
            retire_shared(&self.shared, "WebGPU formula compute pass failed");
            return false;
        };
        self.finalize_submission(slot_idx, staging, out_len, bytes);
        true
    }

    fn spawn_staging_readback(&self, staging: GpuBuffer, slot_idx: usize, out_len: usize) {
        let shared = Rc::clone(&self.shared);
        let t0 = PlatformInstant::now();
        wasm_bindgen_futures::spawn_local(async move {
            let map_res = match staging.map_async(GPU_MAP_MODE_READ) {
                Ok(p) => JsFuture::from(p).await.map(|_| ()),
                Err(e) => Err(e),
            };
            if let Err(err) = map_res {
                let reason = extract_js_error_message(&err, "WebGPU staging mapAsync rejected");
                retire_shared(&shared, reason);
                return;
            }
            let mut recycled = std::mem::take(&mut shared.borrow_mut().readback_buf);
            let mut copied = 0usize;
            if let Ok(range) = staging.get_mapped_range() {
                let view = js_sys::Float32Array::new(&range);
                let copy_len = (view.length() as usize).min(out_len).min(recycled.len());
                if copy_len > 0 {
                    view.subarray(0, copy_len as u32)
                        .copy_to(&mut recycled[..copy_len]);
                    copied = copy_len;
                }
            }
            let _ = staging.unmap();
            {
                let mut guard = shared.borrow_mut();
                guard.readback_buf = recycled;
                guard.staging_in_flight[slot_idx] = false;
                if copied > 0 && guard.state == WebGpuDispatcherState::Ready {
                    guard.completed_len = copied;
                    guard.completed_elapsed_ms = (t0.elapsed().as_secs_f64() * 1_000.0).max(0.05);
                    guard.has_completed = true;
                    return;
                }
            }
            if copied == 0 {
                retire_shared(&shared, "WebGPU staging readback failed");
            }
        });
    }

    pub(super) fn has_pending_readback(&self) -> bool {
        let guard = self.shared.borrow();
        guard.state == WebGpuDispatcherState::Initializing
            || guard.staging_in_flight[0]
            || guard.staging_in_flight[1]
            || guard.has_completed
    }

    pub(super) fn poll_readback(&mut self, dst: &mut [f32]) -> Option<f64> {
        let mut guard = self.shared.borrow_mut();
        if !guard.has_completed {
            return None;
        }
        guard.has_completed = false;
        let n = guard
            .completed_len
            .min(dst.len())
            .min(guard.readback_buf.len());
        dst[..n].copy_from_slice(&guard.readback_buf[..n]);
        Some(guard.completed_elapsed_ms)
    }
}
