//! Persistent GPU-resident storage buffers (`128^3` Turing ping-pong pair, `quantum_key`-cached
//! hydrogenic basis, scalar evaluation field), `442,368`-byte `MAP_READ` staging pair, and cached
//! alternating `GpuBindGroup`s for [`super::WasmWebGpuDispatcher`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
mod passes;

use super::super::{
    EXTRACT_DOWNSAMPLE_WGSL, GPU_BUFFER_USAGE_COPY_DST, GPU_BUFFER_USAGE_COPY_SRC,
    GPU_BUFFER_USAGE_MAP_READ, GPU_BUFFER_USAGE_STORAGE, GPU_BUFFER_USAGE_UNIFORM,
    MAX_PULSES_PER_SUBMIT, MAX_STAGING_READBACK_BYTES, PULSE_COMPUTE_WGSL,
};
use super::{GpuBindGroup, GpuBuffer, GpuComputePipeline, GpuDevice, GpuQueue};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use wasm_bindgen::JsValue;

fn set_prop(obj: &js_sys::Object, key: &str, val: &JsValue) {
    let _ = js_sys::Reflect::set(obj, &JsValue::from_str(key), val);
}

fn alloc_gpu_buffer(device: &GpuDevice, byte_size: usize, usage: u32) -> Option<GpuBuffer> {
    let aligned = byte_size.max(16).next_multiple_of(16);
    let desc = js_sys::Object::new();
    set_prop(&desc, "size", &JsValue::from_f64(aligned as f64));
    set_prop(&desc, "usage", &JsValue::from_f64(f64::from(usage)));
    device.create_buffer(&desc).ok()
}

fn build_compute_pipeline(
    device: &GpuDevice,
    label: &str,
    wgsl: &str,
    entry_point: &str,
) -> Option<GpuComputePipeline> {
    let mod_desc = js_sys::Object::new();
    set_prop(&mod_desc, "label", &JsValue::from_str(label));
    set_prop(&mod_desc, "code", &JsValue::from_str(wgsl));
    let shader_mod = device.create_shader_module(&mod_desc).ok()?;
    let stage = js_sys::Object::new();
    set_prop(&stage, "module", shader_mod.as_ref());
    set_prop(&stage, "entryPoint", &JsValue::from_str(entry_point));
    let pipe_desc = js_sys::Object::new();
    set_prop(&pipe_desc, "label", &JsValue::from_str(label));
    set_prop(&pipe_desc, "layout", &JsValue::from_str("auto"));
    set_prop(&pipe_desc, "compute", &stage);
    device.create_compute_pipeline(&pipe_desc).ok()
}

fn build_bind_group(
    device: &GpuDevice,
    pipeline: &GpuComputePipeline,
    bindings: &[&GpuBuffer],
) -> Option<GpuBindGroup> {
    let layout = pipeline.get_bind_group_layout(0).ok()?;
    let entries = js_sys::Array::new();
    for (idx, buf) in bindings.iter().enumerate() {
        let res = js_sys::Object::new();
        set_prop(&res, "buffer", buf.as_ref());
        let entry = js_sys::Object::new();
        set_prop(&entry, "binding", &JsValue::from_f64(idx as f64));
        set_prop(&entry, "resource", &res);
        entries.push(&entry);
    }
    let desc = js_sys::Object::new();
    set_prop(&desc, "layout", &layout);
    set_prop(&desc, "entries", &entries);
    device.create_bind_group(&desc).ok()
}

fn hash_shader_key(wgsl: &str, entry_point: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    wgsl.hash(&mut hasher);
    entry_point.hash(&mut hasher);
    hasher.finish() | 1
}

struct SharedGpuCore {
    step_uniform_buf: GpuBuffer,
    extract_uniform_buf: GpuBuffer,
    pulse_uniform_bufs: [GpuBuffer; MAX_PULSES_PER_SUBMIT],
    dummy_input_buf: GpuBuffer,
    extract_buf: GpuBuffer,
    staging_pair: [GpuBuffer; 2],
    pulse_pipeline: GpuComputePipeline,
    extract_pipeline: GpuComputePipeline,
    u8_scratch_32: js_sys::Uint8Array,
    u8_scratch_48: js_sys::Uint8Array,
}

impl SharedGpuCore {
    fn new(device: &GpuDevice) -> Option<Self> {
        let u_use = GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST;
        let st_use = GPU_BUFFER_USAGE_MAP_READ | GPU_BUFFER_USAGE_COPY_DST;
        let p0 = alloc_gpu_buffer(device, 32, u_use)?;
        let p1 = alloc_gpu_buffer(device, 32, u_use)?;
        let p2 = alloc_gpu_buffer(device, 32, u_use)?;
        let p3 = alloc_gpu_buffer(device, 32, u_use)?;
        Some(Self {
            step_uniform_buf: alloc_gpu_buffer(device, 64, u_use)?,
            extract_uniform_buf: alloc_gpu_buffer(device, 32, u_use)?,
            pulse_uniform_bufs: [p0, p1, p2, p3],
            dummy_input_buf: alloc_gpu_buffer(
                device,
                16,
                GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST,
            )?,
            extract_buf: alloc_gpu_buffer(
                device,
                MAX_STAGING_READBACK_BYTES,
                GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC,
            )?,
            staging_pair: [
                alloc_gpu_buffer(device, MAX_STAGING_READBACK_BYTES, st_use)?,
                alloc_gpu_buffer(device, MAX_STAGING_READBACK_BYTES, st_use)?,
            ],
            pulse_pipeline: build_compute_pipeline(
                device,
                "volumetric_3d_turing_pulse",
                PULSE_COMPUTE_WGSL,
                "cs_pulse",
            )?,
            extract_pipeline: build_compute_pipeline(
                device,
                "volumetric_3d_extract_downsample",
                EXTRACT_DOWNSAMPLE_WGSL,
                "cs_extract",
            )?,
            u8_scratch_32: js_sys::Uint8Array::new_with_length(32),
            u8_scratch_48: js_sys::Uint8Array::new_with_length(48),
        })
    }

    fn write_u8_32(&self, queue: &GpuQueue, dst: &GpuBuffer, bytes: &[u8; 32]) -> Option<()> {
        self.u8_scratch_32.copy_from(bytes);
        queue.write_buffer(dst, 0.0, &self.u8_scratch_32).ok()
    }

    fn write_u8_48(&self, queue: &GpuQueue, dst: &GpuBuffer, bytes: &[u8; 48]) -> Option<()> {
        self.u8_scratch_48.copy_from(bytes);
        queue.write_buffer(dst, 0.0, &self.u8_scratch_48).ok()
    }

    fn destroy_all(&self) {
        let _ = self.step_uniform_buf.destroy();
        let _ = self.extract_uniform_buf.destroy();
        for buf in &self.pulse_uniform_bufs {
            let _ = buf.destroy();
        }
        let _ = self.dummy_input_buf.destroy();
        let _ = self.extract_buf.destroy();
        let _ = self.staging_pair[0].destroy();
        let _ = self.staging_pair[1].destroy();
    }
}

struct PingPongTuringGpu {
    uv_pair: [GpuBuffer; 2],
    cap_bytes: usize,
    dim: usize,
    parity: usize,
    seed_revision: u64,
    step_pipeline_key: u64,
    step_bind_groups: Option<[GpuBindGroup; 2]>,
    pulse_bind_groups: Vec<[GpuBindGroup; 2]>,
    extract_bind_groups: [GpuBindGroup; 2],
}

struct QuantumBasisGpu {
    basis_buf: GpuBuffer,
    cap_bytes: usize,
    dim: usize,
    basis_key: u64,
    step_key: (u64, u64),
    step_bind_group: Option<GpuBindGroup>,
}

struct ScalarFieldGpu {
    field_buf: GpuBuffer,
    cap_bytes: usize,
    generation: u64,
    formula_pipeline_key: u64,
    formula_bind_group: Option<GpuBindGroup>,
    extract_bind_group: GpuBindGroup,
}

struct GenericComputeGpu {
    uniform_buf: GpuBuffer,
    uniform_cap: usize,
    input_buf: GpuBuffer,
    input_cap: usize,
    output_buf: GpuBuffer,
    output_cap: usize,
}

pub(super) struct ResidentGpuWorkspace {
    core: Option<SharedGpuCore>,
    pipeline_cache: Option<(u64, GpuComputePipeline)>,
    turing: Option<PingPongTuringGpu>,
    quantum: Option<QuantumBasisGpu>,
    scalar: Option<ScalarFieldGpu>,
    generic: Option<GenericComputeGpu>,
    next_gen: u64,
}

impl ResidentGpuWorkspace {
    pub(super) const fn new() -> Self {
        Self {
            core: None,
            pipeline_cache: None,
            turing: None,
            quantum: None,
            scalar: None,
            generic: None,
            next_gen: 1,
        }
    }

    pub(super) fn turing_parity(&self) -> usize {
        self.turing.as_ref().map_or(0, |t| t.parity)
    }

    pub(super) fn needs_turing_seed(&self, seed_revision: u64, dim: usize) -> bool {
        self.turing
            .as_ref()
            .is_none_or(|t| t.seed_revision != seed_revision || t.dim != dim)
    }

    pub(super) fn needs_quantum_basis(&self, basis_key: u64, dim: usize) -> bool {
        self.quantum
            .as_ref()
            .is_none_or(|q| q.basis_key != basis_key || q.dim != dim)
    }

    pub(super) fn destroy_all(&mut self) {
        if let Some(turing) = self.turing.take() {
            let _ = turing.uv_pair[0].destroy();
            let _ = turing.uv_pair[1].destroy();
        }
        if let Some(quantum) = self.quantum.take() {
            let _ = quantum.basis_buf.destroy();
        }
        if let Some(scalar) = self.scalar.take() {
            let _ = scalar.field_buf.destroy();
        }
        if let Some(generic) = self.generic.take() {
            let _ = generic.uniform_buf.destroy();
            let _ = generic.input_buf.destroy();
            let _ = generic.output_buf.destroy();
        }
        if let Some(core) = self.core.take() {
            core.destroy_all();
        }
        self.pipeline_cache = None;
    }

    fn ensure_core_and_pipeline(
        &mut self,
        device: &GpuDevice,
        label: &str,
        wgsl: &str,
        entry_point: &str,
    ) -> Option<(u64, GpuComputePipeline)> {
        if self.core.is_none() {
            self.core = Some(SharedGpuCore::new(device)?);
        }
        let key = hash_shader_key(wgsl, entry_point);
        if self.pipeline_cache.as_ref().is_none_or(|(k, _)| *k != key) {
            let p = build_compute_pipeline(device, label, wgsl, entry_point)?;
            self.pipeline_cache = Some((key, p));
        }
        self.pipeline_cache.clone()
    }
}

fn alloc_turing_ping_pong(
    device: &GpuDevice,
    core: &SharedGpuCore,
    req_bytes: usize,
) -> Option<PingPongTuringGpu> {
    let cap = req_bytes.max(16).next_multiple_of(16);
    let usage = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST;
    let b0 = alloc_gpu_buffer(device, cap, usage)?;
    let b1 = alloc_gpu_buffer(device, cap, usage)?;
    let mut pulse_bgs = Vec::with_capacity(MAX_PULSES_PER_SUBMIT);
    for pu in &core.pulse_uniform_bufs {
        pulse_bgs.push([
            build_bind_group(device, &core.pulse_pipeline, &[pu, &b0])?,
            build_bind_group(device, &core.pulse_pipeline, &[pu, &b1])?,
        ]);
    }
    let ext_bgs = [
        build_bind_group(
            device,
            &core.extract_pipeline,
            &[&core.extract_uniform_buf, &b0, &core.extract_buf],
        )?,
        build_bind_group(
            device,
            &core.extract_pipeline,
            &[&core.extract_uniform_buf, &b1, &core.extract_buf],
        )?,
    ];
    Some(PingPongTuringGpu {
        uv_pair: [b0, b1],
        cap_bytes: cap,
        dim: 0,
        parity: 0,
        seed_revision: 0,
        step_pipeline_key: 0,
        step_bind_groups: None,
        pulse_bind_groups: pulse_bgs,
        extract_bind_groups: ext_bgs,
    })
}

fn ensure_turing_buffers(
    slot: &mut Option<PingPongTuringGpu>,
    device: &GpuDevice,
    core: &SharedGpuCore,
    step_pipe: &GpuComputePipeline,
    pipe_key: u64,
    dim: usize,
) -> Option<()> {
    let req_bytes = dim.checked_mul(dim)?.checked_mul(dim)?.checked_mul(8)?;
    if slot.as_ref().is_none_or(|t| t.cap_bytes < req_bytes) {
        if let Some(old) = slot.take() {
            let _ = old.uv_pair[0].destroy();
            let _ = old.uv_pair[1].destroy();
        }
        *slot = Some(alloc_turing_ping_pong(device, core, req_bytes)?);
    }
    let turing = slot.as_mut()?;
    if turing.step_bind_groups.is_none() || turing.step_pipeline_key != pipe_key {
        let bg0 = build_bind_group(
            device,
            step_pipe,
            &[
                &core.step_uniform_buf,
                &turing.uv_pair[0],
                &turing.uv_pair[1],
            ],
        )?;
        let bg1 = build_bind_group(
            device,
            step_pipe,
            &[
                &core.step_uniform_buf,
                &turing.uv_pair[1],
                &turing.uv_pair[0],
            ],
        )?;
        turing.step_bind_groups = Some([bg0, bg1]);
        turing.step_pipeline_key = pipe_key;
    }
    Some(())
}

fn ensure_quantum_basis(
    slot: &mut Option<QuantumBasisGpu>,
    device: &GpuDevice,
    dim: usize,
) -> Option<()> {
    let req = dim.checked_mul(dim)?.checked_mul(dim)?.checked_mul(8)?;
    if slot.as_ref().is_none_or(|q| q.cap_bytes < req) {
        if let Some(old) = slot.take() {
            let _ = old.basis_buf.destroy();
        }
        let cap = req.max(16).next_multiple_of(16);
        let basis_buf = alloc_gpu_buffer(
            device,
            cap,
            GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST,
        )?;
        *slot = Some(QuantumBasisGpu {
            basis_buf,
            cap_bytes: cap,
            dim: 0,
            basis_key: 0,
            step_key: (0, 0),
            step_bind_group: None,
        });
    }
    Some(())
}

fn ensure_scalar_field(
    slot: &mut Option<ScalarFieldGpu>,
    next_gen: &mut u64,
    device: &GpuDevice,
    core: &SharedGpuCore,
    dim: usize,
) -> Option<()> {
    let req = dim.checked_mul(dim)?.checked_mul(dim)?.checked_mul(4)?;
    if slot.as_ref().is_none_or(|s| s.cap_bytes < req) {
        if let Some(old) = slot.take() {
            let _ = old.field_buf.destroy();
        }
        let cap = req.max(16).next_multiple_of(16);
        let field_buf = alloc_gpu_buffer(device, cap, GPU_BUFFER_USAGE_STORAGE)?;
        let extract_bg = build_bind_group(
            device,
            &core.extract_pipeline,
            &[&core.extract_uniform_buf, &field_buf, &core.extract_buf],
        )?;
        let gen_id = *next_gen;
        *next_gen = next_gen.wrapping_add(1);
        *slot = Some(ScalarFieldGpu {
            field_buf,
            cap_bytes: cap,
            generation: gen_id,
            formula_pipeline_key: 0,
            formula_bind_group: None,
            extract_bind_group: extract_bg,
        });
    }
    Some(())
}

fn ensure_generic_buffers(
    slot: &mut Option<GenericComputeGpu>,
    device: &GpuDevice,
    u_bytes: usize,
    in_bytes: usize,
    out_bytes: usize,
) -> Option<()> {
    let realloc = slot.as_ref().is_none_or(|g| {
        g.uniform_cap < u_bytes || g.input_cap < in_bytes || g.output_cap < out_bytes
    });
    if realloc {
        if let Some(old) = slot.take() {
            let _ = old.uniform_buf.destroy();
            let _ = old.input_buf.destroy();
            let _ = old.output_buf.destroy();
        }
        let (u_cap, in_cap, out_cap) = (
            u_bytes.max(16).next_multiple_of(16),
            in_bytes.max(16).next_multiple_of(16),
            out_bytes.max(16).next_multiple_of(16),
        );
        *slot = Some(GenericComputeGpu {
            uniform_buf: alloc_gpu_buffer(
                device,
                u_cap,
                GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST,
            )?,
            uniform_cap: u_cap,
            input_buf: alloc_gpu_buffer(
                device,
                in_cap,
                GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST,
            )?,
            input_cap: in_cap,
            output_buf: alloc_gpu_buffer(
                device,
                out_cap,
                GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC,
            )?,
            output_cap: out_cap,
        });
    }
    Some(())
}
