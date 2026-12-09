//! WebGPU `@compute` WGSL pulse/extraction kernels, uniform encoders, and resident step specs
//! shared between `async_sim::webgpu` and `volumetric_studio::webgpu_runner`.

/// WGSL `@compute @workgroup_size(4, 4, 4)` localized Gaussian activator/inhibitor pulse kernel.
pub const PULSE_COMPUTE_WGSL: &str = "\
struct PulseParams {
    dim: u32,
    rad: i32,
    cx: i32,
    cy: i32,
    cz: i32,
    inv_sigma_sq: f32,
    du_amp: f32,
    dv_amp: f32,
};
@group(0) @binding(0) var<uniform> pulse: PulseParams;
@group(0) @binding(1) var<storage, read_write> state_uv: array<vec2<f32>>;

@compute @workgroup_size(4, 4, 4)
fn cs_pulse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let span = u32(max(2 * pulse.rad + 1, 0));
    if (gid.x >= span || gid.y >= span || gid.z >= span) { return; }
    let dx = i32(gid.x) - pulse.rad;
    let dy = i32(gid.y) - pulse.rad;
    let dz = i32(gid.z) - pulse.rad;
    let vx = pulse.cx + dx;
    let vy = pulse.cy + dy;
    let vz = pulse.cz + dz;
    let d = i32(pulse.dim);
    if (vx < 0 || vx >= d || vy < 0 || vy >= d || vz < 0 || vz >= d) { return; }
    let r2 = f32(dx * dx + dy * dy + dz * dz) * pulse.inv_sigma_sq;
    let env = exp(-0.5 * r2);
    let idx = (u32(vz) * pulse.dim + u32(vy)) * pulse.dim + u32(vx);
    let cur = state_uv[idx];
    state_uv[idx] = clamp(
        cur + vec2<f32>(pulse.du_amp * env, pulse.dv_amp * env),
        vec2<f32>(0.02),
        vec2<f32>(6.0),
    );
}
";

/// WGSL `@compute @workgroup_size(4, 4, 4)` nearest-neighbor extraction downsampling kernel.
pub const EXTRACT_DOWNSAMPLE_WGSL: &str = "\
struct ExtractParams {
    src_dim: u32,
    dst_dim: u32,
    src_stride: u32,
    offset_bias: f32,
    clamp_min: f32,
    clamp_max: f32,
    _pad0: u32,
    _pad1: u32,
};
@group(0) @binding(0) var<uniform> params: ExtractParams;
@group(0) @binding(1) var<storage, read> src_field: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst_field: array<f32>;

fn map_nearest_idx(coord: u32, s_dim: u32, d_dim: u32) -> u32 {
    if (s_dim == d_dim || d_dim < 2u || s_dim < 2u) {
        return min(coord, max(s_dim, 1u) - 1u);
    }
    let sm1 = s_dim - 1u;
    let dm1 = d_dim - 1u;
    let mapped = (2u * coord * sm1 + dm1) / (2u * dm1);
    return min(mapped, sm1);
}

@compute @workgroup_size(4, 4, 4)
fn cs_extract(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d_dim = params.dst_dim;
    if (gid.x >= d_dim || gid.y >= d_dim || gid.z >= d_dim) { return; }
    let s_dim = params.src_dim;
    let sx = map_nearest_idx(gid.x, s_dim, d_dim);
    let sy = map_nearest_idx(gid.y, s_dim, d_dim);
    let sz = map_nearest_idx(gid.z, s_dim, d_dim);
    let s_idx = ((sz * s_dim + sy) * s_dim + sx) * max(params.src_stride, 1u);
    let d_idx = (gid.z * d_dim + gid.y) * d_dim + gid.x;
    let raw = src_field[s_idx] - params.offset_bias;
    let finite_ok = raw == raw && abs(raw) <= 3.4e38;
    dst_field[d_idx] = select(0.0, clamp(raw, params.clamp_min, params.clamp_max), finite_ok);
}
";

/// Lifecycle state of the thin browser [`super::WebGpuComputeDispatcher`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WebGpuDispatcherState {
    /// Adapter/device handshake has not been requested yet.
    Uninitialized,
    /// Asynchronous `navigator.gpu.requestAdapter()` / `requestDevice()` is in flight.
    Initializing,
    /// `GpuAdapter` and `GpuDevice` are active with double-buffered `MAP_READ` staging buffers.
    Ready,
    /// `navigator.gpu` is absent or adapter acquisition failed; callers fall back to CPU/Worker.
    Unavailable,
}

/// Parameters for a single `@compute` kernel dispatch and double-buffered staging readback.
#[derive(Clone, Copy, Debug)]
pub struct WebGpuDispatchSpec<'a> {
    /// Diagnostic label attached to the `GPUShaderModule` and `GPUComputePipeline`.
    pub shader_label: &'static str,
    /// Complete `@compute` WGSL module source.
    pub wgsl_source: &'a str,
    /// Compute entry-point identifier (typically `"cs_main"`).
    pub entry_point: &'static str,
    /// Workgroup counts `[wx, wy, wz]` passed to `dispatchWorkgroups`.
    pub workgroups: [u32; 3],
    /// Uniform block payload written to `@group(0) @binding(0)` (`16`-byte aligned).
    pub uniform_bytes: &'a [u8],
    /// Input `f32` storage slice uploaded to `@group(0) @binding(1)`.
    pub input_f32: &'a [f32],
    /// Number of `f32` scalars expected back from `@group(0) @binding(2)`.
    pub output_len: usize,
}

/// Localized 3D Gaussian activator/inhibitor perturbation applied in-place on GPU `(u, v)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuPulseSpec {
    /// Cubic simulation grid side length (`16..=128`).
    pub dim: u32,
    /// Integer voxel half-width of the local perturbation cube.
    pub rad: i32,
    /// Voxel-space center `[cx, cy, cz]`.
    pub center: [i32; 3],
    /// Reciprocal Gaussian variance `1 / sigma^2`.
    pub inv_sigma_sq: f32,
    /// Activator `u` amplitude (`+0.85`).
    pub du_amp: f32,
    /// Inhibitor `v` amplitude (`-0.25`).
    pub dv_amp: f32,
}

impl GpuPulseSpec {
    /// Packs `self` into the 32-byte `PulseParams` WGSL uniform layout.
    #[must_use]
    pub fn to_uniform_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..4].copy_from_slice(&self.dim.to_le_bytes());
        out[4..8].copy_from_slice(&self.rad.to_le_bytes());
        out[8..12].copy_from_slice(&self.center[0].to_le_bytes());
        out[12..16].copy_from_slice(&self.center[1].to_le_bytes());
        out[16..20].copy_from_slice(&self.center[2].to_le_bytes());
        out[20..24].copy_from_slice(&self.inv_sigma_sq.to_le_bytes());
        out[24..28].copy_from_slice(&self.du_amp.to_le_bytes());
        out[28..32].copy_from_slice(&self.dv_amp.to_le_bytes());
        out
    }

    /// Workgroup counts `[wx, wy, wz]` covering the `(2 * rad + 1)^3` pulse bounding box.
    #[must_use]
    pub const fn workgroups(self) -> [u32; 3] {
        let span = if self.rad > 0 {
            (2 * self.rad + 1) as u32
        } else {
            1
        };
        compute_workgroup_counts([span, span, span], [4, 4, 4])
    }
}

/// Parameters for the `@compute @workgroup_size(4, 4, 4)` WGSL downsampling extraction pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuExtractSpec {
    /// High-resolution source grid side length (`16..=128`).
    pub src_dim: u32,
    /// Extracted destination grid side length (`16..=48`).
    pub dst_dim: u32,
    /// Source `f32` stride per voxel (`2` for interleaved `(u, v)`, `1` for scalar fields).
    pub src_stride: u32,
    /// Subtracted steady-state offset (`turing_a + turing_b` for Turing, `0.0` otherwise).
    pub offset_bias: f32,
    /// Minimum finite scalar clamp applied during extraction.
    pub clamp_min: f32,
    /// Maximum finite scalar clamp applied during extraction.
    pub clamp_max: f32,
}

impl GpuExtractSpec {
    /// Packs `self` into the 32-byte 16-byte-aligned `ExtractParams` WGSL uniform layout.
    #[must_use]
    pub fn to_uniform_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..4].copy_from_slice(&self.src_dim.to_le_bytes());
        out[4..8].copy_from_slice(&self.dst_dim.to_le_bytes());
        out[8..12].copy_from_slice(&self.src_stride.to_le_bytes());
        out[12..16].copy_from_slice(&self.offset_bias.to_le_bytes());
        out[16..20].copy_from_slice(&self.clamp_min.to_le_bytes());
        out[20..24].copy_from_slice(&self.clamp_max.to_le_bytes());
        out
    }

    /// Extracted scalar count (`dst_dim^3`, capped at `110,592`).
    #[must_use]
    pub const fn output_scalars(self) -> usize {
        let d = self.dst_dim as usize;
        d.saturating_mul(d).saturating_mul(d)
    }

    /// Extracted byte payload (`dst_dim^3 * 4`, capped at `442,368` bytes).
    #[must_use]
    pub const fn output_bytes(self) -> usize {
        self.output_scalars().saturating_mul(4)
    }

    /// Workgroup counts `[wx, wy, wz]` for `@workgroup_size(4, 4, 4)` extraction.
    #[must_use]
    pub const fn workgroups(self) -> [u32; 3] {
        compute_workgroup_counts([self.dst_dim, self.dst_dim, self.dst_dim], [4, 4, 4])
    }
}

/// GPU-resident 3D Turing ping-pong dispatch with optional seed upload, WGSL pulses, and extraction.
#[derive(Clone, Copy, Debug)]
pub struct WebGpuTuringStepSpec<'a> {
    /// Diagnostic label for the Turing `@compute` shader module and pipeline.
    pub shader_label: &'static str,
    /// Standalone `@compute @workgroup_size(4, 4, 4)` Turing WGSL source.
    pub wgsl_source: &'a str,
    /// High-resolution cubic simulation dimension (`16..=128`).
    pub dim: usize,
    /// When `true`, encodes one PDE step alternating `state_in` and `state_out` bind groups.
    pub advance_time: bool,
    /// 32-byte `TuringParams` uniform payload.
    pub uniform_bytes: &'a [u8; 32],
    /// Monotonic seed revision; full `(u, v)` upload occurs only when revision changes.
    pub seed_revision: u64,
    /// Interleaved `(u, v)` seed slice provided only when `needs_turing_seed` is `true`.
    pub seed_uv: Option<&'a [f32]>,
    /// Localized WGSL activator pulses applied prior to stepping/extraction.
    pub pulses: &'a [GpuPulseSpec],
    /// Second-pass WGSL extraction downsampling parameters (`<= 48^3`).
    pub extract: GpuExtractSpec,
}

/// GPU-resident 3D hydrogenic orbital dispatch caching `psi_basis` on `GpuDevice` by `basis_key`.
#[derive(Clone, Copy, Debug)]
pub struct WebGpuQuantumStepSpec<'a> {
    /// Diagnostic label for the quantum `@compute` shader module and pipeline.
    pub shader_label: &'static str,
    /// Standalone `@compute @workgroup_size(4, 4, 4)` quantum WGSL source.
    pub wgsl_source: &'a str,
    /// High-resolution cubic simulation dimension (`16..=128`).
    pub dim: usize,
    /// 32-byte `OrbitalParams` uniform payload.
    pub uniform_bytes: &'a [u8; 32],
    /// Non-zero structural hash of `quantum_key`.
    pub basis_key: u64,
    /// Interleaved `(psi_1, psi_2)` basis uploaded only when `needs_quantum_basis` is `true`.
    pub basis_uv: Option<&'a [f32]>,
    /// Second-pass WGSL extraction downsampling parameters (`<= 48^3`).
    pub extract: GpuExtractSpec,
}

/// GPU-resident 3D implicit CAD / custom AST dispatch with WGSL extraction downsampling.
#[derive(Clone, Copy, Debug)]
pub struct WebGpuFormulaStepSpec<'a> {
    /// Diagnostic label for the formula `@compute` shader module and pipeline.
    pub shader_label: &'static str,
    /// Standalone `@compute @workgroup_size(4, 4, 4)` formula WGSL source.
    pub wgsl_source: &'a str,
    /// High-resolution cubic evaluation dimension (`16..=128`).
    pub dim: usize,
    /// 48-byte `VolumeComputeUniforms` payload.
    pub uniform_bytes: &'a [u8; 48],
    /// Second-pass WGSL extraction downsampling parameters (`<= 48^3`).
    pub extract: GpuExtractSpec,
}

/// Computes `ceil(dim / tile)` workgroup counts along each 3D axis (`>= 1`).
#[must_use]
#[oxidizemath::verified_engine::verified]
pub const fn compute_workgroup_counts(dims: [u32; 3], workgroup_size: [u32; 3]) -> [u32; 3] {
    let wx = workgroup_size[0];
    let wy = workgroup_size[1];
    let wz = workgroup_size[2];
    if wx == 0 || wy == 0 || wz == 0 {
        return [1, 1, 1];
    }
    let dx = if dims[0] == 0 { 1 } else { dims[0] };
    let dy = if dims[1] == 0 { 1 } else { dims[1] };
    let dz = if dims[2] == 0 { 1 } else { dims[2] };
    [dx.div_ceil(wx), dy.div_ceil(wy), dz.div_ceil(wz)]
}
