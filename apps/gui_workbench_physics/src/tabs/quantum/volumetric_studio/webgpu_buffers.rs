//! Seed-revision tracking, `quantum_key` hashing, localized WGSL activator pulse builders,
//! and WGSL `cs_extract` downsampling specification helpers for [`super::WebGpuVolumetricRunner`].
// [cite:isosurface_extraction]
// [cite:quantum_mechanics]

use super::super::state::{FieldSourceMode, VolumetricStudioConfig, STUDIO_VIEWPORT_EXTENT};
use crate::async_sim::webgpu::{GpuExtractSpec, GpuPulseSpec, MAX_PULSES_PER_SUBMIT};
use crate::math_commons::math_kernel::types::flatten_3d_index;
use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// Execution backend selected in `VolumetricStudioConfig`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeBackend {
    /// Pre-allocated CPU zero-allocation workspace (`16^3..=48^3`).
    #[default]
    CpuZeroAlloc,
    /// High-resolution WebGPU `@compute` / Web Worker volumetric pipeline (`16^3..=128^3`).
    WebGpuCompute,
}

impl ComputeBackend {
    /// Serde predicate omitting default `cpu_zero_alloc` to preserve backward-compatible preset bytes.
    #[must_use]
    pub const fn is_cpu_default(&self) -> bool {
        matches!(self, Self::CpuZeroAlloc)
    }

    /// Human-readable UI toggle label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::CpuZeroAlloc => "CPU Zero-Alloc",
            Self::WebGpuCompute => "WebGPU Compute",
        }
    }
}

/// Probed WebGPU adapter status in the active browser or native runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WebGpuAdapterStatus {
    /// Browser exposes `navigator.gpu` (`GPU` object available).
    NavigatorGpuAvailable,
    /// Browser lacks `navigator.gpu`; falls back cleanly to off-thread `VolumetricWorkerBridge`.
    BrowserWorkerFallback,
    /// Native desktop host using background `VolumetricWorkerBridge` + SIMD slice stepping.
    #[cfg(not(target_arch = "wasm32"))]
    NativeHostWorker,
}

impl WebGpuAdapterStatus {
    /// Maps a `navigator.gpu` presence boolean to the corresponding browser adapter status.
    #[must_use]
    pub const fn from_browser_probe(has_gpu: bool) -> Self {
        if has_gpu {
            Self::NavigatorGpuAvailable
        } else {
            Self::BrowserWorkerFallback
        }
    }

    /// Short HUD telemetry tag paired with [`ComputeBackend`].
    #[must_use]
    pub const fn hud_backend_label(self, backend: ComputeBackend) -> &'static str {
        match (backend, self) {
            (ComputeBackend::CpuZeroAlloc, _) => "CPU",
            (ComputeBackend::WebGpuCompute, Self::NavigatorGpuAvailable) => "WebGPU",
            (ComputeBackend::WebGpuCompute, Self::BrowserWorkerFallback) => "WebGPU/Worker",
            #[cfg(not(target_arch = "wasm32"))]
            (ComputeBackend::WebGpuCompute, Self::NativeHostWorker) => "WebGPU/Sim",
        }
    }
}

/// Probes `navigator.gpu` availability on `wasm32` without requiring unstable `web-sys` flags.
#[must_use]
#[oxidizemath::verified_engine::verified]
pub fn probe_webgpu_adapter_status() -> WebGpuAdapterStatus {
    #[cfg(target_arch = "wasm32")]
    {
        WebGpuAdapterStatus::from_browser_probe(
            crate::async_sim::webgpu::WebGpuComputeDispatcher::has_navigator_gpu(),
        )
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        match std::env::var("OXIDIZE_FORCE_WEBGPU_PROBE").ok().as_deref() {
            Some("gpu") => WebGpuAdapterStatus::from_browser_probe(true),
            Some("worker") => WebGpuAdapterStatus::from_browser_probe(false),
            _ => WebGpuAdapterStatus::NativeHostWorker,
        }
    }
}

/// Viewport mouse navigation gesture mode selected in the top-left HUD pill.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ViewportNavMode {
    /// Left-drag orbits camera yaw/pitch.
    #[default]
    Orbit,
    /// Drag pans camera in screen plane.
    Pan,
    /// Drag/scroll zooms camera.
    Zoom,
}

/// Tracks monotonic Turing seed revisions across initial seeding, resets, mode switches, and resizes.
#[derive(Clone, Debug, Default)]
pub(super) struct SeedRevisionTracker {
    seed_revision: u64,
    seeded_revision: u64,
    staged_uv_revision: u64,
    last_source: Option<FieldSourceMode>,
    last_target_dim: usize,
}

/// Generation-stamped finiteness cache for `WebGpuVolumetricRunner::high_res_grid`.
#[derive(Clone, Copy, Debug)]
pub(super) struct HighResFinitenessCache {
    high_res_grid_finite: bool,
    generation: u64,
    #[cfg(all(test, not(target_arch = "wasm32")))]
    scan_count: u64,
}

impl Default for HighResFinitenessCache {
    fn default() -> Self {
        Self {
            high_res_grid_finite: true,
            generation: 0,
            #[cfg(all(test, not(target_arch = "wasm32")))]
            scan_count: 0,
        }
    }
}

impl HighResFinitenessCache {
    #[must_use]
    pub(super) const fn is_finite(&self) -> bool {
        self.high_res_grid_finite
    }

    #[must_use]
    pub(super) const fn generation(&self) -> u64 {
        self.generation
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    #[must_use]
    pub(super) const fn scan_count(&self) -> u64 {
        self.scan_count
    }

    pub(super) fn record_known(&mut self, finite: bool) {
        self.high_res_grid_finite = finite;
        self.generation = self.generation.wrapping_add(1).max(1);
    }

    pub(super) fn recompute_from_grid(
        &mut self,
        grid: Option<&oxidizemath::cs::geometry::isosurface::VoxelGrid>,
    ) -> bool {
        let finite = match grid {
            Some(g) => {
                #[cfg(all(test, not(target_arch = "wasm32")))]
                {
                    self.scan_count = self.scan_count.saturating_add(1);
                }
                g.data().iter().all(|v| v.is_finite())
            }
            None => true,
        };
        self.record_known(finite);
        finite
    }
}

impl SeedRevisionTracker {
    #[must_use]
    pub(super) const fn revision(&self) -> u64 {
        self.seed_revision
    }

    pub(super) fn on_reset(&mut self) {
        self.seed_revision = self.seed_revision.wrapping_add(1).max(1);
    }

    pub(super) fn on_config_sync(&mut self, source: FieldSourceMode, target_dim: usize) -> bool {
        let mode_changed = self.last_source.is_some_and(|prev| prev != source);
        let dim_changed = self.last_target_dim != 0 && self.last_target_dim != target_dim;
        self.last_source = Some(source);
        self.last_target_dim = target_dim;
        if mode_changed || dim_changed {
            self.seed_revision = self.seed_revision.wrapping_add(1).max(1);
            return true;
        }
        false
    }

    pub(super) fn record_gyroid_seed(&mut self) -> u64 {
        if self.seed_revision == self.seeded_revision {
            self.seed_revision = self.seed_revision.wrapping_add(1).max(1);
        }
        self.seeded_revision = self.seed_revision;
        self.seed_revision
    }

    #[must_use]
    pub(super) const fn needs_staging_interleave(&self) -> bool {
        self.staged_uv_revision != self.seed_revision || self.seed_revision == 0
    }

    pub(super) fn mark_staged(&mut self) {
        self.staged_uv_revision = self.seed_revision;
    }
}

/// Computes a non-zero `u64` cache key for GPU-resident `quantum_basis_uv` storage buffers.
#[must_use]
pub(super) fn hash_quantum_basis_key(key: &([u32; 4], [i32; 2], usize, u64)) -> u64 {
    if key.2 == 0 {
        return 0;
    }
    let mut hasher = DefaultHasher::new();
    key.hash(&mut hasher);
    hasher.finish() | 1
}

/// Builds a [`GpuPulseSpec`] matching `PULSE_COMPUTE_WGSL` (`cs_pulse`) at `world_pt`.
#[must_use]
pub(super) fn build_turing_pulse_spec(dim: usize, world_pt: [f64; 3]) -> GpuPulseSpec {
    let clamped_dim = dim.max(2);
    let to_idx = |c: f64| -> i32 {
        (((c + STUDIO_VIEWPORT_EXTENT) / (2.0 * STUDIO_VIEWPORT_EXTENT))
            * ((clamped_dim - 1) as f64))
            .round()
            .clamp(0.0, (clamped_dim - 1) as f64) as i32
    };
    let rad = ((clamped_dim / 7) as i32).clamp(2, 18);
    let sigma_sq = ((rad as f32) * 0.65).powi(2).max(0.5);
    GpuPulseSpec {
        dim: clamped_dim as u32,
        rad,
        center: [
            to_idx(world_pt[0]),
            to_idx(world_pt[1]),
            to_idx(world_pt[2]),
        ],
        inv_sigma_sq: 1.0 / sigma_sq,
        du_amp: 0.85,
        dv_amp: -0.25,
    }
}

/// Appends `spec` to the bounded pulse queue (`<= MAX_PULSES_PER_SUBMIT`) without heap growth.
pub(super) fn enqueue_bounded_pulse(queue: &mut Vec<GpuPulseSpec>, spec: GpuPulseSpec) {
    if queue.len() >= MAX_PULSES_PER_SUBMIT {
        queue.remove(0);
    }
    queue.push(spec);
}

/// Applies `spec` to host/worker fallback `(u, v)` slices using the exact `cs_pulse` formula.
pub(super) fn apply_pulse_to_uv_slices(spec: GpuPulseSpec, u: &mut [f32], v: &mut [f32]) {
    let dim = spec.dim as usize;
    let total = dim.saturating_mul(dim).saturating_mul(dim);
    if dim < 2 || u.len() < total || v.len() < total {
        return;
    }
    let d_i32 = spec.dim as i32;
    for dz in -spec.rad..=spec.rad {
        let vz = spec.center[2] + dz;
        if vz < 0 || vz >= d_i32 {
            continue;
        }
        for dy in -spec.rad..=spec.rad {
            let vy = spec.center[1] + dy;
            if vy < 0 || vy >= d_i32 {
                continue;
            }
            for dx in -spec.rad..=spec.rad {
                let vx = spec.center[0] + dx;
                if vx < 0 || vx >= d_i32 {
                    continue;
                }
                let r2 = ((dx * dx + dy * dy + dz * dz) as f32) * spec.inv_sigma_sq;
                let env = (-0.5 * r2).exp();
                let idx = flatten_3d_index(vx as usize, vy as usize, vz as usize, dim, dim);
                u[idx] = (u[idx] + spec.du_amp * env).clamp(0.02, 6.0);
                v[idx] = (v[idx] + spec.dv_amp * env).clamp(0.02, 6.0);
            }
        }
    }
}

/// Builds the second-pass [`GpuExtractSpec`] matching `EXTRACT_DOWNSAMPLE_WGSL` (`cs_extract`).
#[must_use]
pub(super) fn build_extract_spec(
    source: FieldSourceMode,
    src_dim: usize,
    dst_dim: usize,
    cfg: &VolumetricStudioConfig,
) -> GpuExtractSpec {
    let (src_stride, offset_bias, clamp_min, clamp_max) = match source {
        FieldSourceMode::TuringMorphogenesis => {
            (2, (cfg.turing_a + cfg.turing_b) as f32, -3.4e38, 3.4e38)
        }
        FieldSourceMode::QuantumSuperposition => (1, 0.0, -3.4e38, 3.4e38),
        FieldSourceMode::CustomImplicit => (1, 0.0, -1.0e4, 1.0e4),
        FieldSourceMode::CustomImplicitAst => (1, 0.0, -500.0, 500.0),
    };
    GpuExtractSpec {
        src_dim: src_dim as u32,
        dst_dim: dst_dim as u32,
        src_stride,
        offset_bias,
        clamp_min,
        clamp_max,
    }
}

/// Exact integer nearest-neighbor coordinate mapping executed in `EXTRACT_DOWNSAMPLE_WGSL`.
#[cfg(test)]
#[must_use]
pub(super) const fn map_nearest_index_wgsl(coord: u32, s_dim: u32, d_dim: u32) -> u32 {
    if s_dim == d_dim || d_dim < 2 || s_dim < 2 {
        let cap = if s_dim > 0 { s_dim - 1 } else { 0 };
        return if coord < cap { coord } else { cap };
    }
    let sm1 = s_dim - 1;
    let dm1 = d_dim - 1;
    let mapped = (2 * coord * sm1 + dm1) / (2 * dm1);
    if mapped < sm1 {
        mapped
    } else {
        sm1
    }
}

/// Software mirror of `EXTRACT_DOWNSAMPLE_WGSL` (`cs_extract`) used to verify `1e-5` GPU/CPU parity.
#[cfg(test)]
pub(super) fn simulate_wgsl_extract_into(
    src_field: &[f32],
    spec: GpuExtractSpec,
    dst_field: &mut [f32],
) {
    let s_dim = spec.src_dim;
    let d_dim = spec.dst_dim;
    let stride = spec.src_stride.max(1) as usize;
    for gz in 0..d_dim {
        let sz = map_nearest_index_wgsl(gz, s_dim, d_dim) as usize;
        for gy in 0..d_dim {
            let sy = map_nearest_index_wgsl(gy, s_dim, d_dim) as usize;
            for gx in 0..d_dim {
                let sx = map_nearest_index_wgsl(gx, s_dim, d_dim) as usize;
                let s_idx = flatten_3d_index(sx, sy, sz, s_dim as usize, s_dim as usize) * stride;
                let d_idx = flatten_3d_index(
                    gx as usize,
                    gy as usize,
                    gz as usize,
                    d_dim as usize,
                    d_dim as usize,
                );
                let raw = src_field[s_idx] - spec.offset_bias;
                let finite_ok = !raw.is_nan() && raw.abs() <= 3.4e38;
                dst_field[d_idx] = if finite_ok {
                    raw.clamp(spec.clamp_min, spec.clamp_max)
                } else {
                    0.0
                };
            }
        }
    }
}
