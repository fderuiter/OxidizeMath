//! Uniform packing, conditional seed/basis staging, resident `WebGpuComputeDispatcher` submission
//! helpers, and nearest-neighbor downsampling across all four [`FieldSourceMode`] kernels.

use super::super::compute_wgsl::build_volumetric_compute_wgsl;
use super::super::state::{FieldSourceMode, QuantumObservableChoice, VolumetricStudioConfig};
use super::webgpu_buffers::build_extract_spec;
use super::{ComputeBackend, WebGpuAdapterStatus, WebGpuVolumetricRunner};
use crate::async_sim::webgpu::{
    WebGpuDispatcherState, WebGpuFormulaStepSpec, WebGpuQuantumStepSpec, WebGpuTuringStepSpec,
};
use crate::math_commons::math_kernel::types::flatten_3d_index;
use oxidizemath::cs::geometry::isosurface::{Point3D, VoxelGrid};
use oxidizemath::physics::quantum::{
    HydrogenicSuperposition3D, OrbitalQuantumNumbers, QuantumFieldObservable,
};

/// Packs the 32-byte `TuringParams` uniform block matching `emit_turing_3d_compute_wgsl`.
#[must_use]
pub(super) fn pack_turing_uniform_bytes(dim: usize, cfg: &VolumetricStudioConfig) -> [u8; 32] {
    let d32 = dim as u32;
    let mut out = [0u8; 32];
    out[0..4].copy_from_slice(&d32.to_le_bytes());
    out[4..8].copy_from_slice(&d32.to_le_bytes());
    out[8..12].copy_from_slice(&d32.to_le_bytes());
    out[12..16].copy_from_slice(&(cfg.turing_dt as f32).to_le_bytes());
    out[16..20].copy_from_slice(&(cfg.turing_du as f32).to_le_bytes());
    out[20..24].copy_from_slice(&(cfg.turing_dv as f32).to_le_bytes());
    out[24..28].copy_from_slice(&(cfg.turing_a as f32).to_le_bytes());
    out[28..32].copy_from_slice(&(cfg.turing_b as f32).to_le_bytes());
    out
}

/// Packs the 32-byte `OrbitalParams` uniform block matching `emit_quantum_3d_compute_wgsl`.
#[must_use]
pub(super) fn pack_orbital_uniform_bytes(
    dim: usize,
    elapsed_time: f64,
    cfg: &VolumetricStudioConfig,
) -> [u8; 32] {
    let d32 = dim as u32;
    let prob = u32::from(cfg.observable == QuantumObservableChoice::ProbabilityDensity);
    let mut out = [0u8; 32];
    out[0..4].copy_from_slice(&d32.to_le_bytes());
    out[4..8].copy_from_slice(&d32.to_le_bytes());
    out[8..12].copy_from_slice(&d32.to_le_bytes());
    out[12..16].copy_from_slice(&(elapsed_time as f32).to_le_bytes());
    out[16..20].copy_from_slice(&(cfg.physical_quantum_extent() as f32).to_le_bytes());
    out[20..24].copy_from_slice(&(cfg.superposition_mix as f32).to_le_bytes());
    out[24..28].copy_from_slice(&(cfg.relative_phase as f32).to_le_bytes());
    out[28..32].copy_from_slice(&prob.to_le_bytes());
    out
}

/// Packs the 48-byte `VolumeComputeUniforms` block matching `emit_wgsl_3d_compute_kernel`.
#[must_use]
pub(super) fn pack_volume_ast_uniform_bytes(dim: usize) -> [u8; 48] {
    let d32 = dim as u32;
    let mut out = [0u8; 48];
    out[0..4].copy_from_slice(&d32.to_le_bytes());
    out[4..8].copy_from_slice(&d32.to_le_bytes());
    out[8..12].copy_from_slice(&d32.to_le_bytes());
    out
}

/// Interleaves `u` and `v` scalar slices into `dst` (`[u0, v0, u1, v1, ...]`) without reallocating.
#[oxidizemath::verified_engine::verified]
pub(super) fn interleave_uv_into(u: &[f32], v: &[f32], dst: &mut [f32]) {
    let n = u.len().min(v.len()).min(dst.len() / 2);
    for i in 0..n {
        dst[2 * i] = u[i];
        dst[2 * i + 1] = v[i];
    }
}

/// De-interleaves `src` (`[u0, v0, u1, v1, ...]`) back into `u` and `v` slices without reallocating.
#[cfg(test)]
pub(super) fn deinterleave_uv_into(src: &[f32], u: &mut [f32], v: &mut [f32]) {
    let n = u.len().min(v.len()).min(src.len() / 2);
    for i in 0..n {
        u[i] = src[2 * i];
        v[i] = src[2 * i + 1];
    }
}

impl WebGpuVolumetricRunner {
    /// Returns `true` when browser WebGPU is absent, failed initialization, or retired after a fault.
    #[must_use]
    pub fn is_webgpu_unavailable(&self) -> bool {
        self.adapter_status == WebGpuAdapterStatus::BrowserWorkerFallback
            || (self.adapter_status == WebGpuAdapterStatus::NavigatorGpuAvailable
                && self.gpu_dispatcher.state() == WebGpuDispatcherState::Unavailable)
            || self.gpu_dispatcher.is_retired()
    }

    /// Returns `true` when WebGPU failed or retired and the studio is operating in CPU fallback.
    #[must_use]
    pub fn is_cpu_fallback_active(&self) -> bool {
        self.gpu_dispatcher.is_retired()
            || (self.adapter_status == WebGpuAdapterStatus::NavigatorGpuAvailable
                && self.gpu_dispatcher.state() == WebGpuDispatcherState::Unavailable)
    }

    /// Human-readable fault reason when WebGPU failed initialization or retired from `Ready`.
    #[must_use]
    pub fn fallback_reason(&self) -> Option<String> {
        if !self.is_cpu_fallback_active() {
            return None;
        }
        Some(
            self.gpu_dispatcher
                .fault_reason()
                .unwrap_or_else(|| "WebGPU device lost".to_string()),
        )
    }

    /// HUD and sidebar backend label reflecting retired/failed WebGPU fallback state.
    #[must_use]
    pub fn hud_backend_label(&self, backend: ComputeBackend) -> &'static str {
        if self.is_cpu_fallback_active() {
            "CPU Fallback"
        } else {
            self.adapter_status.hud_backend_label(backend)
        }
    }

    /// Clamps `cfg` down to `<= 48^3` `CpuZeroAlloc` stepping when WebGPU is unavailable or retired.
    pub fn enforce_navigator_gpu_fallback(&self, cfg: &mut VolumetricStudioConfig) -> bool {
        if self.is_webgpu_unavailable() && cfg.compute_backend == ComputeBackend::WebGpuCompute {
            cfg.compute_backend = ComputeBackend::CpuZeroAlloc;
            cfg.clamp_in_place();
            return true;
        }
        false
    }

    pub(super) fn try_dispatch_turing_gpu(
        &mut self,
        cfg: &VolumetricStudioConfig,
        dim: usize,
        ext_dim: usize,
        advance_time: bool,
    ) -> bool {
        if self.adapter_status != WebGpuAdapterStatus::NavigatorGpuAvailable {
            return false;
        }
        let Ok(wgsl) = build_volumetric_compute_wgsl(cfg) else {
            return false;
        };
        let rev = self.seed_revision();
        let needs_seed = self.gpu_dispatcher.needs_turing_seed(rev, dim);
        let pair_len = dim * dim * dim * 2;
        if needs_seed {
            if self.uv_staging.len() != pair_len {
                self.uv_staging.resize(pair_len, 0.0);
            }
            if self.seed_tracker.needs_staging_interleave() {
                interleave_uv_into(&self.u_buf, &self.v_buf, &mut self.uv_staging);
                self.seed_tracker.mark_staged();
            }
        }
        let u_bytes = pack_turing_uniform_bytes(dim, cfg);
        let extract = build_extract_spec(FieldSourceMode::TuringMorphogenesis, dim, ext_dim, cfg);
        let seed_uv = if needs_seed {
            self.uv_staging.get(..pair_len)
        } else {
            None
        };
        let ok = self
            .gpu_dispatcher
            .submit_turing_resident(WebGpuTuringStepSpec {
                shader_label: "volumetric_3d_turing_compute",
                wgsl_source: &wgsl,
                dim,
                advance_time,
                uniform_bytes: &u_bytes,
                seed_revision: rev,
                seed_uv,
                pulses: &self.pending_pulses,
                extract,
            });
        if ok {
            self.pending_pulses.clear();
            self.pending_gpu_extract = Some((ext_dim, FieldSourceMode::TuringMorphogenesis));
        }
        ok
    }

    pub(super) fn try_dispatch_quantum_gpu(
        &mut self,
        cfg: &VolumetricStudioConfig,
        dim: usize,
        ext_dim: usize,
        elapsed_time: f64,
    ) -> bool {
        let pair_len = dim * dim * dim * 2;
        if self.adapter_status != WebGpuAdapterStatus::NavigatorGpuAvailable
            || self.quantum_basis_uv.len() != pair_len
        {
            return false;
        }
        let Ok(wgsl) = build_volumetric_compute_wgsl(cfg) else {
            return false;
        };
        let basis_key = self.cached_quantum_basis_key();
        let needs_basis = self.gpu_dispatcher.needs_quantum_basis(basis_key, dim);
        let u_bytes = pack_orbital_uniform_bytes(dim, elapsed_time, cfg);
        let extract = build_extract_spec(FieldSourceMode::QuantumSuperposition, dim, ext_dim, cfg);
        let basis_uv = if needs_basis {
            self.quantum_basis_uv.get(..pair_len)
        } else {
            None
        };
        let ok = self
            .gpu_dispatcher
            .submit_quantum_resident(WebGpuQuantumStepSpec {
                shader_label: "volumetric_3d_quantum_compute",
                wgsl_source: &wgsl,
                dim,
                uniform_bytes: &u_bytes,
                basis_key,
                basis_uv,
                extract,
            });
        if ok {
            self.pending_gpu_extract = Some((ext_dim, FieldSourceMode::QuantumSuperposition));
        }
        ok
    }

    pub(super) fn try_dispatch_formula_gpu(
        &mut self,
        cfg: &VolumetricStudioConfig,
        dim: usize,
        ext_dim: usize,
    ) -> bool {
        if self.adapter_status != WebGpuAdapterStatus::NavigatorGpuAvailable {
            return false;
        }
        let Ok(wgsl) = build_volumetric_compute_wgsl(cfg) else {
            return false;
        };
        let label = if cfg.source == FieldSourceMode::CustomImplicit {
            "volumetric_3d_implicit_cad_compute"
        } else {
            "volumetric_3d_ast_compute"
        };
        let u_bytes = pack_volume_ast_uniform_bytes(dim);
        let extract = build_extract_spec(cfg.source, dim, ext_dim, cfg);
        let ok = self
            .gpu_dispatcher
            .submit_formula_resident(WebGpuFormulaStepSpec {
                shader_label: label,
                wgsl_source: &wgsl,
                dim,
                uniform_bytes: &u_bytes,
                extract,
            });
        if ok {
            self.pending_gpu_extract = Some((ext_dim, cfg.source));
        }
        ok
    }

    pub(super) fn sync_and_step_quantum_basis(
        &mut self,
        cfg: &VolumetricStudioConfig,
        dim: usize,
        advance_time: bool,
    ) -> (bool, f64) {
        let key = (
            [cfg.n1, cfg.l1, cfg.n2, cfg.l2],
            [cfg.m1, cfg.m2],
            dim,
            cfg.quantum_dt.to_bits(),
        );
        let mut rebuilt = false;
        if self.quantum_hi.is_none() || self.quantum_key != key {
            let q1 = OrbitalQuantumNumbers::clamped(cfg.n1, cfg.l1, cfg.m1);
            let q2 = OrbitalQuantumNumbers::clamped(cfg.n2, cfg.l2, cfg.m2);
            let mut q = HydrogenicSuperposition3D::new(
                q1,
                q2,
                dim,
                dim,
                cfg.physical_quantum_extent(),
                cfg.quantum_dt,
            );
            let total = dim * dim * dim;
            self.u_scratch.resize(total, 0.0);
            self.v_scratch.resize(total, 0.0);
            self.quantum_basis_uv.resize(total * 2, 0.0);
            q.set_superposition(0.0, 0.0);
            q.write_field_into(
                QuantumFieldObservable::SignedRealWavefunction,
                &mut self.u_scratch,
            );
            q.set_superposition(1.0, 0.0);
            q.write_field_into(
                QuantumFieldObservable::SignedRealWavefunction,
                &mut self.v_scratch,
            );
            interleave_uv_into(&self.u_scratch, &self.v_scratch, &mut self.quantum_basis_uv);
            q.set_superposition(cfg.superposition_mix, cfg.relative_phase);
            self.quantum_hi = Some(q);
            self.quantum_key = key;
            rebuilt = true;
        }
        let mut elapsed = 0.0;
        if let Some(q) = &mut self.quantum_hi {
            if !advance_time {
                q.set_superposition(cfg.superposition_mix, cfg.relative_phase);
            } else {
                q.step_in_place();
            }
            elapsed = q.elapsed_time();
        }
        (rebuilt, elapsed)
    }
}

pub(super) fn seed_gyroid_buffers_f32(dim: usize, a: f32, b: f32, u: &mut [f32], v: &mut [f32]) {
    let u0 = a + b;
    let v0 = b / (u0 * u0).max(1e-4);
    let scale = std::f32::consts::TAU / (dim.max(2) as f32);
    for z in 0..dim {
        let zf = (z as f32) * scale;
        for y in 0..dim {
            let yf = (y as f32) * scale;
            for x in 0..dim {
                let xf = (x as f32) * scale;
                let g = xf.sin() * yf.cos() + yf.sin() * zf.cos() + zf.sin() * xf.cos();
                let idx = flatten_3d_index(x, y, z, dim, dim);
                u[idx] = (u0 + 0.18 * g).clamp(0.05, 8.0);
                v[idx] = (v0 - 0.12 * g).clamp(0.05, 8.0);
            }
        }
    }
}

/// Copies `src` directly when dimensions match, or downsamples `src` (`<= 128^3`) into `dst` (`48^3`)
/// with zero heap allocations.
pub fn downsample_or_copy(src: &VoxelGrid, dst: &mut VoxelGrid) {
    let s_dim = src.width();
    let d_dim = dst.width();
    if s_dim == d_dim && src.data().len() == dst.data().len() {
        dst.data_mut().copy_from_slice(src.data());
        return;
    }
    if s_dim < 2 || d_dim < 2 {
        return;
    }
    let ratio = ((s_dim - 1) as f64) / ((d_dim - 1) as f64);
    let src_slice = src.data();
    let dst_slice = dst.data_mut();
    for z in 0..d_dim {
        let sz = (((z as f64) * ratio).round() as usize).min(s_dim - 1);
        for y in 0..d_dim {
            let sy = (((y as f64) * ratio).round() as usize).min(s_dim - 1);
            for x in 0..d_dim {
                let sx = (((x as f64) * ratio).round() as usize).min(s_dim - 1);
                let s_idx = flatten_3d_index(sx, sy, sz, s_dim, s_dim);
                let d_idx = flatten_3d_index(x, y, z, d_dim, d_dim);
                dst_slice[d_idx] = src_slice[s_idx];
            }
        }
    }
}

pub(super) fn step_and_origin(dim: usize, ext: [f64; 3]) -> (Point3D, Point3D) {
    let s = 2.0 / ((dim.max(2) - 1) as f64);
    let step = Point3D::new(
        (ext[0] * s) as f32,
        (ext[1] * s) as f32,
        (ext[2] * s) as f32,
    );
    let orig = Point3D::new(-(ext[0] as f32), -(ext[1] as f32), -(ext[2] as f32));
    (step, orig)
}

pub(super) fn reconfigure_extract_grid(
    extract_grid: &mut VoxelGrid,
    ext_dim: usize,
    half_ext: [f64; 3],
) {
    let (ext_step, ext_orig) = step_and_origin(ext_dim, half_ext);
    let _ = extract_grid.reconfigure_in_place((ext_dim, ext_dim, ext_dim), ext_step, ext_orig);
}
