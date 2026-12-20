//! `128^3` (`2,097,152`-voxel) WebGPU compute & off-main-thread Web Worker volumetric runner
//! with GPU-resident ping-pong/basis buffers, WGSL extraction downsampling, and host/worker fallback.

#[path = "webgpu_buffers.rs"]
mod webgpu_buffers;
#[path = "webgpu_dispatch.rs"]
mod webgpu_dispatch;

use super::ast_field::PREVIEW_DRAG_GRID;
use super::compute_wgsl::ShaderPreviewKind;
use super::engine::VolumetricEngine;
use super::state::{
    FieldSourceMode, VolumetricStudioConfig, MAX_VOLUMETRIC_GRID, MAX_WEBGPU_VOLUMETRIC_GRID,
    MIN_VOLUMETRIC_GRID,
};
use crate::async_sim::web_worker::{
    step_schnakenberg_3d_f32, VolumetricStepJob, VolumetricStepProvider, VolumetricWorkerBridge,
};

fn biology_step_schnakenberg_3d_f32(
    job: VolumetricStepJob,
    u: &mut [f32],
    v: &mut [f32],
    u_next: &mut [f32],
    v_next: &mut [f32],
) {
    let domain_job = oxidizemath::biology::morphogenesis::VolumetricStepJob {
        dim: job.dim,
        dt: job.dt,
        du: job.du,
        dv: job.dv,
        a: job.a,
        b: job.b,
        substeps: job.substeps,
    };
    oxidizemath::biology::morphogenesis::step_schnakenberg_3d_f32(domain_job, u, v, u_next, v_next);
}

inventory::submit! {
    VolumetricStepProvider {
        step: biology_step_schnakenberg_3d_f32,
    }
}
use crate::async_sim::webgpu::{
    GpuPulseSpec, WebGpuComputeDispatcher, WebGpuDispatcherState, MAX_PULSES_PER_SUBMIT,
};
use crate::web_io::PlatformInstant;
use oxidizemath::cs::geometry::isosurface::VoxelGrid;
use oxidizemath::physics::quantum::HydrogenicSuperposition3D;
use webgpu_buffers::{
    apply_pulse_to_uv_slices, build_turing_pulse_spec, enqueue_bounded_pulse,
    hash_quantum_basis_key, HighResFinitenessCache, SeedRevisionTracker,
};
pub use webgpu_buffers::{
    probe_webgpu_adapter_status, ComputeBackend, ViewportNavMode, WebGpuAdapterStatus,
};
pub use webgpu_dispatch::downsample_or_copy;
use webgpu_dispatch::{reconfigure_extract_grid, seed_gyroid_buffers_f32, step_and_origin};

/// Lazily allocated high-resolution (`<= 128^3`) volumetric compute & worker runner.
pub struct WebGpuVolumetricRunner {
    /// Probed WebGPU adapter status.
    pub adapter_status: WebGpuAdapterStatus,
    /// Active WGSL stage shown in the sidebar `GPU Shader Preview` drawer.
    pub shader_preview: ShaderPreviewKind,
    /// Active viewport HUD navigation pill mode.
    pub nav_mode: ViewportNavMode,
    /// Duration of the most recent volumetric step/evaluation in milliseconds.
    pub last_step_ms: f64,
    /// High-resolution cubic `VoxelGrid` (`dim^3`, up to `128^3 = 2,097,152` voxels) when active.
    pub high_res_grid: Option<VoxelGrid>,
    /// Thin `web-sys` WebGPU `@compute` pipeline and `442,368`-byte double-buffered `MAP_READ` dispatcher.
    pub gpu_dispatcher: WebGpuComputeDispatcher,
    worker: VolumetricWorkerBridge,
    pending_gpu_extract: Option<(usize, FieldSourceMode)>,
    seed_tracker: SeedRevisionTracker,
    pending_pulses: Vec<GpuPulseSpec>,
    u_buf: Vec<f32>,
    v_buf: Vec<f32>,
    u_scratch: Vec<f32>,
    v_scratch: Vec<f32>,
    uv_staging: Vec<f32>,
    quantum_basis_uv: Vec<f32>,
    turing_seeded_dim: usize,
    quantum_hi: Option<HydrogenicSuperposition3D>,
    quantum_key: ([u32; 4], [i32; 2], usize, u64),
    high_res_finiteness: HighResFinitenessCache,
}

impl Default for WebGpuVolumetricRunner {
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn default() -> Self {
        Self {
            adapter_status: probe_webgpu_adapter_status(),
            shader_preview: ShaderPreviewKind::ComputeWgsl,
            nav_mode: ViewportNavMode::Orbit,
            last_step_ms: 0.4,
            high_res_grid: None,
            gpu_dispatcher: WebGpuComputeDispatcher::new(),
            worker: VolumetricWorkerBridge::new(),
            pending_gpu_extract: None,
            seed_tracker: SeedRevisionTracker::default(),
            pending_pulses: Vec::with_capacity(MAX_PULSES_PER_SUBMIT),
            u_buf: Vec::new(),
            v_buf: Vec::new(),
            u_scratch: Vec::new(),
            v_scratch: Vec::new(),
            uv_staging: Vec::new(),
            quantum_basis_uv: Vec::new(),
            turing_seeded_dim: 0,
            quantum_hi: None,
            quantum_key: ([0; 4], [0; 2], 0, 0),
            high_res_finiteness: HighResFinitenessCache::default(),
        }
    }
}

impl WebGpuVolumetricRunner {
    /// Current monotonic Turing seed revision counter.
    #[must_use]
    pub const fn seed_revision(&self) -> u64 {
        self.seed_tracker.revision()
    }

    /// Cached structural GPU key for `quantum_basis_uv` (`0` before initialization).
    #[must_use]
    pub fn cached_quantum_basis_key(&self) -> u64 {
        hash_quantum_basis_key(&self.quantum_key)
    }

    /// Returns cached finiteness for `high_res_grid` in O(1) without scanning voxels on unchanged frames.
    #[must_use]
    pub const fn is_finite(&self) -> bool {
        self.high_res_finiteness.is_finite()
    }

    /// Monotonic write generation stamped whenever `high_res_grid` is allocated, populated, or reset.
    #[must_use]
    pub const fn high_res_grid_generation(&self) -> u64 {
        self.high_res_finiteness.generation()
    }

    /// Rescans `high_res_grid` after a direct write and updates the generation-stamped finiteness cache.
    pub fn refresh_high_res_finiteness(&mut self) -> bool {
        self.high_res_finiteness
            .recompute_from_grid(self.high_res_grid.as_ref())
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    #[must_use]
    pub(crate) const fn finiteness_scan_count(&self) -> u64 {
        self.high_res_finiteness.scan_count()
    }

    /// Pre-allocates `high_res_grid` and fallback buffers up to `max_dim^3` (`<= 128^3`).
    pub fn ensure_capacity(&mut self, max_dim: usize, half_extents: [f64; 3]) {
        let cap_dim = max_dim.clamp(MIN_VOLUMETRIC_GRID, MAX_WEBGPU_VOLUMETRIC_GRID);
        let cap_len = cap_dim * cap_dim * cap_dim;
        if self.u_buf.capacity() < cap_len {
            self.u_buf.reserve(cap_len - self.u_buf.len());
            self.v_buf.reserve(cap_len - self.v_buf.len());
            self.u_scratch.reserve(cap_len - self.u_scratch.len());
            self.v_scratch.reserve(cap_len - self.v_scratch.len());
        }
        if self
            .high_res_grid
            .as_ref()
            .is_none_or(|g| g.data().len() < cap_len)
        {
            let mut backing = Vec::with_capacity(cap_len);
            backing.resize(cap_len, 0.0_f32);
            let (step, orig) = step_and_origin(cap_dim, half_extents);
            self.high_res_grid = VoxelGrid::builder()
                .dimensions(cap_dim, cap_dim, cap_dim)
                .data(backing)
                .voxel_size(step)
                .origin(orig)
                .build()
                .ok();
            self.high_res_finiteness.record_known(true);
        }
    }

    /// Resets seeded 3D Turing buffers, increments `seed_revision`, and resets quantum phase.
    pub fn reset(&mut self) {
        self.turing_seeded_dim = 0;
        self.pending_pulses.clear();
        self.seed_tracker.on_reset();
        if let Some(hi) = &mut self.high_res_grid {
            hi.data_mut().fill(0.0);
        }
        self.high_res_finiteness.record_known(true);
        if let Some(q) = &mut self.quantum_hi {
            q.set_superposition(0.5, 0.0);
        }
    }

    /// Applies a localized activator perturbation via the WGSL pulse pass (or fallback buffers).
    pub fn apply_turing_pulse(
        &mut self,
        cfg: &VolumetricStudioConfig,
        world_pt: [f64; 3],
        extract_grid: &mut VoxelGrid,
    ) {
        let target_dim = cfg
            .grid_resolution
            .clamp(MIN_VOLUMETRIC_GRID, MAX_WEBGPU_VOLUMETRIC_GRID);
        let ext_dim = target_dim.min(MAX_VOLUMETRIC_GRID);
        self.ensure_capacity(target_dim, cfg.viewport_half_extents());
        let _ = self.ensure_turing_seeded(cfg, target_dim);
        let pulse = build_turing_pulse_spec(target_dim, world_pt);
        let mut dispatched = false;
        if self.adapter_status == WebGpuAdapterStatus::NavigatorGpuAvailable
            && self.gpu_dispatcher.state() == WebGpuDispatcherState::Ready
        {
            enqueue_bounded_pulse(&mut self.pending_pulses, pulse);
            dispatched = self.try_dispatch_turing_gpu(cfg, target_dim, ext_dim, false);
            if !dispatched {
                self.pending_pulses.clear();
            }
        }
        if !dispatched {
            apply_pulse_to_uv_slices(pulse, &mut self.u_buf, &mut self.v_buf);
            self.write_turing_to_grids(cfg, extract_grid);
        }
    }

    /// Polls any completed `48^3` WebGPU staging readback directly into `extract_grid`,
    /// or polls off-thread Web Worker 3D Turing fallback steps.
    pub fn poll_worker_into(
        &mut self,
        cfg: &VolumetricStudioConfig,
        extract_grid: &mut VoxelGrid,
    ) -> bool {
        if cfg.compute_backend != ComputeBackend::WebGpuCompute {
            return false;
        }
        if let Some((exp_dim, exp_src)) = self.pending_gpu_extract {
            if exp_src == cfg.source {
                if self.gpu_dispatcher.has_completed_readback() {
                    let (ext_step, ext_orig) =
                        step_and_origin(exp_dim, cfg.viewport_half_extents());
                    let _ = extract_grid.reconfigure_in_place(
                        (exp_dim, exp_dim, exp_dim),
                        ext_step,
                        ext_orig,
                    );
                    if let Some(gpu_ms) = self.gpu_dispatcher.poll_readback(extract_grid.data_mut())
                    {
                        self.last_step_ms = gpu_ms.max(0.05);
                        return true;
                    }
                }
            } else {
                let _ = self.gpu_dispatcher.poll_readback(&mut []);
            }
        }
        if cfg.source != FieldSourceMode::TuringMorphogenesis {
            return false;
        }
        let Some(ms) = self
            .worker
            .poll_completed_step(&mut self.u_buf, &mut self.v_buf)
        else {
            return false;
        };
        self.last_step_ms = ms.max(0.05);
        self.write_turing_to_grids(cfg, extract_grid);
        true
    }

    /// Evaluates or advances the `WebGpuCompute` field (`16^3..=128^3`) and populates `engine.voxel_grid` (`<= 48^3`).
    /// Returns `true` when `engine.voxel_grid` was synchronously updated on this call.
    pub fn evaluate_and_sync(
        &mut self,
        cfg: &VolumetricStudioConfig,
        advance_time: bool,
        drag_preview: bool,
        async_playback: bool,
        engine: &mut VolumetricEngine,
    ) -> bool {
        let t0 = PlatformInstant::now();
        let target_dim = if drag_preview {
            PREVIEW_DRAG_GRID
        } else {
            cfg.grid_resolution
                .clamp(MIN_VOLUMETRIC_GRID, MAX_WEBGPU_VOLUMETRIC_GRID)
        };
        if self.seed_tracker.on_config_sync(cfg.source, target_dim) {
            self.turing_seeded_dim = 0;
            self.pending_pulses.clear();
        }
        let half_ext = cfg.viewport_half_extents();
        self.ensure_capacity(target_dim, half_ext);
        let (step, orig) = step_and_origin(target_dim, half_ext);
        if let Some(hi) = &mut self.high_res_grid {
            let _ = hi.reconfigure_in_place((target_dim, target_dim, target_dim), step, orig);
        }
        let ext_dim = target_dim.min(MAX_VOLUMETRIC_GRID);
        let synced = match cfg.source {
            FieldSourceMode::TuringMorphogenesis => self.eval_turing_mode(
                cfg,
                target_dim,
                ext_dim,
                advance_time,
                async_playback,
                engine,
            ),
            FieldSourceMode::QuantumSuperposition => {
                self.eval_quantum_mode(cfg, target_dim, ext_dim, advance_time, engine)
            }
            FieldSourceMode::CustomImplicit => {
                engine.implicit_eval.sync_zero_alloc(cfg);
                self.eval_formula_mode(cfg, target_dim, ext_dim, half_ext, engine, true)
            }
            FieldSourceMode::CustomImplicitAst => {
                self.eval_formula_mode(cfg, target_dim, ext_dim, half_ext, engine, false)
            }
        };
        self.last_step_ms = (t0.elapsed().as_secs_f64() * 1_000.0).max(0.05);
        synced
    }

    fn eval_formula_mode(
        &mut self,
        cfg: &VolumetricStudioConfig,
        dim: usize,
        ext_dim: usize,
        half_ext: [f64; 3],
        engine: &mut VolumetricEngine,
        is_implicit: bool,
    ) -> bool {
        if self.try_dispatch_formula_gpu(cfg, dim, ext_dim) {
            return false;
        }
        let Some(hi) = &mut self.high_res_grid else {
            return false;
        };
        if is_implicit {
            engine.implicit_eval.populate_grid_in_place(cfg, hi);
        } else {
            engine.ast_kernel.populate_voxel_grid_in_place(hi);
        }
        reconfigure_extract_grid(&mut engine.voxel_grid, ext_dim, half_ext);
        downsample_or_copy(hi, &mut engine.voxel_grid);
        self.refresh_high_res_finiteness();
        true
    }

    fn ensure_turing_seeded(&mut self, cfg: &VolumetricStudioConfig, dim: usize) -> bool {
        let total = dim * dim * dim;
        if self.turing_seeded_dim == dim && self.u_buf.len() == total {
            return false;
        }
        self.u_buf.resize(total, 0.0);
        self.v_buf.resize(total, 0.0);
        self.u_scratch.resize(total, 0.0);
        self.v_scratch.resize(total, 0.0);
        seed_gyroid_buffers_f32(
            dim,
            cfg.turing_a as f32,
            cfg.turing_b as f32,
            &mut self.u_buf,
            &mut self.v_buf,
        );
        self.turing_seeded_dim = dim;
        let _ = self.seed_tracker.record_gyroid_seed();
        true
    }

    fn eval_turing_mode(
        &mut self,
        cfg: &VolumetricStudioConfig,
        dim: usize,
        ext_dim: usize,
        advance_time: bool,
        async_playback: bool,
        engine: &mut VolumetricEngine,
    ) -> bool {
        let freshly_seeded = self.ensure_turing_seeded(cfg, dim);
        if self.try_dispatch_turing_gpu(cfg, dim, ext_dim, advance_time) {
            if freshly_seeded {
                self.write_turing_to_grids(cfg, &mut engine.voxel_grid);
                return true;
            }
            return false;
        }
        if advance_time {
            let job = VolumetricStepJob {
                dim,
                dt: cfg.turing_dt as f32,
                du: cfg.turing_du as f32,
                dv: cfg.turing_dv as f32,
                a: cfg.turing_a as f32,
                b: cfg.turing_b as f32,
                substeps: 1,
            };
            if async_playback {
                let _ = self
                    .worker
                    .submit_turing_step(job, &self.u_buf, &self.v_buf);
                if !freshly_seeded {
                    return false;
                }
            } else {
                step_schnakenberg_3d_f32(
                    job,
                    &mut self.u_buf,
                    &mut self.v_buf,
                    &mut self.u_scratch,
                    &mut self.v_scratch,
                );
            }
        }
        self.write_turing_to_grids(cfg, &mut engine.voxel_grid);
        true
    }

    fn write_turing_to_grids(
        &mut self,
        cfg: &VolumetricStudioConfig,
        extract_grid: &mut VoxelGrid,
    ) {
        let Some(hi) = &mut self.high_res_grid else {
            return;
        };
        let ext_dim = hi.width().min(MAX_VOLUMETRIC_GRID);
        reconfigure_extract_grid(extract_grid, ext_dim, cfg.viewport_half_extents());
        let u_ss = (cfg.turing_a + cfg.turing_b) as f32;
        let mut all_finite = true;
        for (dst_slot, &u_val) in hi.data_mut().iter_mut().zip(self.u_buf.iter()) {
            let v = u_val - u_ss;
            all_finite &= v.is_finite();
            *dst_slot = v;
        }
        self.high_res_finiteness.record_known(all_finite);
        downsample_or_copy(hi, extract_grid);
    }

    fn eval_quantum_mode(
        &mut self,
        cfg: &VolumetricStudioConfig,
        dim: usize,
        ext_dim: usize,
        advance_time: bool,
        engine: &mut VolumetricEngine,
    ) -> bool {
        let (fresh_basis, elapsed) = self.sync_and_step_quantum_basis(cfg, dim, advance_time);
        if self.try_dispatch_quantum_gpu(cfg, dim, ext_dim, elapsed) {
            if fresh_basis {
                return self.write_quantum_to_grids(cfg, ext_dim, &mut engine.voxel_grid);
            }
            return false;
        }
        self.write_quantum_to_grids(cfg, ext_dim, &mut engine.voxel_grid)
    }

    fn write_quantum_to_grids(
        &mut self,
        cfg: &VolumetricStudioConfig,
        ext_dim: usize,
        extract_grid: &mut VoxelGrid,
    ) -> bool {
        let (Some(q), Some(hi)) = (&self.quantum_hi, &mut self.high_res_grid) else {
            return false;
        };
        q.write_field_into(cfg.observable.to_physics(), hi.data_mut());
        reconfigure_extract_grid(extract_grid, ext_dim, cfg.viewport_half_extents());
        downsample_or_copy(hi, extract_grid);
        self.refresh_high_res_finiteness();
        true
    }
}

#[cfg(test)]
#[path = "webgpu_runner_tests.rs"]
mod tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "webgpu_retirement_tests.rs"]
mod retirement_tests;
