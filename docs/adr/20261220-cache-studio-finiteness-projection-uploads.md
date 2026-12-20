# ADR: Cache Studio Finiteness, Decouple Camera Projection, and Gate 2D Texture Uploads

## Status

Accepted (2026-12-20)

## Context

Interactive GUI physics workbenches in `apps/gui_workbench_physics` and `apps/gui_framework` performed redundant per-frame CPU work and GPU texture uploads during idle, orbit, and async WebGPU frames:

1. **Volumetric Studio finiteness scans**: `WebGpuVolumetricRunner::is_finite()` scanned the entire `high_res_grid` (up to `128³ = 2,097,152` voxels, or `4,194,304` `f32` values in Turing U/V mode) on every `VolumetricFieldStudioTool::runtime_divergence_status` call, even when no grid write occurred.
2. **Camera orbit/zoom geometry re-extraction**: Camera-only updates in `render.rs` and `ui.rs` invoked `extract_current_grid_zero_alloc`, which re-ran voxel finiteness checks, `MarchingCubes`, splat extraction, density recounting, and slice contours even though only camera angles/zoom changed; they also unconditionally set `splat_dirty = true` in non-splat render modes.
3. **Pre-readback extraction on async WebGPU dispatch**: `WebGpuVolumetricRunner::evaluate_and_sync` returned `()`, causing `VolumetricFieldStudioTool::run_step_internal` to immediately run `extract_current_grid_zero_alloc` and mark splats dirty even when work was dispatched asynchronously to WebGPU and `engine.voxel_grid` had not yet received readback data.
4. **Unconditional 2D raster texture uploads**: `GeodesicPlaygroundTool`, `FraunhoferDiffractionTool`, and `AbelianSandpileStudio` rebuilt and/or uploaded full `ColorImage` textures every frame, even while paused or idle with unchanged parameters and colormaps.

## Decision

1. **Generation-stamped finiteness cache in `apps/gui_workbench_physics/src/tabs/quantum/volumetric_studio/webgpu_buffers.rs` & `webgpu_runner.rs`**:
   - Add `HighResFinitenessCache` tracking `high_res_grid_finite: bool` and a monotonic write `generation: u64`.
   - Record finiteness inline during writes (`reset`, `write_turing_to_grids`, `eval_formula_mode`, `write_quantum_to_grids`, `ensure_capacity`, `poll_worker_into`), making `is_finite()` an `O(1)` lookup while still immediately detecting `NaN`/`Inf`.
2. **Camera-only reprojection in `apps/gui_workbench_physics/src/tabs/quantum/volumetric_studio/engine_mesh.rs`, `render.rs`, & `ui.rs`**:
   - Add `VolumetricEngine::reproject_camera_zero_alloc(&mut self, cfg)` to reproject existing mesh vertices and slice contours without re-scanning voxels or re-running Marching Cubes / splat extraction.
   - Switch camera-only updates in `render.rs` and `ui.rs` to `reproject_camera_zero_alloc` and gate `self.splat_dirty = true` on `self.config.render_mode.uses_splats()`.
3. **Sync-outcome gating in `webgpu_runner.rs`, `webgpu_dispatch.rs`, & `mod.rs`**:
   - Change `WebGpuVolumetricRunner::evaluate_and_sync` to return `bool` indicating whether `engine.voxel_grid` was synchronously updated.
   - Gate `extract_current_grid_zero_alloc` and `splat_dirty = true` in `run_step_internal` on that return value, deferring extraction to `poll_async_and_playback` when async readback completes.
4. **Shared dirty-gated 2D texture uploader in `apps/gui_framework/src/volumetric_scene.rs`**:
   - Generalize `RecycledColorImagePair` (`new_with_size`, `upload_with_options`) and introduce `DirtyGatedTextureUploader` with `mark_dirty`, `set_options`, `upload_if_dirty`, and `upload_or_rebuild_if_dirty`.
   - Wire `DirtyGatedTextureUploader` into `GeodesicPlaygroundTool` (`lensing_view.rs`), `FraunhoferDiffractionTool` (`diffraction_ui.rs`), and `AbelianSandpileStudio` (`sandpile/canvas.rs`), preserving `build_lensing_color_image` and `build_export_color_image` for PNG/SVG exports.

## Consequences

- Idle, camera-orbit, and async WebGPU frames eliminate millions of redundant voxel finiteness checks, unnecessary Marching Cubes extractions, and redundant 2D GPU texture uploads while producing identical visual output.
- Zero UI layout, control, accessibility, or `SimulationFramework` trait signature changes were introduced.
- Regression unit tests verify finiteness caching, camera-only reprojection, async WebGPU sync gating, and dirty-gated texture uploads across all four studios.
