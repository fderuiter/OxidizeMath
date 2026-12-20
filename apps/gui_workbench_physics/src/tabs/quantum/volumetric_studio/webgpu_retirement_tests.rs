//! Unit and visual-regression tests for one-way WebGPU retirement to clamped `48^3` CPU fallback.

use super::*;
use crate::accessibility::{all_announcements, clear_test_announcements, with_live_region};
use crate::framework::recovery::FiniteStateGuard;
use crate::framework::InteractiveTool;
use crate::framework::InteractiveToolExt;
use crate::tabs::quantum::volumetric_studio::VolumetricFieldStudioTool;

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_null_adapter_or_device_clamps_128_preset_to_48_cpu_and_keeps_wgsl_export() {
    let mut tool = VolumetricFieldStudioTool::default();
    tool.webgpu_runner.adapter_status = WebGpuAdapterStatus::NavigatorGpuAvailable;
    tool.webgpu_runner
        .gpu_dispatcher
        .fail_adapter_init_for_test("WebGPU adapter unavailable");
    tool.config.compute_backend = ComputeBackend::WebGpuCompute;
    tool.config.grid_resolution = 128;

    assert!(tool.webgpu_runner.is_webgpu_unavailable());
    assert!(tool.webgpu_runner.is_cpu_fallback_active());
    assert_eq!(
        tool.webgpu_runner
            .hud_backend_label(tool.config.compute_backend),
        "CPU Fallback"
    );

    assert!(tool
        .webgpu_runner
        .enforce_navigator_gpu_fallback(&mut tool.config));
    assert_eq!(tool.config.compute_backend, ComputeBackend::CpuZeroAlloc);
    assert_eq!(tool.config.grid_resolution, 48);
    assert!(tool.export_capabilities().compute_shader);
    assert!(tool
        .export_compute_shader_wgsl()
        .expect("WGSL export remains active")
        .contains("@compute @workgroup_size(4, 4, 4)"));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_all_four_modes_drag_preview_and_pulse_continue_updating_after_retirement() {
    let mut tool = VolumetricFieldStudioTool::default();
    tool.webgpu_runner.adapter_status = WebGpuAdapterStatus::NavigatorGpuAvailable;
    tool.webgpu_runner.gpu_dispatcher.force_ready_for_test();
    tool.config.compute_backend = ComputeBackend::WebGpuCompute;
    tool.config.grid_resolution = 64;
    tool.refresh_zero_alloc();

    // Simulate device.lost retirement from Ready -> Unavailable.
    tool.webgpu_runner
        .gpu_dispatcher
        .retire_with_fault_for_test("WebGPU device lost");
    assert_eq!(
        tool.webgpu_runner.gpu_dispatcher.state(),
        WebGpuDispatcherState::Unavailable
    );
    assert!(tool
        .webgpu_runner
        .enforce_navigator_gpu_fallback(&mut tool.config));
    assert_eq!(tool.config.compute_backend, ComputeBackend::CpuZeroAlloc);
    assert_eq!(tool.config.grid_resolution, 48);

    // Verify all four FieldSourceMode variants continue updating voxel_grid and meshes.
    for mode in [
        FieldSourceMode::TuringMorphogenesis,
        FieldSourceMode::QuantumSuperposition,
        FieldSourceMode::CustomImplicit,
        FieldSourceMode::CustomImplicitAst,
    ] {
        tool.config.source = mode;
        tool.refresh_zero_alloc();
        assert_eq!(tool.engine.voxel_grid.width(), 48);
        assert!(tool.engine.voxel_grid.data().iter().any(|&v| v != 0.0));
        assert!(FiniteStateGuard::is_finite_state(&tool));
    }

    // Verify 20^3 drag preview and release back to 48^3 in CustomImplicitAst mode.
    tool.config.source = FieldSourceMode::CustomImplicitAst;
    tool.refresh_with_drag_preview(true);
    assert_eq!(tool.engine.voxel_grid.width(), 20);
    assert!(tool.engine.voxel_grid.data().iter().any(|&v| v != 0.0));
    tool.refresh_with_drag_preview(false);
    assert_eq!(tool.engine.voxel_grid.width(), 48);
    assert!(tool.engine.voxel_grid.data().iter().any(|&v| v != 0.0));

    // Verify Turing stepping and center activator pulse after retirement.
    tool.config.source = FieldSourceMode::TuringMorphogenesis;
    tool.refresh_zero_alloc();
    let mid = 24;
    let before = tool.engine.voxel_grid.get(mid, mid, mid);
    tool.config.probe_brush_enabled = true;
    let _ = tool.apply_viewport_probe_or_pulse([0.0, 0.0, 0.0]);
    let after = tool.engine.voxel_grid.get(mid, mid, mid);
    assert!(
        after > before,
        "pulse must update voxel_grid after retirement"
    );
    tool.step_zero_alloc();
    assert!(FiniteStateGuard::is_finite_state(&tool));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_retired_session_announces_once_in_live_region_and_renders_amber_cpu_fallback_ui() {
    use crate::app::theme::ThemeMode;
    clear_test_announcements();

    let mut tool = VolumetricFieldStudioTool::default();
    tool.webgpu_runner.adapter_status = WebGpuAdapterStatus::NavigatorGpuAvailable;
    tool.webgpu_runner.gpu_dispatcher.force_ready_for_test();
    tool.config.compute_backend = ComputeBackend::WebGpuCompute;
    tool.config.source = FieldSourceMode::TuringMorphogenesis;
    tool.config.grid_resolution = 128;
    tool.refresh_zero_alloc();

    tool.webgpu_runner
        .gpu_dispatcher
        .retire_with_fault_for_test("WebGPU device lost");

    let out_path = std::env::temp_dir().join("volumetric_cpu_fallback_retired.png");
    crate::test_rasterizer::render_ui_to_png(ThemeMode::Dark, [1280, 800], &out_path, |ui| {
        tool.show_inside(ui)
    });
    // Render a second frame to verify the announcement is strictly one-shot.
    crate::test_rasterizer::render_ui_to_png(
        ThemeMode::Dark,
        [1280, 800],
        std::env::temp_dir().join("volumetric_cpu_fallback_retired_frame2.png"),
        |ui| tool.show_inside(ui),
    );

    assert_eq!(tool.config.compute_backend, ComputeBackend::CpuZeroAlloc);
    assert_eq!(tool.config.grid_resolution, 48);
    assert_eq!(
        tool.webgpu_runner
            .hud_backend_label(tool.config.compute_backend),
        "CPU Fallback"
    );

    let announcements = all_announcements();
    let fallback_msgs: Vec<_> = announcements
        .iter()
        .filter(|(m, p)| m.contains("CPU fallback") && p == "polite")
        .collect();
    assert_eq!(
        fallback_msgs.len(),
        1,
        "expected exactly one polite fallback announcement, got: {announcements:?}"
    );
    let recorded_in_region = with_live_region(|r| {
        r.slots
            .iter()
            .any(|slot| slot.contains("WebGPU device lost") && slot.contains("CPU fallback"))
    });
    assert!(
        recorded_in_region,
        "TwinSlotLiveRegion must record the polite fallback announcement"
    );
    assert!(out_path.exists());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_finiteness_cache_skips_unchanged_scans_and_detects_non_finite_writes() {
    let mut tool = VolumetricFieldStudioTool::default();
    tool.config.compute_backend = ComputeBackend::WebGpuCompute;
    tool.config.source = FieldSourceMode::QuantumSuperposition;
    tool.config.grid_resolution = 24;
    tool.refresh_zero_alloc();

    let gen_after_refresh = tool.webgpu_runner.high_res_grid_generation();
    let scans_after_refresh = tool.webgpu_runner.finiteness_scan_count();
    assert!(gen_after_refresh >= 1);
    assert!(tool.webgpu_runner.is_finite());
    assert!(tool.runtime_divergence_status().is_none());

    // Repeated state-guard / audio-sync checks must not rescan high_res_grid.
    for _ in 0..16 {
        assert!(tool.webgpu_runner.is_finite());
        assert!(tool.runtime_divergence_status().is_none());
    }
    assert_eq!(
        tool.webgpu_runner.finiteness_scan_count(),
        scans_after_refresh
    );
    assert_eq!(
        tool.webgpu_runner.high_res_grid_generation(),
        gen_after_refresh
    );

    // Injecting NaN into high_res_grid and refreshing flips finiteness immediately.
    if let Some(hi) = &mut tool.webgpu_runner.high_res_grid {
        hi.data_mut()[0] = f32::NAN;
    }
    assert!(!tool.webgpu_runner.refresh_high_res_finiteness());
    assert!(!tool.webgpu_runner.is_finite());
    assert!(!FiniteStateGuard::is_finite_state(&tool));
    assert!(tool.runtime_divergence_status().is_some());
    assert!(tool.webgpu_runner.high_res_grid_generation() > gen_after_refresh);

    // Injecting Inf also reports non-finite, and reset restores finite status.
    if let Some(hi) = &mut tool.webgpu_runner.high_res_grid {
        hi.data_mut()[0] = f32::INFINITY;
    }
    assert!(!tool.webgpu_runner.refresh_high_res_finiteness());
    assert!(!tool.webgpu_runner.is_finite());
    tool.webgpu_runner.reset();
    assert!(tool.webgpu_runner.is_finite());
    assert!(tool.runtime_divergence_status().is_none());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_reproject_camera_zero_alloc_updates_projections_without_reextracting_geometry() {
    use super::super::state::VolumetricRenderMode;

    let mut tool = VolumetricFieldStudioTool::default();
    tool.config.grid_resolution = 20;
    tool.config.render_mode = VolumetricRenderMode::HybridShellAndCloud;
    tool.config.cut_enabled = true;
    tool.refresh_zero_alloc();

    let pos_verts_before = tool.engine.pos_mesh.vertices.clone();
    let pos_idx_before = tool.engine.pos_mesh.indices.clone();
    let neg_verts_before = tool.engine.neg_mesh.vertices.clone();
    let contours_before = tool.engine.slice_contours.clone();
    let facets_before: Vec<[f64; 2]> = tool
        .engine
        .projected_facets
        .iter()
        .map(|f| [f.pts[0].x, f.pts[0].y])
        .collect();
    let pixels_before = tool.engine.splat_ws.pixel_buffer.clone();
    assert!(!facets_before.is_empty());

    // Mutate camera pose and run camera-only reprojection under VerifiedEngine zero-alloc guard.
    tool.config.camera.yaw += 0.65;
    tool.config.camera.pitch += 0.30;
    oxidizemath::verified_engine::engine::VerifiedEngine::run_verified(|| {
        tool.engine.reproject_camera_zero_alloc(&tool.config);
    });

    assert_eq!(tool.engine.pos_mesh.vertices, pos_verts_before);
    assert_eq!(tool.engine.pos_mesh.indices, pos_idx_before);
    assert_eq!(tool.engine.neg_mesh.vertices, neg_verts_before);
    assert_eq!(tool.engine.slice_contours, contours_before);

    let facets_after: Vec<[f64; 2]> = tool
        .engine
        .projected_facets
        .iter()
        .map(|f| [f.pts[0].x, f.pts[0].y])
        .collect();
    assert_ne!(
        facets_after, facets_before,
        "projected_facets must reflect the new Camera3D pose"
    );
    assert_ne!(
        tool.engine.splat_ws.pixel_buffer, pixels_before,
        "splat pixels must reflect the new Camera3D pose"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_async_webgpu_dispatch_skips_pre_readback_extraction_and_extracts_once_on_poll() {
    let mut tool = VolumetricFieldStudioTool::default();
    tool.config.compute_backend = ComputeBackend::WebGpuCompute;
    tool.config.source = FieldSourceMode::TuringMorphogenesis;
    tool.config.grid_resolution = 16;
    tool.refresh_zero_alloc();

    // Enable simulated async GPU dispatch on the host stub.
    tool.webgpu_runner.adapter_status = WebGpuAdapterStatus::NavigatorGpuAvailable;
    tool.webgpu_runner
        .gpu_dispatcher
        .enable_async_dispatch_for_test();

    // Clear extracted meshes and splat_dirty to detect whether run_step_internal extracts prematurely.
    tool.engine.pos_mesh.clear();
    tool.engine.projected_facets.clear();
    tool.splat_dirty = false;

    tool.step_playback_frame();
    assert!(
        tool.engine.pos_mesh.vertices.is_empty(),
        "async GPU dispatch must skip pre-readback MarchingCubes extraction"
    );
    assert!(
        !tool.splat_dirty,
        "async GPU dispatch must not mark splat_dirty before readback arrives"
    );

    // Stage completed readback with a valid scalar sphere so extraction produces geometry once.
    let dim = 16usize;
    let mut payload = vec![0.0_f32; dim * dim * dim];
    for z in 0..dim {
        for y in 0..dim {
            for x in 0..dim {
                let dx = (x as f32) - 7.5;
                let dy = (y as f32) - 7.5;
                let dz = (z as f32) - 7.5;
                payload[z * dim * dim + y * dim + x] = 0.6 - (dx * dx + dy * dy + dz * dz) * 0.04;
            }
        }
    }
    tool.webgpu_runner
        .gpu_dispatcher
        .complete_readback_for_test(payload, 0.42);

    let ctx = eframe::egui::Context::default();
    tool.poll_async_and_playback(&ctx);
    assert!(
        !tool.engine.pos_mesh.vertices.is_empty(),
        "poll_async_and_playback must extract geometry once readback completes"
    );
    assert!(tool.splat_dirty);

    // A second poll with no new readback must be a no-op.
    tool.splat_dirty = false;
    tool.poll_async_and_playback(&ctx);
    assert!(!tool.splat_dirty);
}
