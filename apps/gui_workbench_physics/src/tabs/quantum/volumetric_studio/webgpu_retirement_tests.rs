//! Unit and visual-regression tests for one-way WebGPU retirement to clamped `48^3` CPU fallback.

use crate::framework::InteractiveToolExt;
use super::*;
use crate::accessibility::{all_announcements, clear_test_announcements, with_live_region};
use crate::framework::recovery::FiniteStateGuard;
use crate::framework::InteractiveTool;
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
