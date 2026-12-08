#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::*;
#[cfg(feature = "pure_math")]
use crate::presets::OdePreset;
#[cfg(feature = "pure_math")]
use crate::tabs::analysis::ode::OdeSolverTool;
#[cfg(feature = "epidemiology")]
use crate::tabs::epidemiology::sir::SirTool;
use crate::web_io::PlatformInstant;
use eframe::egui;
#[cfg(feature = "epidemiology")]
use egui_plot::PlotPoint;

fn frame_input() -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1200.0, 800.0),
        )),
        ..Default::default()
    }
}

fn resolve_perf_screenshot_path(output_path: &str) -> std::path::PathBuf {
    let candidate = std::path::PathBuf::from(output_path);
    if candidate.parent().is_some_and(|dir| dir.exists()) {
        candidate
    } else {
        let file_name = candidate
            .file_name()
            .unwrap_or_else(|| std::ffi::OsStr::new("perf_screenshot.png"));
        std::env::temp_dir().join(file_name)
    }
}

fn maybe_write_perf_screenshot(output_path: &str) {
    if std::env::var_os("OXIDIZE_GENERATE_PERF_SCREENSHOTS").is_some() {
        let opts = egui_plot::export::ExportOptions {
            width: 1000,
            height: 600,
            ..Default::default()
        };
        let prms = egui_plot::get_last_plot_primitives();
        let img = egui_plot::render_primitives_image(&prms, &opts).expect("render image");
        let png = egui_plot::color32_image_to_png(&img).expect("encode PNG");
        let target = resolve_perf_screenshot_path(output_path);
        std::fs::write(&target, png).expect("write verification PNG");
    }
}

#[test]
fn test_resolve_perf_screenshot_path_falls_back_when_parent_missing() {
    assert_eq!(
        resolve_perf_screenshot_path("/nonexistent_windows_tmp_dir/perf_probe.png"),
        std::env::temp_dir().join("perf_probe.png")
    );
}

#[cfg(feature = "epidemiology")]
fn build_borrowed_sir_tool(len: usize) -> SirTool {
    let mut tool = SirTool::default();
    tool.s_points = (0..len)
        .map(|i| {
            let t = i as f64 * 0.00025;
            PlotPoint::new(t, 1000.0 * (-0.03 * t).exp())
        })
        .collect();
    tool.sync_series_cache();
    tool
}

#[cfg(feature = "epidemiology")]
fn measure_warmed_sir_frames(
    len: usize,
    bench_id: &str,
) -> (SimulationFramework, f64, usize, usize) {
    egui_plot::clear_last_plot_datasets();
    egui_plot::clear_last_plot_primitives();
    let mut framework = SimulationFramework::new("epidemiology");
    assert!(framework.select_tool_by_name("SirTool"));
    framework.active_tool = Some(Box::new(build_borrowed_sir_tool(len)));
    let ctx = egui::Context::default();
    let input = frame_input();
    for _ in 0..4 {
        let _ = ctx.run(input.clone(), |c| framework.show(c, bench_id));
    }
    let (_, snap_allocs, snap_bytes) = crate::test_alloc::measure_coord_series_allocs(|| {
        for _ in 0..5 {
            framework.cache_valid_snapshot();
        }
    });
    assert_eq!((snap_allocs, snap_bytes), (0, 0));
    let (avg_ms, alloc_count, alloc_bytes) = crate::test_alloc::measure_coord_series_allocs(|| {
        let start = PlatformInstant::now();
        for _ in 0..5 {
            let _ = ctx.run(input.clone(), |c| framework.show(c, bench_id));
        }
        start.elapsed().as_secs_f64() * 1000.0 / 5.0
    });
    (framework, avg_ms, alloc_count, alloc_bytes)
}

#[cfg(feature = "epidemiology")]
#[test]
fn test_idle_frames_zero_series_clones_400k_borrowed_points() {
    let _guard = crate::reflective_ui::tests::TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (_, _, _, baseline_bytes) = measure_warmed_sir_frames(8_192, "sir_8k_bench");
    let (framework, avg_ms, alloc_count, alloc_bytes) =
        measure_warmed_sir_frames(400_002, "sir_400k_bench");

    let snap = framework
        .last_valid_snapshot()
        .expect("snapshot must exist after warmup");
    assert!(snap.memory_size() <= MAX_SNAPSHOT_BYTES);
    assert!(
        framework.recovery.current_valid_plot_datasets[0].1.len()
            <= crate::framework::MAX_DISPLAY_POLYLINE_POINTS
    );
    assert_eq!(
        framework
            .active_tool
            .as_ref()
            .expect("active SirTool")
            .export_datasets()[0]
            .1
            .len(),
        400_002
    );

    println!(
        "[shared_points_perf] 400,002 borrowed points: avg_idle_frame={avg_ms:.3} ms, total_allocs={alloc_count}, bytes={alloc_bytes} (8k baseline={baseline_bytes})"
    );
    assert!(
        alloc_bytes <= baseline_bytes + 4_096,
        "Expected O(1) frame heap bytes with 0 400k series clones (baseline {baseline_bytes}), got {alloc_bytes}"
    );
    if !cfg!(debug_assertions) {
        assert!(
            avg_ms < 16.67,
            "Idle 400,002-point frame took {avg_ms:.3} ms"
        );
    }
    maybe_write_perf_screenshot("/tmp/sir_shared_series_verification.png");
}

#[cfg(feature = "pure_math")]
fn build_three_ode_comparison_tool(exact_len: usize) -> OdeSolverTool {
    let mut tool = OdeSolverTool::default();
    tool.configure_code_export_test(
        OdePreset::HarmonicOscillator,
        None,
        None,
        None,
        Some(0.001),
        Some(100.0),
    );
    tool.set_comparison_mode(true);
    tool.comparison_manager_mut().clear();
    let dt_step = 100.0 / exact_len.max(1) as f64;
    for (idx, solver_name) in ["Runge-Kutta 4 (RK4)", "Euler", "Heun (RK2)"]
        .into_iter()
        .enumerate()
    {
        let phase = idx as f64 * 0.01;
        let pts: Vec<[f64; 2]> = (0..exact_len)
            .map(|i| {
                let t = i as f64 * dt_step;
                [t, (t + phase).cos()]
            })
            .collect();
        tool.comparison_manager_mut().add_snapshot(
            solver_name,
            "",
            vec![TraceSeries::new("y(t)", pts)],
        );
    }
    tool
}

#[cfg(feature = "pure_math")]
fn measure_warmed_ode_frames(
    exact_len: usize,
    bench_id: &str,
) -> (SimulationFramework, f64, usize, usize) {
    egui_plot::clear_last_plot_datasets();
    egui_plot::clear_last_plot_primitives();
    let mut framework = SimulationFramework::new("analysis");
    assert!(framework.select_tool_by_name("OdeSolverTool"));
    framework.active_tool = Some(Box::new(build_three_ode_comparison_tool(exact_len)));
    let ctx = egui::Context::default();
    let input = frame_input();
    for _ in 0..5 {
        let _ = ctx.run(input.clone(), |c| framework.show(c, bench_id));
    }
    let (_, snap_allocs, snap_bytes) = crate::test_alloc::measure_coord_series_allocs(|| {
        for _ in 0..5 {
            framework.cache_valid_snapshot();
        }
    });
    assert_eq!((snap_allocs, snap_bytes), (0, 0));
    let (avg_ms, alloc_count, alloc_bytes) = crate::test_alloc::measure_coord_series_allocs(|| {
        let start = PlatformInstant::now();
        for _ in 0..5 {
            let _ = ctx.run(input.clone(), |c| framework.show(c, bench_id));
        }
        start.elapsed().as_secs_f64() * 1000.0 / 5.0
    });
    (framework, avg_ms, alloc_count, alloc_bytes)
}

#[cfg(feature = "pure_math")]
fn assert_ode_3x200k_snapshot(framework: &SimulationFramework) {
    let snap = framework
        .last_valid_snapshot()
        .expect("ODE snapshot must exist");
    assert!(snap.memory_size() <= MAX_SNAPSHOT_BYTES);
    assert_eq!(framework.recovery.current_valid_plot_datasets.len(), 3);
    assert!(framework
        .recovery
        .current_valid_plot_datasets
        .iter()
        .all(|(_, pts)| pts.len() <= crate::framework::MAX_DISPLAY_POLYLINE_POINTS));
    let exported = framework
        .active_tool
        .as_ref()
        .expect("active OdeSolverTool")
        .export_datasets();
    assert_eq!(
        exported
            .iter()
            .filter(|(_, pts)| pts.len() == 200_002)
            .count(),
        3
    );
}

#[cfg(feature = "pure_math")]
#[test]
fn test_idle_frames_zero_series_clones_three_200k_ode_comparison_series() {
    let _guard = crate::reflective_ui::tests::TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (_, _, _, baseline_bytes) = measure_warmed_ode_frames(8_192, "ode_3x8k_bench");
    let (framework, avg_ms, alloc_count, alloc_bytes) =
        measure_warmed_ode_frames(200_002, "ode_3x200k_bench");

    assert_ode_3x200k_snapshot(&framework);

    println!(
        "[shared_points_perf] 3x200,002 ODE comparison: avg_idle_frame={avg_ms:.3} ms, total_allocs={alloc_count}, bytes={alloc_bytes} (8k baseline={baseline_bytes})"
    );
    assert!(
        alloc_bytes <= baseline_bytes + 4_096,
        "Expected O(1) frame heap bytes with 0 3x200k series clones (baseline {baseline_bytes}), got {alloc_bytes}"
    );
    if !cfg!(debug_assertions) {
        assert!(
            avg_ms < 16.67,
            "Idle 3x200,002 ODE frame took {avg_ms:.3} ms"
        );
    }
    maybe_write_perf_screenshot("/tmp/ode_shared_comparison_verification.png");
}

#[cfg(feature = "pure_math")]
#[test]
fn test_shared_datasets_preserve_csv_json_and_divergence_rollback() {
    let _guard = crate::reflective_ui::tests::TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    egui_plot::clear_last_plot_datasets();
    egui_plot::clear_last_plot_primitives();

    let mut framework = SimulationFramework::new("analysis");
    assert!(framework.select_tool_by_name("OdeSolverTool"));
    let ctx = egui::Context::default();
    let input = frame_input();
    let _ = ctx.run(input.clone(), |c| framework.show(c, "ode_parity"));

    let ds_frame1 = egui_plot::get_last_plot_datasets();
    let prms_frame1 = egui_plot::get_last_plot_primitives();
    let csv_before = egui_plot::export::format_csv(&ds_frame1);
    let json_before = egui_plot::export::format_json(&ds_frame1);
    let opts = egui_plot::export::ExportOptions::default();
    let svg_before = egui_plot::export::export_custom_svg(&ds_frame1, &opts).expect("svg export");
    let png_before = egui_plot::export::export_custom_png(&ds_frame1, &opts).expect("png export");
    let gif_before =
        egui_plot::export::export_custom_gif(std::slice::from_ref(&ds_frame1), &opts, 10)
            .expect("gif export");
    let prm_svg_before =
        egui_plot::export_primitives::export_primitives_svg(&prms_frame1, &opts).expect("prm svg");

    let _ = ctx.run(input, |c| framework.show(c, "ode_parity"));
    let ds_frame2 = egui_plot::get_last_plot_datasets();
    let prms_frame2 = egui_plot::get_last_plot_primitives();
    assert_eq!(csv_before, egui_plot::export::format_csv(&ds_frame2));
    assert_eq!(json_before, egui_plot::export::format_json(&ds_frame2));
    assert_eq!(
        svg_before,
        egui_plot::export::export_custom_svg(&ds_frame2, &opts).expect("svg export")
    );
    assert_eq!(
        png_before,
        egui_plot::export::export_custom_png(&ds_frame2, &opts).expect("png export")
    );
    assert_eq!(
        gif_before,
        egui_plot::export::export_custom_gif(std::slice::from_ref(&ds_frame2), &opts, 10)
            .expect("gif export")
    );
    assert_eq!(
        prm_svg_before,
        egui_plot::export_primitives::export_primitives_svg(&prms_frame2, &opts).expect("prm svg")
    );

    // Inject NaN dataset and verify immediate detection + Step Back restoration
    egui_plot::clear_last_plot_datasets();
    egui_plot::append_last_plot_datasets(&[("y(t)".to_string(), vec![[0.0, f64::NAN]])]);
    assert!(framework.inspect_runtime_state().is_err());
    assert!(framework.is_diverged());
    assert!(framework.rollback_step_back());
    assert!(!framework.is_diverged());
    assert_eq!(egui_plot::get_last_plot_datasets(), ds_frame2);
}
