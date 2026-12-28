#![cfg_attr(any(), verified(opt_out = "tests"))]

//! Desktop unit tests for 2D gravitational lensing, Kerr shadow asymmetry, 1,000-step
//! zero-allocation ray bundles + audio frames, `.wav`/`.frag` exports, and flagship PNGs.

use crate::framework::InteractiveToolExt;
use std::collections::HashSet;

use eframe::egui;
use oxidizemath::verified_engine::engine::VerifiedEngine;

use super::tests::test_raw_input;
use super::*;
use crate::audio::wav::synthesize_frames_to_wav;
use crate::framework::{ExportFormat, ExportStatusSeverity, ShaderDialect};
use crate::tabs::ExplorerTab;

#[test]
fn exact_kerr_observables_lensing_shaders_and_1000_step_zero_alloc() {
    let mut tool = GeodesicPlaygroundTool::default();
    tool.state.spacetime = SpacetimePreset::KerrEquatorial;
    tool.state.mode = GeodesicMode::TimelikeParticle;
    tool.state.spin_chi = 0.85;
    tool.state.initial_radius = 4.2;
    tool.state.impact_or_momentum = 3.6;
    tool.lensing_dirty = true;
    tool.rebuild_trajectory(120);
    tool.refresh_lensing_pixels_in_place();

    let (b_neg, b_pos) = tool.deflection_table.critical_impact_bounds();
    assert!(
        b_pos < b_neg.abs() - 0.5,
        "Spinning Kerr shadow must be asymmetric: prograde {b_pos} < |retrograde| {}",
        b_neg.abs()
    );

    let img = tool.export_raster_image().expect("lensing raster image");
    let unique_px: HashSet<egui::Color32> = img.pixels().iter().copied().collect();
    assert!(unique_px.len() > 24, "Lensed galaxy image must not be flat");

    let wgsl = tool
        .export_shader_source(crate::framework::ShaderExportFormat::Wgsl)
        .unwrap();
    let glsl = tool
        .export_shader_source(crate::framework::ShaderExportFormat::Glsl)
        .unwrap();
    let webgl2 = tool.export_glsl_shader(ShaderDialect::WebGl2Es300).unwrap();
    let stoy = tool.export_glsl_shader(ShaderDialect::Shadertoy).unwrap();
    assert!(wgsl.contains("@fragment") && wgsl.contains("fn fs_main("));
    assert!(glsl.starts_with("#version 300 es"));
    assert!(webgl2.starts_with("#version 300 es") && webgl2.contains("void main()"));
    assert!(!stoy.contains("#version") && stoy.contains("void mainImage("));

    let wav = synthesize_frames_to_wav(&[tool.build_audio_frame()], 44_100, 128, 0.8);
    assert_eq!(&wav[0..4], b"RIFF");

    tool.state.interaction_mode = GeodesicInteractionMode::PhotonFan;
    tool.state.fan_count = 4;
    {
        let (acc, _) = VerifiedEngine::run_verified(|| {
            let mut sum = 0.0_f64;
            for step in 0..1_000usize {
                tool.rebuild_trajectory(6);
                let hit = tool
                    .deflection_table
                    .map_image_uv((step % 20) as f64 * 0.04, 0.25, 10.0);
                let af = tool.build_audio_frame();
                sum += hit.source_u + f64::from(af.voices[0].freq_hz);
            }
            sum
        });
        assert!(acc.is_finite());
    }
}

#[test]
fn relativity_tools_export_valid_png_svg_csv_and_glsl_artifacts() {
    for tool_id in ["GeodesicPlaygroundTool", "ChristoffelInspectorTool"] {
        let mut tab = RelativityTab::default();
        assert!(tab.select_tool_by_name(tool_id));
        let fw = tab.framework_mut().unwrap();
        fw.export.options.width = 360;
        fw.export.options.height = 240;

        for format in [ExportFormat::Png, ExportFormat::Svg, ExportFormat::Csv] {
            let ctx = egui::Context::default();
            let _ = gui_framework::headless::run(&ctx, test_raw_input(Vec::new()), |ctx| {
                egui_plot::clear_last_plot_datasets(ctx);
                fw.export.show_modal = true;
                fw.queue_export(format);
                fw.show(ctx, "relativity_export_test");
            });
            assert_eq!(fw.export.status_severity, ExportStatusSeverity::Success);
            if format == ExportFormat::Png {
                let bytes = fw.export.queue.last_exported_bytes.as_deref().unwrap();
                let px = crate::test_isolation::decode_rgba_pixels(bytes).unwrap();
                let colors: HashSet<[u8; 4]> = px.into_iter().collect();
                assert!(colors.len() >= 2);
            }
        }
    }
}

#[test]
fn flagship_lensing_and_slingshot_png_exports_have_distinct_palettes() {
    for (title, preset, out_path) in [
        (
            "Einstein-Ring Galaxy Lensing",
            presets::PRESET_EINSTEIN_RING_GALAXY_LENSING,
            "/tmp/einstein_ring_galaxy_lensing.png",
        ),
        (
            "Wormhole Lenia Soliton Portal",
            presets::PRESET_WORMHOLE_LENIA_PORTAL,
            "/tmp/wormhole_lenia_portal.png",
        ),
        (
            "Kerr Photon Fan & Frame-Dragged Shadow",
            presets::PRESET_KERR_PHOTON_FAN_SHADOW,
            "/tmp/kerr_photon_fan_3d.png",
        ),
    ] {
        let mut tab = RelativityTab::default();
        let fw = tab.framework_mut().unwrap();
        fw.apply_starter_card(title, Some("GeodesicPlaygroundTool"), Some(preset))
            .unwrap();
        fw.export.options.width = 960;
        fw.export.options.height = 600;
        let ctx = egui::Context::default();
        let _ = gui_framework::headless::run(&ctx, test_raw_input(Vec::new()), |ctx| {
            egui_plot::clear_last_plot_datasets(ctx);
            fw.export.show_modal = true;
            fw.queue_export(ExportFormat::Png);
            fw.show(ctx, "flagship_relativity_png");
        });
        let png = fw.export.queue.last_exported_bytes.as_deref().unwrap();
        let px = crate::test_isolation::decode_rgba_pixels(png).unwrap();
        let colors: HashSet<[u8; 4]> = px.into_iter().collect();
        assert!(
            colors.len() >= 8,
            "Expected rich PNG palette for {out_path}"
        );
        let _ = std::fs::write(
            crate::test_isolation::unique_temp_artifact_path(out_path),
            png,
        );
    }
}

#[test]
fn flagship_galactic_slingshot_png_export_has_distinct_palette() {
    let mut gal =
        crate::tabs::astrophysics::galactic_orbits_tool::GalacticOrbitSimulator::default();
    gal.launch_slingshot_probe(-2.2, -1.4, 125.0, 175.0);
    gal.launch_slingshot_probe(2.4, 1.1, -140.0, 155.0);
    for _ in 0..24 {
        gal.advance_burst();
    }
    let state_json = gal.save_state().unwrap();
    let mut astro = crate::tabs::astrophysics::AstrophysicsTab::default();
    assert!(astro.select_tool_by_name("GalacticOrbitSimulator"));
    let fw = astro.framework_mut().unwrap();
    fw.active_tool
        .as_mut()
        .unwrap()
        .try_load_state(&state_json)
        .unwrap();
    fw.export.options.width = 960;
    fw.export.options.height = 600;
    let ctx = egui::Context::default();
    let _ = gui_framework::headless::run(&ctx, test_raw_input(Vec::new()), |ctx| {
        egui_plot::clear_last_plot_datasets(ctx);
        fw.export.show_modal = true;
        fw.queue_export(ExportFormat::Png);
        fw.show(ctx, "flagship_galactic_png");
    });
    let gal_png = fw.export.queue.last_exported_bytes.as_deref().unwrap();
    let gal_px = crate::test_isolation::decode_rgba_pixels(gal_png).unwrap();
    let gal_colors: HashSet<[u8; 4]> = gal_px.into_iter().collect();
    assert!(gal_colors.len() >= 4);
    let _ = std::fs::write(
        crate::test_isolation::unique_temp_artifact_path("galactic_slingshot_orbits.png"),
        gal_png,
    );
}

#[test]
fn lensing_uploader_skips_idle_frames_and_uploads_on_mutations_and_contrast_changes() {
    use super::playground::{LENSING_HEIGHT, LENSING_WIDTH};
    use crate::framework::InteractiveTool;

    let mut tool = GeodesicPlaygroundTool::default();
    tool.state.view_mode = ViewportViewMode::LensingCamera2D;
    tool.state.is_playing = false;

    let ctx = egui::Context::default();
    let run_frame = |ctx: &egui::Context, tool: &mut GeodesicPlaygroundTool| {
        let _ = gui_framework::headless::run_central(ctx, test_raw_input(Vec::new()), |ui| {
            tool.show_inside(ui);
        });
    };

    run_frame(&ctx, &mut tool);
    assert_eq!(tool.lensing_uploader.upload_count(), 1);
    assert!(tool.lensing_texture.is_some());

    // Idle frames perform zero uploads.
    run_frame(&ctx, &mut tool);
    run_frame(&ctx, &mut tool);
    assert_eq!(tool.lensing_uploader.upload_count(), 1);

    // Parameter / deflection-table mutation triggers one fresh upload.
    tool.state.scale_radius = 2.6;
    tool.lensing_dirty = true;
    run_frame(&ctx, &mut tool);
    assert_eq!(tool.lensing_uploader.upload_count(), 2);
    run_frame(&ctx, &mut tool);
    assert_eq!(tool.lensing_uploader.upload_count(), 2);

    // Simulation step triggers one fresh upload.
    tool.step_lensing_backgrounds();
    run_frame(&ctx, &mut tool);
    assert_eq!(tool.lensing_uploader.upload_count(), 3);

    // High-contrast theme switch triggers one fresh upload.
    let mut hc_visuals = egui::Visuals::dark();
    hc_visuals.override_text_color = Some(egui::Color32::WHITE);
    hc_visuals.extreme_bg_color = egui::Color32::BLACK;
    ctx.set_visuals(hc_visuals);
    run_frame(&ctx, &mut tool);
    assert_eq!(tool.lensing_uploader.upload_count(), 4);
    run_frame(&ctx, &mut tool);
    assert_eq!(tool.lensing_uploader.upload_count(), 4);

    // Export builder still returns valid image regardless of clean state.
    let exported = tool.build_lensing_color_image();
    assert_eq!(exported.resolution(), [LENSING_WIDTH, LENSING_HEIGHT]);
}
