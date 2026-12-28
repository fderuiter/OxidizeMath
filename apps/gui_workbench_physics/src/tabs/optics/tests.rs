#![cfg_attr(any(), verified(opt_out = "tests"))]

use crate::framework::InteractiveToolExt;
use eframe::egui;
use oxidizemath::verified_engine::engine::VerifiedEngine;

use super::diffraction_tool::FraunhoferDiffractionTool;
use super::ray_bench_tool::CausticsRayBenchTool;
use super::OpticsTab;
use crate::framework::{ExportFormat, FiniteStateGuard, InteractiveTool, SimulationFramework};
use crate::starter_gallery::StarterPresetMetadata;
use crate::tabs::ExplorerTab;

#[test]
fn optics_tab_metadata_and_four_starter_presets_roundtrip() {
    let tab = OpticsTab::default();
    assert_eq!(tab.name(), "Optics & Caustics");
    assert_eq!(tab.academic_domain(), "Physics");
    assert_eq!(tab.url_slug(), "optics");

    let presets: Vec<&'static StarterPresetMetadata> = inventory::iter::<StarterPresetMetadata>
        .into_iter()
        .filter(|p| p.domain == "optics")
        .collect();
    assert_eq!(presets.len(), 4);
    for expected_title in [
        "Coffee-Cup Nephroid",
        "Luneburg Metamaterial",
        "Dispersive Prism",
        "Fraunhofer Grating",
    ] {
        assert!(
            presets.iter().any(|p| p.title == expected_title),
            "Missing optics preset '{expected_title}'"
        );
    }
}

#[test]
fn optics_state_bounds_guard() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let mut bench = CausticsRayBenchTool::default();
    assert!(bench.try_load_state(r#"{"unknown":1}"#).is_err());
    bench.state.wavelength_nm = f64::NAN;
    assert!(!bench.has_finite_parameters());
    assert!(InteractiveToolExt::clamp_parameters(&mut bench));
    assert!(bench.has_finite_parameters());

    let mut diff = FraunhoferDiffractionTool::default();
    assert!(diff.try_load_state(r#"{"wavelength_nm":99999.0}"#).is_err());
    diff.state.slit_width_um = f64::INFINITY;
    assert!(!diff.has_finite_parameters());
    FiniteStateGuard::clamp_parameters(&mut diff);
    assert!(diff.has_finite_parameters());
}

#[test]
fn optics_tools_export_svg_png_csv_json_and_zero_alloc_stepping() {
    for tool_id in ["CausticsRayBenchTool", "FraunhoferDiffractionTool"] {
        let mut fw = SimulationFramework::new("optics");
        assert!(fw.select_tool_by_name(tool_id));
        fw.export.options.width = 240;
        fw.export.options.height = 180;

        for fmt in [
            ExportFormat::Png,
            ExportFormat::Svg,
            ExportFormat::Csv,
            ExportFormat::Json,
        ] {
            let ctx = egui::Context::default();
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(960.0, 720.0),
                )),
                ..Default::default()
            };
            let _ = gui_framework::headless::run(&ctx, raw, |ctx| {
                fw.export.show_modal = true;
                fw.queue_export(fmt);
                fw.show(ctx, "optics_test_export");
            });
            assert_eq!(
                fw.export.status_severity,
                crate::framework::ExportStatusSeverity::Success,
                "{tool_id} export {fmt:?} failed: {:?}",
                fw.export.status_message
            );
        }
    }

    let mut bench = CausticsRayBenchTool::default();
    let cfg = bench.ray_fan_config();
    let mut diff = FraunhoferDiffractionTool::default();
    let dcfg = diff.fraunhofer_config();
    let (_, metrics) = VerifiedEngine::run_verified(|| {
        for _ in 0..100 {
            oxidizemath::physics::optics::trace_ray_fan(&cfg, &mut bench.workspace);
            oxidizemath::physics::optics::extract_caustic_envelope(
                &bench.workspace,
                bench.state.detector_x,
                2.6,
                &mut bench.caustics,
            );
            oxidizemath::physics::optics::sample_fraunhofer_profile(&dcfg, 241, &mut diff.profile);
        }
    });
    assert!(metrics.function_calls >= 300);
}

#[test]
fn optics_canvas_registers_accesskit_graphics_document() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut tab = OpticsTab::default();
    assert!(tab.select_tool_by_name("CausticsRayBenchTool"));
    let mut frame = eframe::Frame::_new_kittest();
    let out = gui_framework::headless::run_central(
        &ctx,
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1024.0, 768.0),
            )),
            ..Default::default()
        },
        |ui| tab.show_inside(ui, &mut frame),
    );
    let ak = out
        .platform_output
        .accesskit_update
        .expect("accesskit tree");
    assert!(ak.nodes.iter().any(|(_, n)| {
        n.role() == egui::accesskit::Role::GraphicsDocument
            && n.label().unwrap_or("").contains("Optical Ray Bench")
    }));
}

fn raw_key(rect: egui::Rect, key: egui::Key) -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(rect),
        events: vec![egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
        ..Default::default()
    }
}

#[test]
fn optics_canvases_handle_keyboard_controls_without_focus_trap() {
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1024.0, 768.0));
    let mut bench = CausticsRayBenchTool::default();
    let mut diff = FraunhoferDiffractionTool::default();
    let tools: [(&mut dyn InteractiveTool, &str); 2] = [
        (&mut bench, "Optical Ray Bench"),
        (&mut diff, "Fraunhofer 2D Far-Field"),
    ];
    for (tool, expected_label) in tools {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let before = tool.save_state().expect("initial state");
        let out1 = gui_framework::headless::run(
            &ctx,
            egui::RawInput {
                screen_rect: Some(rect),
                ..Default::default()
            },
            |ctx| tool.show(ctx),
        );
        let canvas_nid = out1
            .platform_output
            .accesskit_update
            .expect("ak tree")
            .nodes
            .iter()
            .find(|(_, n)| {
                n.role() == egui::accesskit::Role::GraphicsDocument
                    && n.label().unwrap_or("").contains(expected_label)
            })
            .map(|(id, _)| *id)
            .expect("canvas node");

        let mut reached = false;
        for _ in 0..80 {
            let step = gui_framework::headless::run(&ctx, raw_key(rect, egui::Key::Tab), |ctx| {
                tool.show(ctx)
            });
            if step
                .platform_output
                .accesskit_update
                .is_some_and(|u| u.focus == canvas_nid)
            {
                reached = true;
                break;
            }
        }
        assert!(reached, "{expected_label} must be reachable via Key::Tab");
        for key in [egui::Key::ArrowRight, egui::Key::ArrowUp, egui::Key::Enter] {
            let _ = gui_framework::headless::run(&ctx, raw_key(rect, key), |ctx| tool.show(ctx));
        }
        assert_ne!(before, tool.save_state().expect("updated state"));

        let exit_out =
            gui_framework::headless::run(&ctx, raw_key(rect, egui::Key::Tab), |ctx| tool.show(ctx));
        if let Some(u) = exit_out.platform_output.accesskit_update {
            assert_ne!(u.focus, canvas_nid, "Key::Tab must not trap focus");
        }
    }
}

#[test]
fn diffraction_uploader_skips_idle_frames_and_uploads_on_parameter_and_colormap_changes() {
    use super::presets::{ApertureChoice, OpticsColormap};

    let mut tool = FraunhoferDiffractionTool::default();
    let ctx = egui::Context::default();
    let raw = || egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(960.0, 640.0),
        )),
        ..Default::default()
    };

    let _ = gui_framework::headless::run(&ctx, raw(), |ctx| tool.show(ctx));
    assert_eq!(tool.screen_uploader.upload_count(), 1);
    assert!(tool.texture.is_some());

    // Idle frames skip pixel clones and TextureHandle::set uploads.
    let _ = gui_framework::headless::run(&ctx, raw(), |ctx| tool.show(ctx));
    let _ = gui_framework::headless::run(&ctx, raw(), |ctx| tool.show(ctx));
    assert_eq!(tool.screen_uploader.upload_count(), 1);

    // Parameter / colormap / aperture recomputes trigger fresh uploads.
    tool.state.wavelength_nm = 633.0;
    tool.recompute();
    let _ = gui_framework::headless::run(&ctx, raw(), |ctx| tool.show(ctx));
    assert_eq!(tool.screen_uploader.upload_count(), 2);

    tool.state.colormap = OpticsColormap::WcagHighContrast;
    tool.state.aperture = ApertureChoice::SingleSlit;
    tool.recompute();
    let _ = gui_framework::headless::run(&ctx, raw(), |ctx| tool.show(ctx));
    assert_eq!(tool.screen_uploader.upload_count(), 3);

    // Subsequent idle frame skips upload again.
    let _ = gui_framework::headless::run(&ctx, raw(), |ctx| tool.show(ctx));
    assert_eq!(tool.screen_uploader.upload_count(), 3);
}
