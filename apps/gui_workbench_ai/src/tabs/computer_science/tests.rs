#![cfg_attr(any(), verified(opt_out = "tests"))]

use crate::app::domain_bar::AcademicDomain;
use crate::framework::InteractiveToolExt;
use crate::framework::{InteractiveTool, ToolMetadata};
use crate::starter_gallery::StarterPresetMetadata;
use crate::tabs::computer_science::ComputerScienceTab;
use crate::tabs::ExplorerTab;
use eframe::egui;

#[test]
fn test_academic_domain_computer_science_roundtrip() {
    assert!(AcademicDomain::ALL.contains(&AcademicDomain::ComputerScience));
    assert_eq!(AcademicDomain::ComputerScience.name(), "Computer Science");
    assert_eq!(
        AcademicDomain::from_str("Computer Science"),
        Some(AcademicDomain::ComputerScience)
    );
    assert_eq!(
        AcademicDomain::from_str("cs"),
        Some(AcademicDomain::ComputerScience)
    );
    assert_eq!(
        AcademicDomain::from_str("computer_science"),
        Some(AcademicDomain::ComputerScience)
    );
}

#[test]
fn test_computer_science_tab_registers_all_seven_tools_and_presets() {
    let cs_tools: Vec<&ToolMetadata> = inventory::iter::<ToolMetadata>
        .into_iter()
        .filter(|t| t.domain == "cs")
        .collect();
    assert_eq!(cs_tools.len(), 7, "Expected exactly 7 CS tools");

    let cs_presets: Vec<&StarterPresetMetadata> = inventory::iter::<StarterPresetMetadata>
        .into_iter()
        .filter(|p| p.domain == "cs")
        .collect();
    assert!(
        cs_presets.len() >= 7,
        "Expected at least one starter preset per CS tool"
    );

    let tab = ComputerScienceTab::default();
    assert_eq!(tab.name(), "Computer Science");
    assert_eq!(tab.academic_domain(), "Computer Science");
}

#[test]
fn test_all_seven_cs_tools_render_and_roundtrip_state() {
    let cs_tools: Vec<&ToolMetadata> = inventory::iter::<ToolMetadata>
        .into_iter()
        .filter(|t| t.domain == "cs")
        .collect();
    let ctx = egui::Context::default();
    for meta in cs_tools {
        let mut tool: Box<dyn InteractiveTool> = (meta.build)();
        assert_eq!(tool.domain(), "cs");
        assert!(tool.has_finite_parameters());
        assert!(!tool.theory().theory_description().is_empty());

        let saved = tool
            .save_state()
            .expect("Every CS tool must serialize state");
        let rev_before = tool.state_revision();
        tool.try_load_state(&saved)
            .expect("Every CS tool must reload its own serialized state");
        assert_eq!(tool.state_revision(), rev_before);

        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0_f32, 720.0_f32),
            )),
            ..Default::default()
        };
        let _ = ctx.run(raw_input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                tool.show_inside(ui);
            });
        });
    }
}

#[test]
fn test_cs_tools_resolve_validated_maturity_badge() {
    let tier = crate::framework::maturity_badge::resolve_tool_maturity_tier(
        "FormalVerificationTool",
        "cs",
        None,
    );
    assert_eq!(
        tier,
        oxidizemath::scientific_metadata::theory::MaturityTier::Validated
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_computer_science_workbench_renders_dark_preview_png() {
    let out = std::env::var_os("CS_SCREENSHOT_OUT").map_or_else(
        || crate::test_isolation::unique_temp_artifact_path("cs_workbench_preview.png"),
        std::path::PathBuf::from,
    );
    let mut tab = ComputerScienceTab::default();
    let _ = tab.select_tool_by_name("Formal Verification");
    crate::test_rasterizer::render_ui_to_png(
        crate::app::theme::ThemeMode::Dark,
        [1280, 800],
        &out,
        |ui| {
            if let Some(fw) = tab.framework_mut() {
                fw.show_inside(ui, "cs");
            }
        },
    );
    assert!(out.exists(), "Expected rendered PNG at {}", out.display());
}
