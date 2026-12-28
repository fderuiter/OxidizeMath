#![cfg_attr(any(), verified(opt_out = "tests"))]

use crate::app::AcademicDomain;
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
        let _ = gui_framework::headless::run_central(&ctx, raw_input, |ui| {
            tool.show_inside(ui);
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

fn tab_key_raw_input() -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280.0_f32, 720.0_f32),
        )),
        events: vec![egui::Event::Key {
            key: egui::Key::Tab,
            physical_key: Some(egui::Key::Tab),
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
        ..Default::default()
    }
}

fn assert_fv_tab_reaches_canvas(
    ctx: &egui::Context,
    tool: &mut super::formal_verification::FormalVerificationTool,
    graphics_nodes: &[egui::accesskit::NodeId],
) {
    let mut reached = false;
    for _ in 0..160 {
        let tab_out = gui_framework::headless::run(ctx, tab_key_raw_input(), |ctx| tool.show(ctx));
        if let Some(upd) = tab_out.platform_output.accesskit_update {
            if graphics_nodes.contains(&upd.focus) {
                reached = true;
                break;
            }
        }
    }
    assert!(
        reached,
        "FormalVerificationTool implication graph must be reachable via Key::Tab"
    );
}

#[test]
fn test_formal_verification_canvas_accessibility_and_tab_focus() {
    let mut tool = super::formal_verification::FormalVerificationTool::default();
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280.0_f32, 720.0_f32),
        )),
        ..Default::default()
    };
    let _ = gui_framework::headless::run(&ctx, raw.clone(), |ctx| tool.show(ctx));
    let out = gui_framework::headless::run(&ctx, raw, |ctx| tool.show(ctx));
    let update = out
        .platform_output
        .accesskit_update
        .expect("FormalVerificationTool must emit an AccessKit update");

    assert!(
        update
            .nodes
            .iter()
            .all(|(_, n)| n.role() != egui::accesskit::Role::Canvas),
        "FormalVerificationTool must not emit forbidden Role::Canvas nodes"
    );

    let graphics_nodes: Vec<egui::accesskit::NodeId> = update
        .nodes
        .iter()
        .filter_map(|(id, node)| {
            let is_doc = node.role() == egui::accesskit::Role::GraphicsDocument;
            let label = node.label().unwrap_or_default();
            let value = node.value().unwrap_or_default();
            let focusable = node.supports_action(egui::accesskit::Action::Focus);
            (is_doc
                && label.contains("Implication Graph")
                && value.contains("SATISFIABLE")
                && value.contains("vars")
                && focusable)
                .then_some(*id)
        })
        .collect();
    assert!(
        !graphics_nodes.is_empty(),
        "FormalVerificationTool must register a labeled, focusable GraphicsDocument node"
    );
    assert_fv_tab_reaches_canvas(&ctx, &mut tool, &graphics_nodes);
}

fn run_fv_export_frame(
    framework: &mut crate::framework::SimulationFramework,
    format: crate::framework::ExportFormat,
) {
    let ctx = egui::Context::default();
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1024.0_f32, 768.0_f32),
        )),
        ..Default::default()
    };
    let _ = gui_framework::headless::run(&ctx, raw, |ctx| {
        egui_plot::clear_last_plot_datasets(ctx);
        framework.export.show_modal = true;
        framework.queue_export(format);
        framework.show(ctx, "fv_export_test");
    });
}

fn assert_fv_modal_figure_exports(label: &str, fw: &mut crate::framework::SimulationFramework) {
    use crate::framework::{ExportFormat, ExportStatusSeverity};

    run_fv_export_frame(fw, ExportFormat::Png);
    assert_eq!(fw.export.status_severity, ExportStatusSeverity::Success);
    let png = fw
        .export
        .queue
        .last_exported_bytes
        .as_deref()
        .expect("Missing PNG bytes");
    let pixels = crate::test_isolation::decode_rgba_pixels(png).expect("Valid PNG");
    let unique: std::collections::HashSet<[u8; 4]> = pixels.into_iter().collect();
    assert!(
        unique.len() >= 2,
        "PNG export for {label} must not be blank"
    );

    run_fv_export_frame(fw, ExportFormat::Svg);
    assert_eq!(fw.export.status_severity, ExportStatusSeverity::Success);
    let svg = fw
        .export
        .queue
        .last_exported_content
        .as_deref()
        .expect("Missing SVG");
    assert!(
        svg.contains("<svg") && svg.len() > 250,
        "SVG empty for {label}"
    );
}

fn assert_fv_modal_dataset_exports(label: &str, fw: &mut crate::framework::SimulationFramework) {
    use crate::framework::{ExportFormat, ExportStatusSeverity};

    run_fv_export_frame(fw, ExportFormat::Csv);
    assert_eq!(fw.export.status_severity, ExportStatusSeverity::Success);
    let csv = fw
        .export
        .queue
        .last_exported_content
        .as_deref()
        .expect("Missing CSV");
    assert!(
        csv.lines().count() >= 2,
        "CSV must contain header and rows for {label}"
    );

    run_fv_export_frame(fw, ExportFormat::Json);
    assert_eq!(fw.export.status_severity, ExportStatusSeverity::Success);
    let json = fw
        .export
        .queue
        .last_exported_content
        .as_deref()
        .expect("Missing JSON");
    let parsed: serde_json::Value =
        serde_json::from_str(json).expect("JSON export must be valid RFC 8259 JSON");
    assert!(
        !parsed.is_null(),
        "JSON export must be non-null for {label}"
    );
}

fn assert_fv_mode_exports(label: &str, state_json: &str) {
    let mut tool = super::formal_verification::FormalVerificationTool::default();
    tool.try_load_state(state_json)
        .unwrap_or_else(|e| panic!("Failed to load state for {label}: {e}"));

    let prims = tool.export_plot_primitives();
    assert!(
        plot_workbench::export_primitives::has_drawable_primitives(&prims),
        "Cold-path plot primitives empty for {label}"
    );
    let tables = tool.export_tables();
    assert!(
        tables
            .iter()
            .any(crate::framework::ExportTable::is_non_empty),
        "Cold-path export_tables empty for {label}"
    );
    let datasets = tool.export_datasets();
    assert!(
        plot_workbench::export_primitives::has_finite_dataset_points(&datasets),
        "Cold-path export_datasets empty for {label}"
    );

    let mut fw = crate::framework::SimulationFramework::new("__fv_test__");
    fw.export.options.width = 320;
    fw.export.options.height = 240;
    fw.active_tool = Some(Box::new(tool));
    assert_fv_modal_figure_exports(label, &mut fw);
    assert_fv_modal_dataset_exports(label, &mut fw);
}

#[test]
fn test_formal_verification_cold_and_modal_exports_across_all_modes() {
    let cases = [
        (
            "CdclSat",
            r#"{"mode":"CdclSat","cnf_text":"(x1 v !x2) & (!x1 v x3)","smt_bound":3,"dfa_word":"0110","ctl_formula_idx":0,"ltl_property_idx":0,"max_conflicts":256}"#,
        ),
        (
            "CdclSat_empty_cnf",
            r#"{"mode":"CdclSat","cnf_text":"???","smt_bound":3,"dfa_word":"0110","ctl_formula_idx":0,"ltl_property_idx":0,"max_conflicts":256}"#,
        ),
        (
            "DiffLogicSmt",
            r#"{"mode":"DiffLogicSmt","cnf_text":"","smt_bound":2,"dfa_word":"0110","ctl_formula_idx":0,"ltl_property_idx":0,"max_conflicts":256}"#,
        ),
        (
            "DfaAutomata",
            r#"{"mode":"DfaAutomata","cnf_text":"","smt_bound":3,"dfa_word":"10110","ctl_formula_idx":0,"ltl_property_idx":0,"max_conflicts":256}"#,
        ),
        (
            "CtlLtlModelCheck",
            r#"{"mode":"CtlLtlModelCheck","cnf_text":"","smt_bound":3,"dfa_word":"0110","ctl_formula_idx":1,"ltl_property_idx":2,"max_conflicts":256}"#,
        ),
    ];
    for (label, state_json) in cases {
        assert_fv_mode_exports(label, state_json);
    }
}
