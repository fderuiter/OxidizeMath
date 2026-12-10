#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::presets::{
    PRESET_ECON_ECONOMETRICS, PRESET_ECON_MACRO, PRESET_ECON_SOCIAL_CHOICE, PRESET_ECON_TIME_SERIES,
};
use super::state::{EconomicsState, EconomicsView};
use super::EconomicsWorkbenchTool;
use crate::framework::InteractiveTool;
use crate::framework::InteractiveToolExt;
use eframe::egui;

#[test]
fn test_economics_all_four_views_compute_cleanly() {
    let mut tool = EconomicsWorkbenchTool::default();
    for view in EconomicsView::ALL {
        tool.state.view = view;
        tool.recompute_active_view();
        assert!(
            !tool.export_datasets().is_empty(),
            "Expected non-empty export dataset for view {view:?}"
        );
    }
    assert!(tool.econ_cache.as_ref().unwrap().error.is_none());
    assert!(tool.macro_cache.as_ref().unwrap().error.is_none());
    assert!(tool.social_cache.as_ref().unwrap().error.is_none());
    assert!(tool.ts_cache.as_ref().unwrap().error.is_none());
}

#[test]
fn test_economics_presets_roundtrip_and_reject_unknown_or_oversized_shapley() {
    for preset in [
        PRESET_ECON_ECONOMETRICS,
        PRESET_ECON_MACRO,
        PRESET_ECON_SOCIAL_CHOICE,
        PRESET_ECON_TIME_SERIES,
    ] {
        let mut tool = EconomicsWorkbenchTool::default();
        tool.import_preset_json(preset)
            .expect("valid Economics preset");
        let exported = tool.export_preset_json().expect("export Economics preset");
        let mut restored = EconomicsWorkbenchTool::default();
        restored
            .import_preset_json(&exported)
            .expect("roundtrip import");
        assert_eq!(restored.save_state(), tool.save_state());
    }

    let bad_state = EconomicsState {
        shapley_players: 21,
        ..Default::default()
    };
    assert!(bad_state.validate().is_err());

    let mut tool = EconomicsWorkbenchTool::default();
    assert!(tool.try_load_state(r#"{"unknown_field":1}"#).is_err());
}

#[test]
fn test_economics_workbench_renders_headless_without_panic() {
    let ctx = egui::Context::default();
    let mut tool = EconomicsWorkbenchTool::default();
    for view in EconomicsView::ALL {
        tool.state.view = view;
        tool.recompute_active_view();
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1280.0, 800.0),
                )),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    tool.show_inside(ui);
                });
            },
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_economics_workbench_renders_png_snapshot() {
    let mut tool = EconomicsWorkbenchTool::default();
    tool.state.view = EconomicsView::Econometrics;
    tool.recompute_active_view();
    let out_path = std::env::temp_dir().join("economics_econometrics_workbench.png");
    crate::test_rasterizer::render_ui_to_png(
        crate::app::ThemeMode::Dark,
        [1280, 800],
        &out_path,
        |ui| {
            tool.show_inside(ui);
        },
    );
    assert!(out_path.exists());
}
