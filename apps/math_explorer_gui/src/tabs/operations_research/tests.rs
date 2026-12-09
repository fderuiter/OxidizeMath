#![cfg_attr(any(), verified(opt_out = "tests"))]

use crate::framework::InteractiveToolExt;
use super::presets::{
    PRESET_OR_INVENTORY, PRESET_OR_NETWORK, PRESET_OR_ROUTING, PRESET_OR_SCHEDULING,
};
use super::state::{OrState, OrView};
use super::OrWorkbenchTool;
use crate::framework::InteractiveTool;
use eframe::egui;

#[test]
fn test_or_all_four_views_compute_and_reuse_scratch() {
    let mut tool = OrWorkbenchTool::default();
    let initial_cap = tool.scratch.byte_capacity();
    assert!(initial_cap >= 128 * 1024);

    for view in OrView::ALL {
        tool.state.view = view;
        tool.recompute_active_view();
        assert!(
            !tool.export_datasets().is_empty(),
            "Expected non-empty export dataset for view {view:?}"
        );
    }
    assert!(tool.inventory_cache.as_ref().unwrap().error.is_none());
    assert!(tool.network_cache.as_ref().unwrap().error.is_none());
    assert!(tool.routing_cache.as_ref().unwrap().error.is_none());
    assert!(tool.scheduling_cache.as_ref().unwrap().error.is_none());
    assert!(tool.scratch.byte_capacity() >= initial_cap);
}

#[test]
fn test_or_presets_roundtrip_and_reject_unknown_or_oversized_tsp() {
    for preset in [
        PRESET_OR_INVENTORY,
        PRESET_OR_NETWORK,
        PRESET_OR_ROUTING,
        PRESET_OR_SCHEDULING,
    ] {
        let mut tool = OrWorkbenchTool::default();
        tool.import_preset_json(preset).expect("valid OR preset");
        let exported = tool.export_preset_json().expect("export OR preset");
        let mut restored = OrWorkbenchTool::default();
        restored
            .import_preset_json(&exported)
            .expect("roundtrip import");
        assert_eq!(restored.save_state(), tool.save_state());
    }

    let bad_state = OrState {
        routing_nodes: 25,
        ..Default::default()
    };
    assert!(bad_state.validate().is_err());

    let mut tool = OrWorkbenchTool::default();
    assert!(tool.try_load_state(r#"{"unknown_field":1}"#).is_err());
}

#[test]
fn test_or_workbench_renders_headless_without_panic() {
    let ctx = egui::Context::default();
    let mut tool = OrWorkbenchTool::default();
    for view in OrView::ALL {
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
fn test_or_workbench_renders_png_snapshot() {
    let mut tool = OrWorkbenchTool::default();
    tool.state.view = OrView::Scheduling;
    tool.recompute_active_view();
    let out_path = std::env::temp_dir().join("or_scheduling_workbench.png");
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
