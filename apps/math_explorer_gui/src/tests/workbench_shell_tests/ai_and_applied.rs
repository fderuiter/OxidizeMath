#![cfg(test)]
#![cfg_attr(any(), verified(opt_out = "tests"))]

use crate::app::{MathExplorerApp, ThemeMode, ViewportLayout, WorkspaceSessionManager};
use eframe::egui::{self, vec2, Pos2, RawInput, Rect};

#[cfg(all(
    feature = "ai",
    feature = "physics",
    feature = "epidemiology",
    feature = "applied"
))]
#[test]
fn test_split_pane_coexistence_with_chaos_epidemiology_and_clinical_trials() {
    use eframe::App;

    let mut app = MathExplorerApp::default();
    app.viewport_layout = ViewportLayout::SplitHorizontal;
    let ai_idx = app
        .tabs
        .iter()
        .position(|t| t.name() == "Artificial Intelligence")
        .expect("AiTab registered");
    assert!(app.tabs[ai_idx].select_tool_by_name("ClosedLoopControlTool"));

    for partner_name in ["Chaos Theory", "Epidemiology", "Clinical Trials"] {
        let partner_idx = app
            .tabs
            .iter()
            .position(|t| t.name() == partner_name)
            .unwrap_or_else(|| panic!("Missing tab {partner_name}"));
        app.set_pane_tab(0, ai_idx);
        app.set_pane_tab(1, partner_idx);

        let ctx = egui::Context::default();
        let mut frame = eframe::Frame::_new_kittest();
        let _ = gui_framework::headless::run(
            &ctx,
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1440.0, 900.0))),
                ..Default::default()
            },
            |c| c.root_ui(|ui| app.ui(ui, &mut frame)),
        );
    }
}

#[cfg(feature = "applied")]
#[test]
fn test_optimization_tab_autodiscovery_and_three_theme_rendering() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut frame = eframe::Frame::_new_kittest();
    let mut app = MathExplorerApp::default();
    let idx = app
        .tabs
        .iter()
        .position(|t| t.url_slug() == "optimization")
        .expect("OptimizationTab must be auto-discovered");
    assert_eq!(app.tabs[idx].name(), "Optimization");
    assert_eq!(app.tabs[idx].academic_domain(), "Applied Math");
    app.select_tab(&ctx, idx);
    for tool_id in [
        "LpSimplexTool",
        "QpActiveSetTool",
        "ConstrainedContourTool",
        "ParetoWorkbenchTool",
    ] {
        assert!(app.tabs[idx].select_tool_by_name(tool_id));
        for theme in [ThemeMode::Dark, ThemeMode::Light, ThemeMode::HighContrast] {
            app.theme = theme;
            let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
                ctx.root_ui(|ui| eframe::App::ui(&mut app, ui, &mut frame));
            });
        }
    }
}

#[cfg(feature = "applied")]
#[test]
fn test_paradox_lab_autodiscovery_and_three_theme_rendering() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut frame = eframe::Frame::_new_kittest();
    let mut app = MathExplorerApp::default();
    let idx = app
        .tabs
        .iter()
        .position(|t| t.url_slug() == "paradox_lab")
        .expect("ParadoxLabTab must be auto-discovered by build.rs");
    assert_eq!(app.tabs[idx].name(), "Paradox Lab");
    assert_eq!(app.tabs[idx].academic_domain(), "Applied Math");
    app.select_tab(&ctx, idx);
    for tool_id in ["ParrondoParadoxTool", "BraessNetworkParadoxTool"] {
        assert!(app.tabs[idx].select_tool_by_name(tool_id));
        for theme in [ThemeMode::Dark, ThemeMode::Light, ThemeMode::HighContrast] {
            app.theme = theme;
            let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
                ctx.root_ui(|ui| eframe::App::ui(&mut app, ui, &mut frame));
            });
        }
    }
}

#[cfg(feature = "applied")]
#[test]
fn test_favoritism_workspace_undo_and_mws_envelope() {
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut mgr = WorkspaceSessionManager::default();
    let fav_idx = app
        .tabs
        .iter()
        .position(|t| t.name() == "Favoritism")
        .expect("Favoritism tab registered");
    app.selected_tab = fav_idx;
    mgr.track_frame_changes(&ctx, &app);
    assert!(!mgr.can_undo());

    let baseline_tab_json = app.tabs[fav_idx].save_state().unwrap();
    app.tabs[fav_idx].load_state(r#"{"selected_child_index":0,"new_child_name":"Undo Check"}"#);
    mgr.track_frame_changes(&ctx, &app);
    assert!(mgr.can_undo());

    let mws = mgr.create_envelope(app.get_app_state());
    let parsed = mgr.parse_envelope(&mws).unwrap();
    assert!(parsed.tab_states["Favoritism"].contains("Undo Check"));

    let prev = mgr.pop_undo().expect("undo snapshot");
    assert_eq!(prev.tab_states["Favoritism"], baseline_tab_json);
}
