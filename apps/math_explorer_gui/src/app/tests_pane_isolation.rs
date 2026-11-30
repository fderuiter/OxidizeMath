#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::*;
use eframe::egui;
use eframe::App;

fn run_screen_events(ctx: &egui::Context, app: &mut MathExplorerApp, events: Vec<egui::Event>) {
    let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 900.0));
    let mut frame = eframe::Frame::_new_kittest();
    let input = egui::RawInput {
        screen_rect: Some(screen),
        events,
        ..Default::default()
    };
    let _ = ctx.run(input, |c| app.update(c, &mut frame));
}

fn pane_tool_state(app: &mut MathExplorerApp, pane: usize) -> String {
    app.pane_tab_mut(pane)
        .unwrap()
        .framework()
        .unwrap()
        .active_tool
        .as_ref()
        .unwrap()
        .save_state()
        .unwrap()
}

#[test]
fn test_quad_focus_click_routes_domain_bar() {
    let _guard = crate::reflective_ui::tests::TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    if app.tabs.len() < 2 {
        return;
    }
    app.set_layout(ViewportLayout::QuadGrid);
    for p in 0..4 {
        app.set_pane_tab(p, 0);
    }
    run_screen_events(
        &ctx,
        &mut app,
        vec![egui::Event::PointerButton {
            pos: egui::pos2(200.0, 750.0),
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    assert_eq!(app.focused_pane, 2);
    domain_bar::select_tab(&mut app, &ctx, 1);
    assert_eq!(app.pane_tabs[2], 1);
    assert_eq!(app.pane_tabs[0], 0);
}

#[test]
fn test_quad_typing_focus_routes_command_palette() {
    let _guard = crate::reflective_ui::tests::TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let Some(epi_idx) = app.tabs.iter().position(|t| t.name() == "Epidemiology") else {
        return;
    };
    app.set_layout(ViewportLayout::QuadGrid);
    for p in 0..4 {
        app.set_pane_tab(p, 0);
    }
    // Hovering Pane 3 while typing must NOT steal focus away from Pane 0.
    run_screen_events(
        &ctx,
        &mut app,
        vec![
            egui::Event::PointerMoved(egui::pos2(950.0, 750.0)),
            egui::Event::Text("x".to_string()),
        ],
    );
    assert_eq!(app.focused_pane, 0);

    // Clicking Pane 3 focuses Pane 3 and routes subsequent Command Palette selection there.
    run_screen_events(
        &ctx,
        &mut app,
        vec![egui::Event::PointerButton {
            pos: egui::pos2(950.0, 750.0),
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    assert_eq!(app.focused_pane, 3);
    app.command_palette.open();
    app.command_palette.query = "NetworkPropagationTool".to_string();
    run_screen_events(&ctx, &mut app, Vec::new());
    let enter = egui::Event::Key {
        key: egui::Key::Enter,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    };
    run_screen_events(&ctx, &mut app, vec![enter]);
    assert_eq!(app.pane_tabs[3], epi_idx);
    assert_eq!(app.pane_tabs[0], 0);
    let tool_name = app
        .pane_tab(3)
        .unwrap()
        .framework()
        .unwrap()
        .active_tool
        .as_ref()
        .unwrap()
        .name();
    assert_eq!(tool_name, "Network Propagation");
}

#[test]
fn test_same_domain_swap_panes_and_session_undo_redo_persistence() {
    let _guard = crate::reflective_ui::tests::TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let Some(epi_idx) = app.tabs.iter().position(|t| t.name() == "Epidemiology") else {
        return;
    };
    app.set_layout(ViewportLayout::SplitVertical);
    app.set_pane_tab(0, epi_idx);
    app.set_pane_tab(1, epi_idx);
    app.focus_pane(1);
    for (pane, beta) in [(0, 0.25), (1, 2.75)] {
        let fw = app.pane_tab_mut(pane).unwrap().framework_mut().unwrap();
        assert!(fw.select_tool_by_name("SirTool"));
        fw.active_tool.as_mut().unwrap().load_state(&format!(
            r#"{{"n":1000.0,"i0":10.0,"beta":{beta},"gamma":0.1,"duration":100.0}}"#
        ));
    }
    run_screen_events(&ctx, &mut app, Vec::new());
    app.swap_panes();
    let swapped_state = app.get_app_state();
    app.session_manager.track_state_changes(&ctx, swapped_state);
    assert!(pane_tool_state(&mut app, 0).contains("\"beta\":2.75"));
    assert!(pane_tool_state(&mut app, 1).contains("\"beta\":0.25"));

    let saved_json = app.save_state_to_json();
    let mut restored = MathExplorerApp::default();
    restored.load_state_from_json(&saved_json);
    assert_eq!(restored.focused_pane, 1);
    assert!(pane_tool_state(&mut restored, 0).contains("\"beta\":2.75"));
    assert!(pane_tool_state(&mut restored, 1).contains("\"beta\":0.25"));

    assert!(app.session_manager.can_undo());
    app.undo();
    assert!(pane_tool_state(&mut app, 0).contains("\"beta\":0.25"));
    assert!(pane_tool_state(&mut app, 1).contains("\"beta\":2.75"));
    assert!(app.session_manager.can_redo());
    app.redo();
    assert!(pane_tool_state(&mut app, 0).contains("\"beta\":2.75"));
    assert!(pane_tool_state(&mut app, 1).contains("\"beta\":0.25"));
}

#[test]
fn test_single_pane_startup_allocates_only_primary_catalog() {
    let app = MathExplorerApp::default();
    assert_eq!(app.viewport_layout, ViewportLayout::Single);
    assert_eq!(app.active_secondary_slot_count(), 0);
    assert_eq!(app.focused_pane, 0);
}

#[test]
fn test_quad_pane_contexts_inherit_active_theme_palette() {
    let _guard = crate::reflective_ui::tests::lock_test_mutex();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    app.set_layout(ViewportLayout::QuadGrid);
    for p in 0..4 {
        app.set_pane_tab(p, p % app.tabs.len().max(1));
    }

    for mode in [ThemeMode::Dark, ThemeMode::Light, ThemeMode::HighContrast] {
        app.theme = mode;
        run_screen_events(&ctx, &mut app, Vec::new());
        let root_visuals = &ctx.style().visuals;
        assert_eq!(
            ThemeMode::from_visuals(root_visuals),
            mode,
            "Unified quad viewport did not apply ThemeMode::{mode:?}"
        );
        assert_eq!(
            SemanticPalette::from_visuals(root_visuals),
            mode.palette(),
            "Unified quad viewport did not resolve SemanticPalette for {mode:?}"
        );
        assert_eq!(app.active_secondary_slot_count(), 3);
    }
}

#[test]
fn test_select_primary_tab_preserves_focused_secondary_pane() {
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    if app.tabs.len() < 3 {
        return;
    }
    app.set_layout(ViewportLayout::SplitHorizontal);
    app.set_pane_tab(0, 0);
    app.set_pane_tab(1, 1);
    app.focus_pane(1);

    domain_bar::select_primary_tab(&mut app, &ctx, 2);
    assert_eq!(app.selected_tab, 2);
    assert_eq!(app.pane_tabs[0], 2);
    assert_eq!(app.pane_tabs[1], 1);
    assert_eq!(app.focused_pane, 1);
}

#[test]
fn test_pre_render_swap_panes_does_not_leak_stale_catalog_state() {
    let mut app = MathExplorerApp::default();
    let Some(epi_idx) = app.tabs.iter().position(|t| t.name() == "Epidemiology") else {
        return;
    };
    let other_idx = usize::from(epi_idx == 0);
    {
        let fw = app.tabs[epi_idx].framework_mut().unwrap();
        assert!(fw.select_tool_by_name("SirTool"));
        fw.active_tool
            .as_mut()
            .unwrap()
            .load_state(r#"{"n":1000.0,"i0":10.0,"beta":4.25,"gamma":0.1,"duration":100.0}"#);
    }
    app.selected_tab = other_idx;
    app.secondary_tab = epi_idx;
    app.set_layout(ViewportLayout::SplitHorizontal);
    app.swap_panes();

    assert_eq!(app.selected_tab, epi_idx);
    assert_eq!(app.secondary_tab, other_idx);
    assert!(!pane_tool_state(&mut app, 0).contains("\"beta\":4.25"));
}

#[test]
fn test_same_domain_clamp_and_undo_recovery_isolation() {
    let _guard = crate::reflective_ui::tests::TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let Some(epi_idx) = app.tabs.iter().position(|t| t.name() == "Epidemiology") else {
        return;
    };
    app.set_layout(ViewportLayout::SplitHorizontal);
    app.set_pane_tab(0, epi_idx);
    app.set_pane_tab(1, epi_idx);
    for (pane, beta) in [(0, 0.35), (1, 1.85)] {
        let fw = app.pane_tab_mut(pane).unwrap().framework_mut().unwrap();
        assert!(fw.select_tool_by_name("SirTool"));
        fw.active_tool.as_mut().unwrap().load_state(&format!(
            r#"{{"n":1000.0,"i0":10.0,"beta":{beta},"gamma":0.1,"duration":100.0}}"#
        ));
    }
    run_screen_events(&ctx, &mut app, Vec::new());
    let valid_state = app.get_app_state();
    app.session_manager.track_state_changes(&ctx, valid_state);

    {
        let fw1 = app.pane_tab_mut(1).unwrap().framework_mut().unwrap();
        fw1.is_diverged = true;
        fw1.clamp_parameters();
        assert!(!fw1.is_diverged());
        assert!(!fw1.export_datasets_with_fallback().is_empty());
        fw1.is_diverged = true;
    }
    let diverged_state = app.get_app_state();
    app.session_manager
        .track_state_changes(&ctx, diverged_state);
    app.undo();

    let fw0 = app.pane_tab(0).unwrap().framework().unwrap();
    let fw1 = app.pane_tab(1).unwrap().framework().unwrap();
    assert!(!fw0.is_diverged());
    assert!(!fw1.is_diverged());
    assert!(pane_tool_state(&mut app, 0).contains("\"beta\":0.35"));
    assert!(pane_tool_state(&mut app, 1).contains("\"beta\":1.85"));
}
