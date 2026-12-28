#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
#![allow(clippy::field_reassign_with_default)]

use super::*;
use eframe::{App, Storage};

struct MockStorage {
    data: std::collections::HashMap<String, String>,
}
impl eframe::Storage for MockStorage {
    fn get_string(&self, key: &str) -> Option<String> {
        self.data.get(key).cloned()
    }
    fn set_string(&mut self, key: &str, value: String) {
        self.data.insert(key.to_string(), value);
    }
    fn remove_string(&mut self, key: &str) {
        self.data.remove(key);
    }
    fn flush(&mut self) {}
}

#[test]
fn test_theme_mode_default() {
    assert_eq!(ThemeMode::default(), ThemeMode::Dark);
    assert_eq!(ThemeMode::Dark.name(), "Dark");
    assert_eq!(ThemeMode::Light.name(), "Light");
    assert_eq!(ThemeMode::HighContrast.name(), "High Contrast");
    assert_eq!(ThemeMode::Dark.to_string(), "Dark");

    let app = MathExplorerApp::default();
    assert_eq!(app.theme, ThemeMode::Dark);
}

#[test]
fn test_theme_mode_state_transitions_and_persistence() {
    let mut app1 = MathExplorerApp::default();
    app1.theme = ThemeMode::Light;
    let json = app1.save_state_to_json();
    let mut app2 = MathExplorerApp::default();
    app2.load_state_from_json(&json);
    assert_eq!(app2.theme, ThemeMode::Light);

    app1.theme = ThemeMode::HighContrast;
    let json_hc = app1.save_state_to_json();
    let mut app3 = MathExplorerApp::default();
    app3.load_state_from_json(&json_hc);
    assert_eq!(app3.theme, ThemeMode::HighContrast);
}

#[test]
fn test_theme_mode_visuals_update() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();

    // Initial frame: Dark visuals
    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|ui| app.ui(ui, &mut frame));
    });
    assert_eq!(ctx.global_style().visuals, ThemeMode::Dark.visuals());

    // Switch to Light mode
    app.theme = ThemeMode::Light;
    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|ui| app.ui(ui, &mut frame));
    });
    assert_eq!(ctx.global_style().visuals, ThemeMode::Light.visuals());

    // Switch to High Contrast mode
    app.theme = ThemeMode::HighContrast;
    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|ui| app.ui(ui, &mut frame));
    });
    assert_eq!(
        ctx.global_style().visuals,
        ThemeMode::HighContrast.visuals()
    );
}

#[test]
fn test_app_state_save_and_restore() {
    let mut app1 = MathExplorerApp::default();
    if app1.tabs.len() > 1 {
        app1.selected_tab = 1;
    }
    app1.diagnostics.show_info = false;
    app1.diagnostics.show_warnings = true;
    app1.diagnostics.show_diagnostics_panel = false;
    app1.theme = ThemeMode::Light;

    let json = app1.save_state_to_json();
    assert!(!json.is_empty());

    let mut app2 = MathExplorerApp::default();
    app2.load_state_from_json(&json);

    if app1.tabs.len() > 1 {
        assert_eq!(app2.selected_tab, 1);
    }
    assert!(!app2.diagnostics.show_info);
    assert!(app2.diagnostics.show_warnings);
    assert!(!app2.diagnostics.show_diagnostics_panel);
    assert_eq!(app2.theme, ThemeMode::Light);
}

#[test]
fn test_eframe_storage_persistence() {
    let mut storage = MockStorage {
        data: std::collections::HashMap::new(),
    };
    let mut app1 = MathExplorerApp::default();
    if app1.tabs.len() > 1 {
        app1.selected_tab = 1;
    }
    app1.theme = ThemeMode::HighContrast;
    app1.save(&mut storage);

    let saved_str = storage
        .get_string(eframe::APP_KEY)
        .expect("State must be saved in storage");
    assert!(!saved_str.is_empty());

    let mut app2 = MathExplorerApp::default();
    app2.load_state_from_json(&saved_str);
    if app1.tabs.len() > 1 {
        assert_eq!(app2.selected_tab, 1);
    }
    assert_eq!(app2.theme, ThemeMode::HighContrast);
}

#[test]
fn test_invalid_json_fallback_to_defaults() {
    let mut app = MathExplorerApp::default();
    let initial_tab = app.selected_tab;
    let invalid_json = "{ invalid_json_content: true, ";
    app.load_state_from_json(invalid_json);
    assert_eq!(app.selected_tab, initial_tab);
    assert!(app.diagnostics.show_info);
    assert_eq!(app.theme, ThemeMode::Dark);
}

fn send_key(
    ctx: &egui::Context,
    app: &mut MathExplorerApp,
    frame: &mut eframe::Frame,
    key: egui::Key,
    modifiers: egui::Modifiers,
) {
    let raw_input = egui::RawInput {
        events: vec![egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers,
        }],
        ..Default::default()
    };
    let _ = gui_framework::headless::run(ctx, raw_input, |ctx| {
        ctx.root_ui(|ui| app.ui(ui, frame));
    });
}

#[test]
fn test_cheatsheet_shortcut_question() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();
    assert!(!app.chrome.show_help_menu);
    send_key(
        &ctx,
        &mut app,
        &mut frame,
        egui::Key::Questionmark,
        egui::Modifiers::NONE,
    );
    assert!(app.chrome.show_help_menu);
    send_key(
        &ctx,
        &mut app,
        &mut frame,
        egui::Key::Questionmark,
        egui::Modifiers::NONE,
    );
    assert!(!app.chrome.show_help_menu);
}

#[test]
fn test_cheatsheet_shortcut_ctrl_slash() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();
    assert!(!app.chrome.show_help_menu);
    let modifiers = if cfg!(target_os = "macos") {
        egui::Modifiers::MAC_CMD
    } else {
        egui::Modifiers::CTRL
    };
    send_key(&ctx, &mut app, &mut frame, egui::Key::Slash, modifiers);
    assert!(app.chrome.show_help_menu);
}

#[test]
fn test_cheatsheet_shortcut_wants_keyboard_input_ignored() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();
    assert!(!app.chrome.show_help_menu);
    let mut dummy_string = String::new();
    let raw_input = egui::RawInput {
        events: vec![egui::Event::Key {
            key: egui::Key::Questionmark,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
        ..Default::default()
    };
    let _ = gui_framework::headless::run(&ctx, raw_input, |ctx| {
        ctx.root_ui(|root_ui| {
            egui::CentralPanel::default().show(root_ui, |ui| {
                let re = ui.add(egui::TextEdit::singleline(&mut dummy_string));
                re.request_focus();
            })
        });
        ctx.root_ui(|ui| app.ui(ui, &mut frame));
    });
    assert!(!app.chrome.show_help_menu);
}

#[test]
fn test_cheatsheet_shortcut_aria_announcements() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();
    send_key(
        &ctx,
        &mut app,
        &mut frame,
        egui::Key::Questionmark,
        egui::Modifiers::NONE,
    );
    assert!(app.chrome.show_help_menu);
    let aria_msg = ctx.data(|d| d.get_temp::<String>(egui::Id::unique("aria_live_message")));
    assert_eq!(aria_msg, Some("Keyboard shortcuts opened".to_string()));
}

#[test]
fn test_workspace_envelope_serialization_and_parsing() {
    let app = MathExplorerApp::default();
    let state = app.get_app_state();
    let mut mgr = WorkspaceSessionManager::default();

    let json_str = mgr.create_envelope(state.clone());
    assert!(json_str.contains("\"schema_version\": \"1.0\""));
    assert!(json_str.contains("\"app_version\":"));
    assert!(json_str.contains("\"timestamp\":"));

    let parsed_state = mgr
        .parse_envelope(&json_str)
        .expect("Parsing valid envelope must succeed");
    assert_eq!(parsed_state.selected_tab, state.selected_tab);
    assert_eq!(parsed_state.theme, state.theme);
}

#[test]
fn test_workspace_envelope_backward_compatibility() {
    let app = MathExplorerApp::default();
    let raw_app_state_json = app.save_state_to_json();
    let mut mgr = WorkspaceSessionManager::default();

    let parsed_state = mgr
        .parse_envelope(&raw_app_state_json)
        .expect("Parsing raw AppState JSON must succeed");
    assert_eq!(parsed_state.selected_tab, app.selected_tab);
    assert_eq!(parsed_state.theme, app.theme);
}

#[test]
fn test_workspace_envelope_schema_version_validation() {
    let mut mgr = WorkspaceSessionManager::default();
    let invalid_version_json = r#"{
        "schema_version": "2.0",
        "app_version": "0.1.0",
        "timestamp": "2026-10-23T00:00:00Z",
        "app_state": {
            "selected_tab": 0,
            "selected_tab_name": null,
            "show_info": true,
            "show_warnings": true,
            "show_errors": true,
            "theme": "Dark",
            "tab_states": {}
        }
    }"#;

    let res = mgr.parse_envelope(invalid_version_json);
    assert!(res.is_err());
    let err = res.unwrap_err();
    assert!(err.contains("Incompatible schema version"));
}

#[test]
fn test_workspace_envelope_corrupted_json_handling() {
    let mut mgr = WorkspaceSessionManager::default();
    let corrupted_json = "{ corrupted: json, bad_value: [ ";

    let res = mgr.parse_envelope(corrupted_json);
    assert!(res.is_err());
    let err = res.unwrap_err();
    assert!(err.contains("Invalid workspace file format"));
}

#[test]
fn test_workspace_session_manager_active_file_path() {
    let mut mgr = WorkspaceSessionManager::default();
    assert!(mgr.active_file_path().is_none());

    let test_path = std::path::PathBuf::from("/tmp/test_session.mws");
    mgr.set_active_file_path(Some(test_path.clone()));
    assert_eq!(mgr.active_file_path(), Some(&test_path));

    mgr.set_toast("Test message", false);
    assert!(mgr.toast().is_some());
    assert_eq!(mgr.toast().unwrap().0, "Test message");

    mgr.clear_toast();
    assert!(mgr.toast().is_none());
}

#[test]
fn test_undo_redo_tab_and_theme_navigation() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();

    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|ui| app.ui(ui, &mut frame));
    });
    assert_eq!(app.selected_tab, 0);
    assert_eq!(app.theme, ThemeMode::Dark);
    assert!(!app.session_manager.can_undo());
    assert!(!app.session_manager.can_redo());

    app.theme = ThemeMode::Light;
    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|ui| app.ui(ui, &mut frame));
    });
    assert!(!app.session_manager.can_undo());

    if app.tabs.len() > 1 {
        app.selected_tab = 1;
        let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
            ctx.root_ui(|ui| app.ui(ui, &mut frame));
        });
        assert!(app.session_manager.can_undo());

        app.undo();
        assert_eq!(app.selected_tab, 0);
        assert_eq!(app.theme, ThemeMode::Light);
        assert!(!app.session_manager.can_undo());
        assert!(app.session_manager.can_redo());

        app.redo();
        assert_eq!(app.selected_tab, 1);
        assert_eq!(app.theme, ThemeMode::Light);
    }
}

#[test]
fn test_history_stack_max_depth_capping() {
    let mut mgr = WorkspaceSessionManager::default();

    for i in 0..70 {
        let state = AppState {
            selected_tab: i,
            selected_tab_name: None,
            show_info: true,
            show_warnings: true,
            show_errors: true,
            show_diagnostics_panel: true,
            theme: ThemeMode::Dark,
            tab_states: std::collections::HashMap::new(),
            ..Default::default()
        };
        mgr.push_undo(state);
    }
    let mut popped = 0;
    while mgr.pop_undo().is_some() {
        popped += 1;
    }
    assert_eq!(popped, 50);
}

#[test]
fn test_continuous_slider_drag_coalescing() {
    let ctx = egui::Context::default();
    let mut mgr = WorkspaceSessionManager::default();

    let state0 = AppState {
        selected_tab: 0,
        selected_tab_name: None,
        show_info: true,
        show_warnings: true,
        show_errors: true,
        show_diagnostics_panel: true,
        theme: ThemeMode::Dark,
        tab_states: std::collections::HashMap::new(),
        ..Default::default()
    };
    mgr.track_state_changes(&ctx, state0.clone());

    let raw_input_down = egui::RawInput {
        events: vec![egui::Event::PointerButton {
            pos: egui::pos2(10.0, 10.0),
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        ..Default::default()
    };

    let _ = gui_framework::headless::run(&ctx, raw_input_down, |_| {});

    for i in 1..=10 {
        let mut state_i = state0.clone();
        state_i.selected_tab = i;
        mgr.track_state_changes(&ctx, state_i);
    }

    assert_eq!(mgr.pop_undo(), Some(state0));
    assert!(mgr.pop_undo().is_none());
}

#[test]
fn test_workspace_envelope_history_preservation() {
    let mut mgr1 = WorkspaceSessionManager::default();
    let state0 = AppState {
        selected_tab: 0,
        selected_tab_name: None,
        show_info: true,
        show_warnings: true,
        show_errors: true,
        show_diagnostics_panel: true,
        theme: ThemeMode::Dark,
        tab_states: std::collections::HashMap::new(),
        ..Default::default()
    };
    let state1 = AppState {
        selected_tab: 1,
        selected_tab_name: None,
        show_info: true,
        show_warnings: true,
        show_errors: true,
        show_diagnostics_panel: true,
        theme: ThemeMode::Light,
        tab_states: std::collections::HashMap::new(),
        ..Default::default()
    };

    mgr1.push_undo(state0.clone());
    let env_json = mgr1.create_envelope(state1.clone());

    let mut mgr2 = WorkspaceSessionManager::default();
    let parsed_state = mgr2
        .parse_envelope(&env_json)
        .expect("Parsing envelope with history must succeed");

    assert_eq!(parsed_state, state1);
    assert!(mgr2.can_undo());
    assert_eq!(mgr2.pop_undo(), Some(state0));
}
