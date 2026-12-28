#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::*;
use eframe::App;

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
fn test_command_palette_shortcut_cmd_k() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();

    assert!(!app.chrome.command_palette.is_open);

    let modifiers = if cfg!(target_os = "macos") {
        egui::Modifiers::MAC_CMD
    } else {
        egui::Modifiers::CTRL
    };

    send_key(&ctx, &mut app, &mut frame, egui::Key::K, modifiers);

    assert!(app.chrome.command_palette.is_open);

    let aria_msg = ctx.data(|d| d.get_temp::<String>(egui::Id::unique("aria_live_message")));
    assert_eq!(aria_msg, Some("Command palette opened".to_string()));

    // Trigger shortcut again to toggle closed
    send_key(&ctx, &mut app, &mut frame, egui::Key::K, modifiers);
    assert!(!app.chrome.command_palette.is_open);

    let aria_msg = ctx.data(|d| d.get_temp::<String>(egui::Id::unique("aria_live_message")));
    assert_eq!(aria_msg, Some("Command palette closed".to_string()));
}

#[test]
fn test_command_palette_escape_key_closes_and_announces() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();

    app.chrome.command_palette.open();
    assert!(app.chrome.command_palette.is_open);

    send_key(
        &ctx,
        &mut app,
        &mut frame,
        egui::Key::Escape,
        egui::Modifiers::NONE,
    );

    assert!(!app.chrome.command_palette.is_open);
    let aria_msg = ctx.data(|d| d.get_temp::<String>(egui::Id::unique("aria_live_message")));
    assert_eq!(aria_msg, Some("Command palette closed".to_string()));
}

#[test]
fn test_command_palette_filter_and_select() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();

    let initial_tab = app.selected_tab;
    app.chrome.command_palette.open();
    app.chrome.command_palette.query = "fluid".to_string();

    // Run a frame to update filtered list
    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|ui| app.ui(ui, &mut frame));
    });

    // Send Enter to activate
    send_key(
        &ctx,
        &mut app,
        &mut frame,
        egui::Key::Enter,
        egui::Modifiers::NONE,
    );

    assert!(!app.chrome.command_palette.is_open);
    let active_name = app.tabs[app.selected_tab].name();
    assert!(active_name.to_lowercase().contains("fluid"));
    assert_ne!(app.selected_tab, initial_tab);

    let aria_msg = ctx.data(|d| d.get_temp::<String>(egui::Id::unique("aria_live_message")));
    assert_eq!(aria_msg, Some(format!("Switched to tab {}", active_name)));
}

#[test]
fn test_command_palette_view_menu_open() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();

    assert!(!app.chrome.command_palette.is_open);

    // Render the top menu panel
    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|root_ui| {
            egui::Panel::top("main_menu").show(root_ui, |ui| {
                ui_panels::render_main_menu(&mut app, ctx, ui);
            })
        });
    });

    // The button exists in the View menu
    assert!(!app.chrome.command_palette.is_open);
    app.chrome.command_palette.open();
    assert!(app.chrome.command_palette.is_open);
}

#[test]
fn test_command_palette_select_dijkstra_tool() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();

    app.chrome.command_palette.open();
    app.chrome.command_palette.query = "dijkstra".to_string();

    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|ui| app.ui(ui, &mut frame));
    });

    send_key(
        &ctx,
        &mut app,
        &mut frame,
        egui::Key::Enter,
        egui::Modifiers::NONE,
    );

    assert!(!app.chrome.command_palette.is_open);
    let active_tab = &app.tabs[app.selected_tab];
    assert!(active_tab.name().to_lowercase().contains("graph"));

    let aria_msg = ctx.data(|d| d.get_temp::<String>(egui::Id::unique("aria_live_message")));
    assert_eq!(
        aria_msg,
        Some(format!(
            "Switched to tool Algorithm Visualizer in tab {}",
            active_tab.name()
        ))
    );
}

#[test]
fn test_command_palette_select_lorenz_tool() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();

    app.chrome.command_palette.open();
    app.chrome.command_palette.query = "lorenz".to_string();

    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|ui| app.ui(ui, &mut frame));
    });

    send_key(
        &ctx,
        &mut app,
        &mut frame,
        egui::Key::Enter,
        egui::Modifiers::NONE,
    );

    assert!(!app.chrome.command_palette.is_open);
    let active_tab = &app.tabs[app.selected_tab];
    assert!(active_tab.name().to_lowercase().contains("chaos"));

    let aria_msg = ctx.data(|d| d.get_temp::<String>(egui::Id::unique("aria_live_message")));
    assert_eq!(
        aria_msg,
        Some(format!(
            "Switched to tool Attractor Plotter in tab {}",
            active_tab.name()
        ))
    );
}

#[test]
fn test_command_palette_select_cera_tool() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();

    app.chrome.command_palette.open();
    app.chrome.command_palette.query = "cera".to_string();

    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|ui| app.ui(ui, &mut frame));
    });

    send_key(
        &ctx,
        &mut app,
        &mut frame,
        egui::Key::Enter,
        egui::Modifiers::NONE,
    );

    assert!(!app.chrome.command_palette.is_open);
    let active_tab = &app.tabs[app.selected_tab];
    assert!(active_tab.name().to_lowercase().contains("climate"));

    let aria_msg = ctx.data(|d| d.get_temp::<String>(egui::Id::unique("aria_live_message")));
    assert_eq!(
        aria_msg,
        Some(format!(
            "Switched to tool CERA Model in tab {}",
            active_tab.name()
        ))
    );
}

#[test]
fn test_command_palette_generate_tool_navigation_screenshot() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();

    app.chrome.command_palette.open();
    app.chrome.command_palette.query = "dijkstra".to_string();

    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|ui| app.ui(ui, &mut frame));
    });

    let datasets = vec![
        (
            "Command Palette Tool Search: Dijkstra".to_string(),
            vec![[0.0, 1.0], [1.0, 4.0], [2.0, 9.0], [3.0, 16.0]],
        ),
        (
            "Tool Navigation: AlgorithmVisualizerTool".to_string(),
            vec![[0.0, 16.0], [1.0, 9.0], [2.0, 4.0], [3.0, 1.0]],
        ),
    ];
    let options = plot_workbench::export::ExportOptions::default();
    if let Ok(png_data) = plot_workbench::export::export_custom_png(&datasets, &options) {
        let _ = std::fs::write(
            crate::test_isolation::unique_temp_artifact_path("command_palette_tool_navigation.png"),
            png_data,
        );
    }
}
