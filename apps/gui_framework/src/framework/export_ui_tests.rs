#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::*;
use eframe::egui;
use oxidizemath::scientific_metadata::theory::TheoryDescribable;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct MockTheory;

impl TheoryDescribable for MockTheory {
    fn theory_description(&self) -> String {
        "Mock simulation theory".to_string()
    }

    fn phonetic_description(&self) -> String {
        "Mock simulation theory".to_string()
    }

    fn theory_citation(&self) -> String {
        "Mock (2026)".to_string()
    }

    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}

struct CustomExportTool {
    theory: MockTheory,
    steps: Arc<AtomicUsize>,
}

impl InteractiveTool for CustomExportTool {
    fn name(&self) -> &'static str {
        "Custom Wave Solver"
    }

    fn theory(&self) -> &dyn TheoryDescribable {
        &self.theory
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            exporter: Some(self),
            stepping: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for CustomExportTool {
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
    fn stepping_mut(&mut self) -> Option<&mut dyn crate::framework::ToolStepping> {
        Some(self)
    }
}

impl crate::framework::ToolExporter for CustomExportTool {
    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        let step = self.steps.load(Ordering::SeqCst) as f64;
        vec![(
            "Wave".to_string(),
            vec![[0.0, step], [1.0, step + 1.0], [2.0, step + 0.5]],
        )]
    }

    fn export_figure_options(&self) -> Option<plot_workbench::export::ExportOptions> {
        Some(plot_workbench::export::ExportOptions {
            width: 640,
            height: 480,
            aspect_ratio: plot_workbench::export::AspectRatioOption::Free,
            background_color: egui::Color32::WHITE,
            log_x: true,
            ..Default::default()
        })
    }
}

impl crate::framework::ToolStepping for CustomExportTool {
    fn step_simulation(&mut self) {
        self.steps.fetch_add(1, Ordering::SeqCst);
    }
}

fn find_ak_button_center(output: &egui::FullOutput, label_substr: &str) -> egui::Pos2 {
    let ak_update = output
        .platform_output
        .accesskit_update
        .as_ref()
        .expect("AccessKit tree must be emitted");
    let bounds = ak_update
        .nodes
        .iter()
        .find_map(|(_, node)| {
            let label = node.label().unwrap_or("");
            if node.role() == egui::accesskit::Role::Button && label.contains(label_substr) {
                node.bounds()
            } else {
                None
            }
        })
        .unwrap_or_else(|| panic!("Button containing '{label_substr}' must exist"));

    egui::pos2(
        ((bounds.x0 + bounds.x1) * 0.5) as f32,
        ((bounds.y0 + bounds.y1) * 0.5) as f32,
    )
}

fn has_ak_text(output: &egui::FullOutput, needle: &str) -> bool {
    output
        .platform_output
        .accesskit_update
        .as_ref()
        .is_some_and(|ak| {
            ak.nodes.iter().any(|(_, node)| {
                node.label().is_some_and(|l| l.contains(needle))
                    || node.value().is_some_and(|v| v.contains(needle))
            })
        })
}

fn click_framework_button(
    ctx: &egui::Context,
    framework: &mut SimulationFramework,
    pos: egui::Pos2,
    id_source: &str,
) -> egui::FullOutput {
    let screen_rect = Some(egui::Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::vec2(1280.0, 800.0),
    ));
    let _ = crate::headless::run(
        ctx,
        egui::RawInput {
            screen_rect,
            events: vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        },
        |ctx| framework.show(ctx, id_source),
    );
    let _ = crate::headless::run(
        ctx,
        egui::RawInput {
            screen_rect,
            events: vec![egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        },
        |ctx| framework.show(ctx, id_source),
    );
    crate::headless::run(
        ctx,
        egui::RawInput {
            screen_rect,
            ..Default::default()
        },
        |ctx| framework.show(ctx, id_source),
    )
}

#[test]
fn test_framework_custom_figure_options_and_slug_filenames() {
    let mut framework = SimulationFramework::new("non_existent_domain_xyz");
    let steps = Arc::new(AtomicUsize::new(0));
    framework.active_tool = Some(Box::new(CustomExportTool {
        theory: MockTheory,
        steps,
    }));

    assert!(!framework.export.show_modal);
    assert!(framework.export.export_bg_dark);

    super::export_modal_host::open_export_modal_for_active_tool(&mut framework);
    assert!(framework.export.show_modal);
    assert_eq!(framework.export.options.width, 640);
    assert_eq!(framework.export.options.height, 480);
    assert_eq!(
        framework.export.options.aspect_ratio,
        plot_workbench::export::AspectRatioOption::Free
    );
    assert!(!framework.export.export_bg_dark);
    assert!(framework.export.options.log_x);
    assert!(!framework.export.options.log_y);

    let (png, svg, gif) =
        crate::framework::export_modal_host::export_filenames_for_tool("Custom Wave Solver");
    assert_eq!(png, "custom_wave_solver_figure.png");
    assert_eq!(svg, "custom_wave_solver_figure.svg");
    assert_eq!(gif, "custom_wave_solver_animation.gif");
}

#[test]
fn test_framework_unified_modal_gif_sampling_and_close_button() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let mut framework = SimulationFramework::new("non_existent_domain_xyz");
    let steps = Arc::new(AtomicUsize::new(0));
    framework.active_tool = Some(Box::new(CustomExportTool {
        theory: MockTheory,
        steps: Arc::clone(&steps),
    }));
    framework.export.gif_frames = 5;

    let screen_rect = Some(egui::Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::vec2(1280.0, 800.0),
    ));
    let out1 = crate::headless::run(
        &ctx,
        egui::RawInput {
            screen_rect,
            ..Default::default()
        },
        |ctx| framework.show(ctx, "sim_modal_test"),
    );

    assert!(has_ak_text(&out1, "Copy CSV"));
    let open_btn = find_ak_button_center(&out1, "Export PNG Image");
    let out_open = click_framework_button(&ctx, &mut framework, open_btn, "sim_modal_test");
    assert!(framework.export.show_modal);
    assert!(has_ak_text(&out_open, "Offscreen High-Res Render Settings"));
    assert!(has_ak_text(&out_open, "Target Canvas Size: 640 x 480 px"));

    let gif_btn = find_ak_button_center(&out_open, "Save GIF");
    let mut out_gif = click_framework_button(&ctx, &mut framework, gif_btn, "sim_modal_test");
    assert_eq!(steps.load(Ordering::SeqCst), 5);
    for _ in 0..250 {
        if framework.active_gif_progress().is_none() {
            break;
        }
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::sleep(std::time::Duration::from_millis(10));
        out_gif = crate::headless::run(
            &ctx,
            egui::RawInput {
                screen_rect,
                ..Default::default()
            },
            |ctx| framework.show(ctx, "sim_modal_test"),
        );
    }
    assert!(framework.active_gif_progress().is_none());
    assert_eq!(
        framework.export.status_message.as_deref(),
        Some("GIF animation saved successfully.")
    );

    let close_btn = find_ak_button_center(&out_gif, "Close");
    let _ = click_framework_button(&ctx, &mut framework, close_btn, "sim_modal_test");
    assert!(!framework.export.show_modal);
}

#[test]
fn test_framework_polls_scoped_clipboard_status_when_modal_closed() {
    let ctx = egui::Context::default();
    let mut framework_a = SimulationFramework::new("non_existent_domain_xyz");
    let framework_b = SimulationFramework::new("non_existent_domain_xyz");
    assert!(!framework_a.export.show_modal);

    let scope_a = super::export_modal_host::export_modal_scope_id(&framework_a, "shared_domain");
    let scope_b = super::export_modal_host::export_modal_scope_id(&framework_b, "shared_domain");
    assert_ne!(scope_a, scope_b);
    ctx.data_mut(|d| {
        d.insert_temp(
            plot_workbench::clipboard_status_id(scope_a),
            "Copied plot image to clipboard!".to_string(),
        );
        d.insert_temp(
            plot_workbench::clipboard_status_id(scope_b),
            "Pane B status".to_string(),
        );
    });

    let _ = crate::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        framework_a.show(ctx, "shared_domain");
    });

    assert_eq!(
        framework_a.export.status_message.as_deref(),
        Some("Copied plot image to clipboard!")
    );
    assert!(ctx
        .data(|d| d.get_temp::<String>(plot_workbench::clipboard_status_id(scope_a)))
        .is_none());
    assert_eq!(
        ctx.data(|d| d.get_temp::<String>(plot_workbench::clipboard_status_id(scope_b)))
            .as_deref(),
        Some("Pane B status")
    );
}

fn assert_framework_hover_and_escape(
    ctx: &egui::Context,
    framework: &mut SimulationFramework,
    id_source: &str,
    btn_label: &str,
    expected_tooltip: &str,
) {
    let screen_rect = Some(egui::Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::vec2(1400.0, 800.0),
    ));
    let out = crate::headless::run(
        ctx,
        egui::RawInput {
            screen_rect,
            events: vec![egui::Event::PointerMoved(egui::pos2(1390.0, 790.0))],
            ..Default::default()
        },
        |ctx| framework.show(ctx, id_source),
    );
    let pos = find_ak_button_center(&out, btn_label);

    crate::accessibility::clear_test_announcements();
    let _ = crate::headless::run(
        ctx,
        egui::RawInput {
            screen_rect,
            events: vec![egui::Event::PointerMoved(pos)],
            ..Default::default()
        },
        |ctx| framework.show(ctx, id_source),
    );
    assert!(
        crate::accessibility::all_announcements()
            .iter()
            .any(|(msg, prio)| msg == expected_tooltip && prio == "polite"),
        "Expected polite announcement '{expected_tooltip}' for button '{btn_label}'"
    );

    crate::accessibility::clear_test_announcements();
    let _ = crate::headless::run(
        ctx,
        egui::RawInput {
            screen_rect,
            events: vec![
                egui::Event::PointerMoved(pos),
                egui::Event::Key {
                    key: egui::Key::Escape,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        },
        |ctx| framework.show(ctx, id_source),
    );
    assert!(
        crate::accessibility::all_announcements().is_empty(),
        "Tooltip for '{btn_label}' must dismiss immediately on Escape"
    );
}

#[test]
fn test_export_bar_buttons_announce_and_dismiss_on_escape() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let mut framework = SimulationFramework::new("non_existent_domain_xyz");
    framework.active_tool = Some(Box::new(CustomExportTool {
        theory: MockTheory,
        steps: Arc::new(AtomicUsize::new(0)),
    }));

    for (label, tooltip) in [
        ("Starter Gallery", "Toggle starter template gallery overlay"),
        ("Theory", "Toggle Theory Context Portal"),
        ("Export CSV", "Export dataset points to CSV file"),
        ("Copy CSV", "Copy dataset points as CSV to clipboard"),
        ("Export JSON", "Export dataset points to JSON file"),
        (
            "Export PNG Image",
            "Configure and render high-resolution PNG figure",
        ),
        (
            "Import Preset JSON",
            "Import parameter preset from a JSON file",
        ),
        (
            "Export Preset JSON",
            "Export current parameter preset to a JSON file",
        ),
        ("Reset Parameters", "Restore default baseline parameters"),
    ] {
        assert_framework_hover_and_escape(&ctx, &mut framework, "export_a11y_test", label, tooltip);
    }
}

#[test]
fn test_export_toast_buttons_announce_and_dismiss_on_escape() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let mut framework = SimulationFramework::new("non_existent_domain_xyz");
    framework.active_tool = Some(Box::new(CustomExportTool {
        theory: MockTheory,
        steps: Arc::new(AtomicUsize::new(0)),
    }));

    for (is_error, expected) in [(false, "Dismiss notification"), (true, "Dismiss warning")] {
        framework.export.queue.status = Some(crate::framework::ActionBarExportStatus {
            message: "Toast".to_string(),
            is_error,
            expires_at_time: Some(999.0),
        });
        assert_framework_hover_and_escape(&ctx, &mut framework, "toast_a11y", "✖", expected);
    }
    framework.export.queue.status = None;

    framework.persistence.preset_dialog.toast_info = Some("Preset loaded".to_string());
    assert_framework_hover_and_escape(
        &ctx,
        &mut framework,
        "toast_a11y",
        "✖",
        "Dismiss notification",
    );
    framework.persistence.preset_dialog.toast_info = None;

    framework.persistence.preset_dialog.toast_error = Some("Bad preset".to_string());
    assert_framework_hover_and_escape(&ctx, &mut framework, "toast_a11y", "✖", "Dismiss warning");
}
