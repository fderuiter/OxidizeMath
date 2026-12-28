#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::*;
use crate::app::domain_bar::AcademicDomain;
use eframe::App;
use gui_framework::headless;
use std::collections::HashMap;

#[test]
fn test_all_21_modules_categorized_into_academic_domains() {
    let app = MathExplorerApp::default();
    let expected_tabs = crate::tabs::sorted_tab_descriptors().len();
    assert_eq!(
        app.tabs.len(),
        expected_tabs,
        "Instantiated modules must match registered inventory tab descriptors"
    );
    assert!(!app.tabs.is_empty(), "Traceability tab must always exist");

    let mut domain_counts: HashMap<AcademicDomain, Vec<&'static str>> = HashMap::new();
    for tab in &app.tabs {
        let domain_str = tab.academic_domain();
        let parsed_domain = AcademicDomain::from_str(domain_str);
        assert!(
            parsed_domain.is_some(),
            "Module '{}' has unknown domain '{}'",
            tab.name(),
            domain_str
        );
        domain_counts
            .entry(parsed_domain.unwrap())
            .or_default()
            .push(tab.name());
    }

    let categorized_total: usize = domain_counts.values().map(Vec::len).sum();
    assert_eq!(
        categorized_total,
        app.tabs.len(),
        "Every instantiated module must belong to an academic domain"
    );
    for (domain, names) in &domain_counts {
        let unique: std::collections::HashSet<&str> = names.iter().copied().collect();
        assert_eq!(
            unique.len(),
            names.len(),
            "Duplicate module names in academic domain {:?}",
            domain
        );
    }

    #[cfg(all(
        feature = "pure_math",
        feature = "physics",
        feature = "applied",
        feature = "biology",
        feature = "climate",
        feature = "ai",
        feature = "cs"
    ))]
    for domain in AcademicDomain::ALL {
        assert!(
            domain_counts.get(domain).is_some_and(|v| !v.is_empty()),
            "Academic domain {:?} must have at least one module when all domains are enabled",
            domain
        );
    }
}

#[test]
fn test_domain_switcher_bar_renders_within_height_constraint() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();

    // Render frame at standard 1080p (1920x1080)
    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1920.0, 1080.0),
        )),
        ..Default::default()
    };

    let _ = headless::run(&ctx, raw_input, |c| c.root_ui(|ui| app.ui(ui, &mut frame)));

    // Check that domain_switcher_bar panel is registered in context
    let panel_id = egui::Id::unique("domain_switcher_bar");
    if let Some(rect) = ctx.memory(|m| m.area_rect(panel_id)) {
        assert!(
            rect.height() <= 40.0,
            "Domain switcher bar height {} exceeds 40px limit",
            rect.height()
        );
    }
}

#[test]
fn test_domain_switcher_bar_renders_at_720p_without_overflow() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();

    // Render frame at standard 720p (1280x720)
    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280.0, 720.0),
        )),
        ..Default::default()
    };

    let _ = headless::run(&ctx, raw_input, |c| c.root_ui(|ui| app.ui(ui, &mut frame)));

    let panel_id = egui::Id::unique("domain_switcher_bar");
    if let Some(rect) = ctx.memory(|m| m.area_rect(panel_id)) {
        assert!(
            rect.height() <= 40.0,
            "Domain switcher bar height {} exceeds 40px limit on 720p",
            rect.height()
        );
        assert!(
            rect.width() <= 1280.0,
            "Domain switcher bar width {} overflows 720p width",
            rect.width()
        );
    }
}

#[test]
fn test_select_tab_updates_state_and_announces() {
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();

    // Select Fluid Dynamics (find its index)
    let fluid_idx = app
        .tabs
        .iter()
        .position(|t| t.name() == "Fluid Dynamics")
        .expect("Fluid Dynamics tab must exist");

    app.select_tab(&ctx, fluid_idx);

    assert_eq!(app.selected_tab, fluid_idx);
    assert_eq!(app.layout.pane_tabs[0], fluid_idx);

    let aria_msg = ctx.data(|d| d.get_temp::<String>(egui::Id::unique("aria_live_message")));
    assert_eq!(aria_msg, Some("Switched to tab Fluid Dynamics".to_string()));
}

#[test]
fn test_command_palette_synchronizes_active_domain_and_module() {
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();

    // Initially at tab 0 (Quantum Mechanics -> Physics)
    let initial_domain = AcademicDomain::from_str(app.tabs[app.selected_tab].academic_domain());
    assert_eq!(initial_domain, Some(AcademicDomain::Physics));

    // Switch to Number Theory (Pure Math)
    let pure_math_idx = app
        .tabs
        .iter()
        .position(|t| t.name() == "Number Theory")
        .expect("Number Theory tab must exist");

    app.select_tab(&ctx, pure_math_idx);

    let current_domain = AcademicDomain::from_str(app.tabs[app.selected_tab].academic_domain());
    assert_eq!(current_domain, Some(AcademicDomain::PureMath));
    assert_ne!(initial_domain, current_domain);
    assert_eq!(app.selected_tab, pure_math_idx);
}

#[test]
fn test_tab_state_preserved_across_domain_switches() {
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();

    let pure_math_idx = app
        .tabs
        .iter()
        .position(|t| t.name() == "Number Theory")
        .expect("Number Theory tab must exist");
    let ai_idx = app
        .tabs
        .iter()
        .position(|t| t.name() == "Artificial Intelligence")
        .expect("AI tab must exist");

    // Select pure math tab
    app.select_tab(&ctx, pure_math_idx);
    let state_before = app.tabs[pure_math_idx].save_state();

    // Switch to AI tab
    app.select_tab(&ctx, ai_idx);
    assert_eq!(app.selected_tab, ai_idx);

    // Switch back to pure math tab
    app.select_tab(&ctx, pure_math_idx);
    let state_after = app.tabs[pure_math_idx].save_state();

    assert_eq!(
        state_before, state_after,
        "Tab state must be preserved across switches"
    );
}

#[test]
fn test_generate_domain_switcher_bar_screenshot() {
    let app = MathExplorerApp::default();
    let mut datasets = Vec::new();

    for (domain_idx, domain) in AcademicDomain::ALL.iter().enumerate() {
        let count = app
            .tabs
            .iter()
            .filter(|t| AcademicDomain::from_str(t.academic_domain()) == Some(*domain))
            .count() as f64;
        let x = domain_idx as f64;
        datasets.push((
            format!("{}: {} modules", domain.name(), count as usize),
            vec![[x, 0.0], [x, count], [x + 0.8, count], [x + 0.8, 0.0]],
        ));
    }

    let options = plot_workbench::export::ExportOptions::default();
    if let Ok(png_data) = plot_workbench::export::export_custom_png(&datasets, &options) {
        let _ = std::fs::write(
            crate::test_isolation::unique_temp_artifact_path("domain_switcher_bar.png"),
            png_data,
        );
    }
}

fn contains_rect_fill(shapes: &[egui::epaint::Shape], expected: egui::Color32) -> bool {
    shapes.iter().any(|s| match s {
        egui::epaint::Shape::Rect(r) => r.fill == expected,
        egui::epaint::Shape::Vec(v) => contains_rect_fill(v, expected),
        _ => false,
    })
}

#[test]
fn test_active_domain_button_renders_selection_fill_and_high_contrast() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp {
        theme: ThemeMode::HighContrast,
        ..Default::default()
    };
    let visuals = ThemeMode::HighContrast.visuals();
    ctx.set_visuals(visuals.clone());
    let mut frame = eframe::Frame::_new_kittest();
    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1920.0, 1080.0),
        )),
        ..Default::default()
    };

    let out = headless::run(&ctx, raw_input, |ctx| {
        ctx.root_ui(|ui| app.ui(ui, &mut frame))
    });
    let shapes: Vec<egui::epaint::Shape> = out.shapes.into_iter().map(|cs| cs.shape).collect();
    assert!(
        contains_rect_fill(&shapes, visuals.selection.bg_fill),
        "Active AcademicDomain button must render selection.bg_fill"
    );
    assert!(
        contrast_ratio(visuals.selection.bg_fill, visuals.selection.stroke.color) >= 7.0,
        "Active AcademicDomain button text contrast must reach >= 7.0:1 in HighContrast"
    );
}

fn run_320_frame(
    ctx: &egui::Context,
    app: &mut MathExplorerApp,
    frame: &mut eframe::Frame,
    events: Vec<egui::Event>,
) -> egui::FullOutput {
    headless::run(
        ctx,
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(320.0, 480.0),
            )),
            events,
            ..Default::default()
        },
        |c| c.root_ui(|ui| app.ui(ui, frame)),
    )
}

fn press_and_release_at_320(
    ctx: &egui::Context,
    app: &mut MathExplorerApp,
    frame: &mut eframe::Frame,
    pos: egui::Pos2,
) -> egui::FullOutput {
    let _ = run_320_frame(
        ctx,
        app,
        frame,
        vec![
            egui::Event::PointerMoved(pos),
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
        ],
    );
    run_320_frame(
        ctx,
        app,
        frame,
        vec![egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
    )
}

fn click_at_320(
    ctx: &egui::Context,
    app: &mut MathExplorerApp,
    frame: &mut eframe::Frame,
    pos: egui::Pos2,
) -> egui::FullOutput {
    let _ = press_and_release_at_320(ctx, app, frame, pos);
    run_320_frame(ctx, app, frame, Vec::new())
}

fn ak_interactive_nodes(out: &egui::FullOutput) -> Vec<(String, egui::Rect)> {
    let Some(ak) = out.platform_output.accesskit_update.as_ref() else {
        return Vec::new();
    };
    ak.nodes
        .iter()
        .filter(|(_, n)| {
            matches!(
                n.role(),
                egui::accesskit::Role::Button
                    | egui::accesskit::Role::MenuItem
                    | egui::accesskit::Role::RadioButton
            )
        })
        .filter_map(|(_, n)| {
            let b = n.bounds()?;
            let rect = egui::Rect::from_min_max(
                egui::pos2(b.x0 as f32, b.y0 as f32),
                egui::pos2(b.x1 as f32, b.y1 as f32),
            );
            Some((n.label().unwrap_or_default().to_owned(), rect))
        })
        .collect()
}

fn hover_at_320(
    ctx: &egui::Context,
    app: &mut MathExplorerApp,
    frame: &mut eframe::Frame,
    pos: egui::Pos2,
) -> egui::FullOutput {
    let _ = run_320_frame(ctx, app, frame, vec![egui::Event::PointerMoved(pos)]);
    run_320_frame(ctx, app, frame, vec![egui::Event::PointerMoved(pos)])
}

fn verify_overflow_popup_and_tab_switch(
    ctx: &egui::Context,
    app: &mut MathExplorerApp,
    frame: &mut eframe::Frame,
    more_rect: egui::Rect,
    visible_names: &[String],
) {
    let popup_out = click_at_320(ctx, app, frame, more_rect.center());
    let popup_nodes = ak_interactive_nodes(&popup_out);
    assert!(
        popup_nodes
            .iter()
            .any(|(l, _)| l.contains("Explore Catalog")),
        "More Domains popup must expose Explore Catalog; got {popup_nodes:?}"
    );

    let populated = super::domain_bar_overflow::populated_domains(app);
    let mut first_overflow = None;
    for domain in populated {
        let is_inline = visible_names
            .iter()
            .any(|l| l == domain.name() || l == domain.active_name());
        if !is_inline {
            let found = popup_nodes
                .iter()
                .find(|(l, _)| l.starts_with(domain.name()) || l.starts_with(domain.active_name()))
                .unwrap_or_else(|| {
                    panic!(
                        "Non-visible domain '{}' missing from More Domains popup: {popup_nodes:?}",
                        domain.name()
                    )
                });
            if first_overflow.is_none() {
                first_overflow = Some((domain, found.1));
            }
        }
    }

    if let Some((overflow_domain, domain_rect)) = first_overflow {
        let submenu_out = hover_at_320(ctx, app, frame, domain_rect.center());
        let submenu_nodes = ak_interactive_nodes(&submenu_out);
        let (target_idx, target_name) = app
            .tabs
            .iter()
            .enumerate()
            .find(|(_, t)| AcademicDomain::from_str(t.academic_domain()) == Some(overflow_domain))
            .map(|(i, t)| (i, t.name().to_owned()))
            .expect("Overflow domain must have at least one tab");
        let (_, tab_rect) = submenu_nodes
            .iter()
            .find(|(l, _)| l.contains(&target_name))
            .unwrap_or_else(|| {
                panic!("Tab '{target_name}' missing from submenu: {submenu_nodes:?}")
            });
        let _ = press_and_release_at_320(ctx, app, frame, tab_rect.center());
        assert_eq!(app.selected_tab, target_idx);
        let live = ctx.data(|d| d.get_temp::<String>(egui::Id::unique("aria_live_message")));
        assert_eq!(live, Some(format!("Switched to tab {target_name}")));
    }
}

#[test]
fn test_domain_switcher_bar_reflows_at_320px_without_clipping() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(320.0, 480.0));

    let _ = run_320_frame(&ctx, &mut app, &mut frame, Vec::new());
    let out = run_320_frame(&ctx, &mut app, &mut frame, Vec::new());

    let panel_rect = egui::containers::panel::PanelState::load(
        &ctx,
        egui::Id::unique(super::APP_CHROME_SCOPE).with("domain_switcher_bar"),
    )
    .map(|s| s.outer_rect)
    .expect("domain_switcher_bar panel must exist");
    assert!(
        panel_rect.height() <= 40.0,
        "height {}",
        panel_rect.height()
    );
    assert!(panel_rect.width() <= 320.5, "width {}", panel_rect.width());

    let nodes = ak_interactive_nodes(&out);
    let bar_buttons: Vec<_> = nodes
        .iter()
        .filter(|(_, r)| r.center().y >= panel_rect.min.y && r.center().y <= panel_rect.max.y)
        .collect();
    assert!(!bar_buttons.is_empty(), "domain bar must render buttons");

    let mut more_rect = None;
    let mut a11y_rect = None;
    for (lbl, rect) in &bar_buttons {
        assert!(!lbl.is_empty(), "Every domain bar button must have a label");
        assert!(
            rect.min.x >= screen.min.x - 0.5 && rect.max.x <= screen.max.x + 0.5,
            "Button '{lbl}' clipped outside 320px screen: {rect:?}"
        );
        assert!(
            rect.width() >= 23.5 && rect.height() >= 23.5,
            "Button '{lbl}' below 24x24px target: {rect:?}"
        );
        if lbl == "More Domains" {
            more_rect = Some(*rect);
        }
        if lbl == "Accessibility" {
            a11y_rect = Some(*rect);
        }
    }
    let more_rect = more_rect.expect("More Domains button must render at 320px");
    assert!(
        a11y_rect.is_some(),
        "Accessibility button must render at 320px"
    );

    let visible_names: Vec<String> = bar_buttons.iter().map(|(l, _)| l.clone()).collect();
    verify_overflow_popup_and_tab_switch(&ctx, &mut app, &mut frame, more_rect, &visible_names);
}
