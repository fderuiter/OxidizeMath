#![cfg_attr(any(), verified(opt_out = "tests"))]
//! Headless AccessKit WCAG 2.2 SC 2.5.8 (24x24px) desktop pointer target verification tests.

use super::{MathExplorerApp, ThemeMode, ViewportLayout};
use crate::async_sim::{SimWorkerState, TimelineMetadata};
use crate::framework::{
    render_workspace_history_buttons, InputMode, PlaybackTransport, SimulationFramework,
};
use crate::reflective_ui::AnimatedSlider;
use eframe::{egui, App};
use egui::accesskit::Role;

const ALL_THEMES: [ThemeMode; 4] = [
    ThemeMode::Dark,
    ThemeMode::Light,
    ThemeMode::HighContrast,
    ThemeMode::HighContrastLight,
];

fn raw_screen(size: egui::Vec2, events: Vec<egui::Event>) -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
        events,
        ..Default::default()
    }
}

fn ak_nodes_by_roles(out: &egui::FullOutput, roles: &[Role]) -> Vec<(Role, String, egui::Rect)> {
    let Some(ak) = out.platform_output.accesskit_update.as_ref() else {
        return Vec::new();
    };
    ak.nodes
        .iter()
        .filter_map(|(_, node)| {
            let role = node.role();
            if !roles.contains(&role) {
                return None;
            }
            let b = node.bounds()?;
            let rect = egui::Rect::from_min_max(
                egui::pos2(b.x0 as f32, b.y0 as f32),
                egui::pos2(b.x1 as f32, b.y1 as f32),
            );
            Some((role, node.label().unwrap_or_default().to_owned(), rect))
        })
        .collect()
}

fn overlap_area(a: egui::Rect, b: egui::Rect) -> f32 {
    let inter = a.intersect(b);
    if inter.is_positive() {
        inter.width() * inter.height()
    } else {
        0.0
    }
}

fn assert_min_bounds(nodes: &[(Role, String, egui::Rect)], min_px: f32, ctx_label: &str) {
    for (role, label, rect) in nodes {
        assert!(
            rect.width() >= min_px - 0.5 && rect.height() >= min_px - 0.5,
            "[{ctx_label}] {role:?} '{label}' below {min_px}px target: {rect:?}"
        );
    }
}

#[test]
fn test_theme_apply_to_context_enforces_wcag_spacing_floors() {
    for theme in ALL_THEMES {
        let ctx = egui::Context::default();
        theme.apply_to_context(&ctx);
        let style = ctx.global_style();
        assert!(
            style.spacing.interact_size.x >= 40.0,
            "{theme:?} interact_size.x = {}",
            style.spacing.interact_size.x
        );
        assert!(
            style.spacing.interact_size.y >= 24.0,
            "{theme:?} interact_size.y = {}",
            style.spacing.interact_size.y
        );
        assert_eq!(style.spacing.button_padding, egui::vec2(6.0, 4.0));
        assert_eq!(style.spacing.menu_spacing, 4.0);
    }
}

#[test]
fn test_animated_slider_play_gear_and_slider_meet_24px_with_zero_overlap() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    for theme in ALL_THEMES {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        theme.apply_to_context(&ctx);
        let mut val = 10.0_f64;
        let mut run = |c: &egui::Context| {
            c.root_ui(|root_ui| {
                egui::CentralPanel::default().show(root_ui, |ui| {
                    ui.set_max_width(220.0);
                    ui.add(
                        AnimatedSlider::new(&mut val, 0.0..=50.0)
                            .text("sigma")
                            .speed(1.0),
                    );
                })
            });
        };
        let _ = gui_framework::headless::run(
            &ctx,
            raw_screen(egui::vec2(320.0, 120.0), Vec::new()),
            &mut run,
        );
        let out = gui_framework::headless::run(
            &ctx,
            raw_screen(egui::vec2(320.0, 120.0), Vec::new()),
            &mut run,
        );
        let buttons = ak_nodes_by_roles(&out, &[Role::Button]);
        let sliders = ak_nodes_by_roles(&out, &[Role::Slider]);
        assert!(buttons.len() >= 2, "Expected play and gear buttons");
        assert!(!sliders.is_empty(), "Expected core slider");
        assert_min_bounds(&buttons, 24.0, &format!("AnimatedSlider {theme:?}"));
        assert_min_bounds(&sliders, 24.0, &format!("AnimatedSlider {theme:?}"));
        for i in 0..buttons.len() {
            for j in (i + 1)..buttons.len() {
                assert_eq!(
                    overlap_area(buttons[i].2, buttons[j].2),
                    0.0,
                    "Buttons overlapped in AnimatedSlider ({theme:?}): {:?} vs {:?}",
                    buttons[i],
                    buttons[j]
                );
            }
        }
    }
}

#[test]
fn test_playback_and_history_mouse_24px_and_touch_44px_floors() {
    for (mode, expected_min) in [(InputMode::Mouse, 24.0_f32), (InputMode::Touch, 44.0_f32)] {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        ThemeMode::Dark.apply_to_context(&ctx);
        ctx.data_mut(|d| {
            d.insert_temp(egui::Id::unique("INPUT_MODE"), mode);
            d.insert_temp(
                egui::Id::unique("INPUT_MODE_TOUCH"),
                mode == InputMode::Touch,
            );
        });
        let run = |c: &egui::Context| {
            c.root_ui(|root_ui| {
                egui::CentralPanel::default().show(root_ui, |ui| {
                    ui.horizontal(|ui| {
                        render_workspace_history_buttons(ui);
                    });
                    let _ = PlaybackTransport::from_worker_state(
                        "wcag_playback",
                        "TestSim",
                        SimWorkerState::Ready,
                    )
                    .timeline(Some(TimelineMetadata {
                        current_step: 5,
                        min_step: 0,
                        max_step: 100,
                        stride: 1,
                    }))
                    .show(ui);
                })
            });
        };
        let _ = gui_framework::headless::run(
            &ctx,
            raw_screen(egui::vec2(900.0, 200.0), Vec::new()),
            run,
        );
        let out = gui_framework::headless::run(
            &ctx,
            raw_screen(egui::vec2(900.0, 200.0), Vec::new()),
            run,
        );
        let controls = ak_nodes_by_roles(&out, &[Role::Button, Role::Slider]);
        assert!(
            controls.len() >= 6,
            "Expected undo/redo + playback controls"
        );
        assert_min_bounds(&controls, expected_min, &format!("Playback {mode:?}"));
    }
}

#[test]
fn test_dual_and_quad_split_sashes_and_headers_meet_24px_zero_overlap_across_themes() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let layouts = [
        ViewportLayout::SplitHorizontal,
        ViewportLayout::SplitVertical,
        ViewportLayout::QuadGrid,
    ];
    for theme in ALL_THEMES {
        for layout in layouts {
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            let mut app = MathExplorerApp {
                theme,
                ..Default::default()
            };
            theme.apply_to_context(&ctx);
            app.set_layout(layout);

            let run = |c: &egui::Context, a: &mut MathExplorerApp| {
                let mut frame = eframe::Frame::_new_kittest();
                gui_framework::headless::run(
                    c,
                    raw_screen(egui::vec2(1280.0, 800.0), Vec::new()),
                    |ctx| {
                        ctx.root_ui(|ui| a.ui(ui, &mut frame));
                    },
                )
            };
            let _ = run(&ctx, &mut app);
            let out = run(&ctx, &mut app);

            let splitters: Vec<_> = ak_nodes_by_roles(&out, &[Role::Splitter])
                .into_iter()
                .filter(|(_, label, _)| label.contains("split divider"))
                .collect();
            let buttons = ak_nodes_by_roles(&out, &[Role::Button]);
            let expected_splitters = if layout == ViewportLayout::QuadGrid {
                2
            } else {
                1
            };
            assert_eq!(
                splitters.len(),
                expected_splitters,
                "Expected {expected_splitters} splitters for {layout:?} ({theme:?})"
            );
            assert_min_bounds(&splitters, 24.0, &format!("{layout:?} {theme:?} splitters"));
            assert_min_bounds(&buttons, 24.0, &format!("{layout:?} {theme:?} buttons"));
            for (_, sl, sr) in &splitters {
                for (_, bl, br) in &buttons {
                    assert_eq!(
                        overlap_area(*sr, *br),
                        0.0,
                        "Splitter '{sl}' ({sr:?}) overlapped button '{bl}' ({br:?}) in {layout:?} ({theme:?})"
                    );
                }
            }
        }
    }
}

#[test]
fn test_side_panel_and_framework_tool_selector_meet_24px() {
    for theme in ALL_THEMES {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        theme.apply_to_context(&ctx);
        let mut fw = SimulationFramework::new("wcag_selector_test");
        let mut run = |c: &egui::Context| {
            c.root_ui(|root_ui| {
                egui::CentralPanel::default().show(root_ui, |ui| {
                    crate::framework::PaneSidePanel::right(egui::Id::unique("wcag_sp"))
                        .resizable(false)
                        .show_inside(ui, |ui| {
                            let _ =
                                ui.checkbox(&mut fw.show_theory_portal, "Theory Context Portal");
                        });
                })
            });
        };
        let _ = gui_framework::headless::run(
            &ctx,
            raw_screen(egui::vec2(800.0, 600.0), Vec::new()),
            &mut run,
        );
        let out = gui_framework::headless::run(
            &ctx,
            raw_screen(egui::vec2(800.0, 600.0), Vec::new()),
            &mut run,
        );
        let interactive = ak_nodes_by_roles(&out, &[Role::Button, Role::CheckBox]);
        assert!(interactive.len() >= 2);
        assert_min_bounds(&interactive, 24.0, &format!("SidePanel {theme:?}"));
    }
}
