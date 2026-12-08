use egui::{
    Color32, Context, Event, FullOutput, Id, Key, Modifiers, Pos2, RawInput, Rect, Shape, Stroke,
    vec2,
};

use super::{contrast_ratio, focus_ring_stroke};
use egui_plot::{CoordinatesFormatter, Corner, Legend, Line, Plot, PlotMemory};

fn base_input() -> RawInput {
    RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 650.0))),
        ..Default::default()
    }
}

fn key_raw(key: Key, modifiers: Modifiers) -> RawInput {
    RawInput {
        events: vec![Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers,
        }],
        modifiers,
        ..base_input()
    }
}

fn hover_raw(pos: Pos2) -> RawInput {
    RawInput {
        events: vec![Event::PointerMoved(pos)],
        ..base_input()
    }
}

fn live_message(ctx: &Context) -> Option<String> {
    ctx.data(|d| d.get_temp::<String>(Id::new("aria_live_message")))
}

fn contains_rect_stroke(shape: &Shape, expected_color: Color32) -> bool {
    match shape {
        Shape::Rect(r) => r.stroke.color == expected_color && r.stroke.width >= 2.0,
        Shape::Vec(v) => v.iter().any(|s| contains_rect_stroke(s, expected_color)),
        _ => false,
    }
}

fn contains_circle_marker(shape: &Shape) -> bool {
    match shape {
        Shape::Circle(_) => true,
        Shape::Vec(v) => v.iter().any(contains_circle_marker),
        _ => false,
    }
}

fn contains_galley_substring(shape: &Shape, needle: &str) -> bool {
    match shape {
        Shape::Text(t) => t.galley.text().contains(needle),
        Shape::Vec(v) => v.iter().any(|s| contains_galley_substring(s, needle)),
        _ => false,
    }
}

fn run_multi_series_plot(ctx: &Context, plot_id: Id, raw: RawInput) -> (FullOutput, Option<Id>) {
    let mut hovered_item = None;
    let out = ctx.run(raw, |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            let res = Plot::new(plot_id)
                .id(plot_id)
                .legend(Legend::default())
                .show_navigation_controls(false)
                .coordinates_formatter(Corner::LeftBottom, CoordinatesFormatter::default())
                .show(ui, |plot_ui| {
                    plot_ui.line(Line::new("Alpha", vec![[0.0, 1.0], [2.0, 4.0], [4.0, 9.0]]));
                    plot_ui.line(Line::new("Beta", vec![[0.0, 2.0], [2.0, 5.0]]));
                    plot_ui.line(Line::new("Gamma", vec![[0.0, 3.0], [2.0, 6.0]]));
                });
            hovered_item = res.hovered_plot_item;
        });
    });
    (out, hovered_item)
}

#[test]
fn test_legend_space_enter_focus_ring_and_live_announcements() {
    let ctx = Context::default();
    crate::install_plot_workbench(&ctx);
    let plot_id = Id::new("a11y_legend_toggle");
    let _ = run_multi_series_plot(&ctx, plot_id, base_input());

    // Tab stops: 1=Plot, 2=X-axis, 3=Y-axis, 4=Wrench, 5=First LegendEntry ("Alpha").
    for _ in 0..5 {
        let _ = run_multi_series_plot(&ctx, plot_id, key_raw(Key::Tab, Modifiers::NONE));
    }
    let (focused_out, hovered_item) = run_multi_series_plot(&ctx, plot_id, base_input());
    assert!(
        hovered_item.is_some(),
        "Focused LegendEntry must highlight its corresponding plot series"
    );
    let expected_ring =
        focus_ring_stroke(&ctx.style().visuals, ctx.style().visuals.extreme_bg_color);
    assert!(
        focused_out
            .shapes
            .iter()
            .any(|cs| contains_rect_stroke(&cs.shape, expected_ring.color)),
        "Focused LegendEntry must paint a visible focus ring"
    );

    let _ = run_multi_series_plot(&ctx, plot_id, key_raw(Key::Space, Modifiers::NONE));
    assert_eq!(live_message(&ctx).as_deref(), Some("Series Alpha hidden"));
    assert_eq!(
        PlotMemory::load(&ctx, plot_id).unwrap().hidden_items.len(),
        1
    );

    let _ = run_multi_series_plot(&ctx, plot_id, key_raw(Key::Enter, Modifiers::NONE));
    assert_eq!(live_message(&ctx).as_deref(), Some("Series Alpha shown"));
    assert!(
        PlotMemory::load(&ctx, plot_id)
            .unwrap()
            .hidden_items
            .is_empty()
    );
}

#[test]
fn test_legend_alt_enter_isolates_and_restores_all_series() {
    let ctx = Context::default();
    crate::install_plot_workbench(&ctx);
    let plot_id = Id::new("a11y_legend_isolate");
    let _ = run_multi_series_plot(&ctx, plot_id, base_input());

    // Focus 2nd LegendEntry ("Beta") on 6th Tab.
    for _ in 0..6 {
        let _ = run_multi_series_plot(&ctx, plot_id, key_raw(Key::Tab, Modifiers::NONE));
    }
    let beta_focus = ctx.memory(|m| m.focused()).expect("Beta focused");

    let _ = run_multi_series_plot(&ctx, plot_id, key_raw(Key::Enter, Modifiers::ALT));
    let mem_isolated = PlotMemory::load(&ctx, plot_id).unwrap();
    assert_eq!(
        mem_isolated.hidden_items.len(),
        2,
        "Alt+Enter must hide Alpha and Gamma while keeping Beta visible"
    );
    assert_eq!(live_message(&ctx).as_deref(), Some("Isolated series Beta"));
    assert_eq!(ctx.memory(|m| m.focused()), Some(beta_focus));

    let _ = run_multi_series_plot(&ctx, plot_id, key_raw(Key::Enter, Modifiers::ALT));
    let mem_restored = PlotMemory::load(&ctx, plot_id).unwrap();
    assert!(
        mem_restored.hidden_items.is_empty(),
        "Second Alt+Enter must restore all legend series"
    );
    assert_eq!(live_message(&ctx).as_deref(), Some("All series shown"));
}

#[test]
fn test_plot_widget_info_series_count_and_focus_border_contrast() {
    let ctx = Context::default();
    crate::install_plot_workbench(&ctx);
    ctx.enable_accesskit();
    let plot_id = Id::new("a11y_canvas_info");

    let _ = run_multi_series_plot(&ctx, plot_id, base_input());
    let (out, _) = run_multi_series_plot(&ctx, plot_id, key_raw(Key::Tab, Modifiers::NONE));

    let ak = out
        .platform_output
        .accesskit_update
        .as_ref()
        .expect("AccessKit update");
    let doc_label = ak
        .nodes
        .iter()
        .find_map(|(_, n)| {
            (n.role() == egui::accesskit::Role::GraphicsDocument).then(|| n.label())?
        })
        .expect("GraphicsDocument node must expose a descriptive label");
    assert!(doc_label.contains("Interactive Plot"));
    assert!(doc_label.contains("3 series"));

    let mut low_contrast = egui::Visuals::dark();
    low_contrast.selection.stroke = Stroke::new(1.0_f32, low_contrast.extreme_bg_color);
    for visuals in [egui::Visuals::dark(), egui::Visuals::light(), low_contrast] {
        ctx.set_visuals(visuals.clone());
        let ring = focus_ring_stroke(&visuals, visuals.extreme_bg_color);
        assert!(
            contrast_ratio(ring.color, visuals.extreme_bg_color) >= 3.0,
            "Focus border must meet WCAG 3:1 non-text contrast"
        );
        let (themed_out, _) = run_multi_series_plot(&ctx, plot_id, base_input());
        assert!(
            themed_out
                .shapes
                .iter()
                .any(|cs| contains_rect_stroke(&cs.shape, ring.color)),
            "Focused Plot must paint its >=3:1 focus border"
        );
    }
}

fn step_focus_lock_frame(ctx: &Context, plot_id: Id, raw: RawInput) -> (FullOutput, Id, Id) {
    let mut before_id = Id::NULL;
    let mut plot_resp_id = Id::NULL;
    let out = ctx.run(raw, |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            before_id = ui.button("Before Plot").id;
            let res = Plot::new(plot_id)
                .id(plot_id)
                .coordinates_formatter(Corner::LeftBottom, CoordinatesFormatter::default())
                .show(ui, |plot_ui| {
                    plot_ui.line(Line::new("Wave", vec![[1.0, 2.0], [3.0, 6.0]]));
                    plot_ui.line(Line::new("Ref", vec![[1.0, 5.0], [3.0, 8.0]]));
                });
            plot_resp_id = res.response.id;
        });
    });
    (out, before_id, plot_resp_id)
}

#[test]
fn test_plot_focus_locks_arrow_keys_without_trapping_tab_and_draws_crosshairs() {
    let ctx = Context::default();
    crate::install_plot_workbench(&ctx);
    let plot_id = Id::new("a11y_focus_lock_and_crosshair");

    let (_, before_id, plot_resp_id) = step_focus_lock_frame(&ctx, plot_id, base_input());
    ctx.memory_mut(|m| m.request_focus(plot_resp_id));
    let (focused_out, _, _) = step_focus_lock_frame(&ctx, plot_id, base_input());
    assert!(
        focused_out
            .shapes
            .iter()
            .any(|cs| contains_circle_marker(&cs.shape))
    );
    assert!(
        focused_out
            .shapes
            .iter()
            .any(|cs| contains_galley_substring(&cs.shape, "x:")),
        "Focused Plot must render corner coordinates for the active point"
    );

    for arrow in [
        Key::ArrowRight,
        Key::ArrowDown,
        Key::ArrowLeft,
        Key::ArrowUp,
    ] {
        let _ = step_focus_lock_frame(&ctx, plot_id, key_raw(arrow, Modifiers::NONE));
        assert_eq!(
            ctx.memory(|m| m.focused()),
            Some(plot_resp_id),
            "{arrow:?} must remain locked on focused Plot without moving focus"
        );
    }

    let _ = step_focus_lock_frame(&ctx, plot_id, key_raw(Key::Tab, Modifiers::NONE));
    assert_ne!(ctx.memory(|m| m.focused()), Some(plot_resp_id));

    ctx.memory_mut(|m| m.request_focus(plot_resp_id));
    let _ = step_focus_lock_frame(&ctx, plot_id, base_input());
    let _ = step_focus_lock_frame(&ctx, plot_id, key_raw(Key::Tab, Modifiers::SHIFT));
    let _ = step_focus_lock_frame(&ctx, plot_id, base_input());
    assert_eq!(ctx.memory(|m| m.focused()), Some(before_id));
}
