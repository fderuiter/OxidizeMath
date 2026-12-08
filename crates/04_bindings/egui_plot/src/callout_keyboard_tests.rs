use egui::{Context, Event, Id, Key, Modifiers, Pos2, RawInput, Rect, vec2};

use crate::{AccessState, Line, Plot, PlotMemory, PlotPoint, commands::CommandRegistryData};

fn screen_input(events: Vec<Event>, modifiers: Modifiers) -> RawInput {
    RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0))),
        events,
        modifiers,
        ..Default::default()
    }
}

fn key_input(key: Key, modifiers: Modifiers) -> RawInput {
    screen_input(
        vec![Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers,
        }],
        modifiers,
    )
}

fn run_line_plot(
    ctx: &Context,
    plot_id: Id,
    pts: &[[f64; 2]],
    allow_2d_analysis: bool,
    raw: RawInput,
) -> (Id, Pos2, egui::FullOutput) {
    let mut focus_id = Id::NULL;
    let mut origin_screen = Pos2::ZERO;
    let output = ctx.run(raw, |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            let res = Plot::new(plot_id)
                .id(plot_id)
                .allow_2d_analysis(allow_2d_analysis)
                .show(ui, |plot_ui| {
                    if !pts.is_empty() {
                        plot_ui.line(Line::new("Ramp", pts.to_vec()));
                    }
                });
            focus_id = res.response.id;
            origin_screen = res.transform.position_from_point(&PlotPoint::new(0.0, 0.0));
        });
    });
    (focus_id, origin_screen, output)
}

fn live_message(ctx: &Context) -> Option<String> {
    ctx.data(|d| d.get_temp::<String>(Id::new("aria_live_message")))
}

fn rendered_text_contains(ctx: &Context, output: &egui::FullOutput, needle: &str) -> bool {
    let shapes = ctx.tessellate(output.shapes.clone(), output.pixels_per_point);
    let _ = shapes;
    fn shape_contains(shape: &egui::Shape, needle: &str) -> bool {
        match shape {
            egui::Shape::Text(text) => text.galley.text().contains(needle),
            egui::Shape::Vec(children) => children.iter().any(|s| shape_contains(s, needle)),
            _ => false,
        }
    }
    output
        .shapes
        .iter()
        .any(|clipped| shape_contains(&clipped.shape, needle))
}

#[test]
fn keyboard_poi_tooltip_shows_enter_hint_and_pointer_hover_shows_click_hint() {
    let ctx = Context::default();
    let plot_id = Id::new("poi_tooltip_hint_test");
    let pts = [[-2.0, -2.0], [2.0, 2.0]];

    let (focus_id, origin_screen, _) = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        screen_input(vec![], Modifiers::NONE),
    );
    ctx.memory_mut(|m| m.request_focus(focus_id));

    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        key_input(Key::ArrowRight, Modifiers::ALT),
    );
    let (_, _, kbd_out) = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        screen_input(vec![], Modifiers::NONE),
    );
    assert!(
        rendered_text_contains(&ctx, &kbd_out, "Press Enter to pin callout"),
        "Keyboard-focused critical point tooltip must show keyboard pin hint"
    );
    assert!(
        !rendered_text_contains(&ctx, &kbd_out, "Click marker to pin callout"),
        "Keyboard-focused critical point tooltip must not show pointer-only click hint"
    );

    // Clear focus and hover pointer over origin critical point
    ctx.memory_mut(|m| m.surrender_focus(focus_id));
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        screen_input(vec![Event::PointerMoved(origin_screen)], Modifiers::NONE),
    );
    let (_, _, hover_out) = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        screen_input(vec![Event::PointerMoved(origin_screen)], Modifiers::NONE),
    );
    assert!(
        rendered_text_contains(&ctx, &hover_out, "Click marker to pin callout"),
        "Pointer-hovered critical point tooltip must retain click pin hint"
    );
}

#[test]
fn pressing_enter_on_focused_poi_pins_once_and_announces() {
    let ctx = Context::default();
    let plot_id = Id::new("poi_enter_pin_test");
    let pts = [[-2.0, -2.0], [2.0, 2.0]];

    let (focus_id, _, _) = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        screen_input(vec![], Modifiers::NONE),
    );
    ctx.memory_mut(|m| m.request_focus(focus_id));

    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        key_input(Key::ArrowRight, Modifiers::ALT),
    );
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        key_input(Key::Enter, Modifiers::NONE),
    );

    let mem = PlotMemory::load(&ctx, plot_id).expect("Expected PlotMemory");
    assert_eq!(mem.callouts.len(), 1);
    let msg = live_message(&ctx).expect("Expected live announcement");
    assert!(msg.starts_with("Pinned callout: "), "got: {msg}");

    // Pressing Enter again must not duplicate the pinned callout
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        key_input(Key::Enter, Modifiers::NONE),
    );
    let mem_after = PlotMemory::load(&ctx, plot_id).expect("Expected PlotMemory");
    assert_eq!(mem_after.callouts.len(), 1);
}

#[test]
fn add_callout_coordinate_priority_and_modal_focus_restoration() {
    let ctx = Context::default();
    let plot_id = Id::new("add_callout_priority_test");
    let pts = [[-2.0, -2.0], [2.0, 2.0]];

    let (focus_id, _, _) = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        screen_input(vec![], Modifiers::NONE),
    );
    ctx.memory_mut(|m| m.request_focus(focus_id));

    // 1. Focused critical point takes top priority
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        key_input(Key::ArrowRight, Modifiers::ALT),
    );
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        key_input(Key::C, Modifiers::NONE),
    );
    let state = ctx
        .data(|d| d.get_temp::<AccessState>(plot_id))
        .unwrap_or_default();
    assert!(state.show_add_callout_modal);
    assert!(state.new_callout_point[0].abs() < 1e-6);
    assert!(state.new_callout_point[1].abs() < 1e-6);

    // Escape closes modal and restores focus to the plot
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        key_input(Key::Escape, Modifiers::NONE),
    );
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        screen_input(vec![], Modifiers::NONE),
    );
    let state = ctx
        .data(|d| d.get_temp::<AccessState>(plot_id))
        .unwrap_or_default();
    assert!(!state.show_add_callout_modal);
    assert_eq!(ctx.memory(|m| m.focused()), Some(focus_id));

    // 2. Focused dataset point when no POI is focused
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        key_input(Key::ArrowRight, Modifiers::NONE),
    );
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        key_input(Key::C, Modifiers::NONE),
    );
    let state = ctx
        .data(|d| d.get_temp::<AccessState>(plot_id))
        .unwrap_or_default();
    assert!(state.show_add_callout_modal);
    assert!((state.new_callout_point[0] - 2.0).abs() < 1e-6);
    assert!((state.new_callout_point[1] - 2.0).abs() < 1e-6);
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        key_input(Key::Escape, Modifiers::NONE),
    );

    // 3. Last context click position when no POI or dataset point exists
    let empty_id = Id::new("add_callout_empty_priority_test");
    let (empty_focus, _, _) = run_line_plot(
        &ctx,
        empty_id,
        &[],
        true,
        screen_input(vec![], Modifiers::NONE),
    );
    ctx.data_mut(|d| {
        let mut s = d.get_temp::<AccessState>(empty_id).unwrap_or_default();
        s.last_context_plot_pos = Some([3.25, -1.5]);
        d.insert_temp(empty_id, s);
    });
    ctx.memory_mut(|m| m.request_focus(empty_focus));
    let _ = run_line_plot(
        &ctx,
        empty_id,
        &[],
        true,
        key_input(Key::C, Modifiers::NONE),
    );
    let state = ctx
        .data(|d| d.get_temp::<AccessState>(empty_id))
        .unwrap_or_default();
    assert_eq!(state.new_callout_point, [3.25, -1.5]);
    let _ = run_line_plot(
        &ctx,
        empty_id,
        &[],
        true,
        key_input(Key::Escape, Modifiers::NONE),
    );
    let _ = run_line_plot(
        &ctx,
        empty_id,
        &[],
        true,
        screen_input(vec![], Modifiers::NONE),
    );

    // 4. Viewport center fallback when no POI, dataset point, or context click exists
    ctx.data_mut(|d| {
        let mut s = d.get_temp::<AccessState>(empty_id).unwrap_or_default();
        s.last_context_plot_pos = None;
        d.insert_temp(empty_id, s);
    });
    let _ = run_line_plot(
        &ctx,
        empty_id,
        &[],
        true,
        key_input(Key::C, Modifiers::NONE),
    );
    let state = ctx
        .data(|d| d.get_temp::<AccessState>(empty_id))
        .unwrap_or_default();
    let mem = PlotMemory::load(&ctx, empty_id).expect("Expected PlotMemory");
    let center = mem.transform.bounds().center();
    assert!((state.new_callout_point[0] - center.x).abs() < 1e-6);
    assert!((state.new_callout_point[1] - center.y).abs() < 1e-6);
}

#[test]
fn cycle_edit_delete_and_clear_callouts_via_keyboard_and_palette() {
    let ctx = Context::default();
    let plot_id = Id::new("callout_crud_kbd_test");
    let pts = [[-2.0, -2.0], [2.0, 2.0]];

    let (focus_id, _, _) = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        screen_input(vec![], Modifiers::NONE),
    );
    if let Some(mut mem) = PlotMemory::load(&ctx, plot_id) {
        mem.callouts
            .push(crate::SavedCallout::new([0.0, 0.0], "First", [20.0, -20.0]));
        mem.callouts.push(crate::SavedCallout::new(
            [1.0, 1.0],
            "Second",
            [20.0, -20.0],
        ));
        mem.store(&ctx, plot_id);
    }
    ctx.memory_mut(|m| m.request_focus(focus_id));

    // Cycle to first callout via Alt+ArrowDown
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        key_input(Key::ArrowDown, Modifiers::ALT),
    );
    assert!(
        live_message(&ctx)
            .unwrap_or_default()
            .contains("Callout 1 of 2: First")
    );

    // Cycle to second callout via Command Palette dispatch
    CommandRegistryData::dispatch(&ctx, "Next Callout", "Plot Accessibility");
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        screen_input(vec![], Modifiers::NONE),
    );
    assert!(
        live_message(&ctx)
            .unwrap_or_default()
            .contains("Callout 2 of 2: Second")
    );

    // Open Edit Callout modal via Command Palette dispatch
    CommandRegistryData::dispatch(&ctx, "Edit Callout", "Plot Accessibility");
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        screen_input(vec![], Modifiers::NONE),
    );
    let state = ctx
        .data(|d| d.get_temp::<AccessState>(plot_id))
        .unwrap_or_default();
    assert!(state.show_edit_callout_modal);
    assert_eq!(state.editing_callout_idx, Some(1));
    assert_eq!(state.edit_callout_text, "Second");

    // Close Edit Callout modal with Escape and restore focus to plot
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        key_input(Key::Escape, Modifiers::NONE),
    );
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        screen_input(vec![], Modifiers::NONE),
    );
    assert_eq!(ctx.memory(|m| m.focused()), Some(focus_id));

    // Delete active callout (#2) via Delete key
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        key_input(Key::Delete, Modifiers::NONE),
    );
    let mem = PlotMemory::load(&ctx, plot_id).expect("Expected PlotMemory");
    assert_eq!(mem.callouts.len(), 1);
    assert_eq!(mem.callouts[0].label, "First");
    assert_eq!(
        live_message(&ctx).as_deref(),
        Some("Deleted callout: Second")
    );

    // Clear all callouts via Shift+Delete
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        true,
        key_input(Key::Delete, Modifiers::SHIFT),
    );
    let mem = PlotMemory::load(&ctx, plot_id).expect("Expected PlotMemory");
    assert!(mem.callouts.is_empty());
    assert_eq!(live_message(&ctx).as_deref(), Some("Cleared 1 callout"));
}

#[test]
fn callout_commands_disabled_when_allow_2d_analysis_is_false() {
    let ctx = Context::default();
    let plot_id = Id::new("callout_disabled_2d_analysis");
    let pts = [[-2.0, -2.0], [2.0, 2.0]];

    let (focus_id, _, _) = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        false,
        screen_input(vec![], Modifiers::NONE),
    );
    let reg = ctx
        .data(|d| d.get_temp::<CommandRegistryData>(Id::new("CMD_REGISTRY")))
        .unwrap_or_default();
    for forbidden in [
        "Pin Critical Point",
        "Add Callout",
        "Next Callout",
        "Previous Callout",
        "Edit Callout",
        "Delete Callout",
        "Clear All Callouts",
    ] {
        assert!(
            !reg.commands.iter().any(|c| c.name == forbidden),
            "Command '{forbidden}' must not be registered when allow_2d_analysis is false"
        );
    }

    ctx.memory_mut(|m| m.request_focus(focus_id));
    let _ = run_line_plot(
        &ctx,
        plot_id,
        &pts,
        false,
        key_input(Key::C, Modifiers::NONE),
    );
    let state = ctx
        .data(|d| d.get_temp::<AccessState>(plot_id))
        .unwrap_or_default();
    assert!(!state.show_add_callout_modal);
}
