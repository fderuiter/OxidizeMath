use super::tests::{dispatch_key, last_announcement, run_tool_frame};
use super::*;
use crate::app::{contrast_ratio, focus_outline_color, ThemeMode};
use crate::framework::ToolInputTarget as _;
use crate::framework::ToolPersistence as _;
use egui_plot::commands::{CommandRegistryData, CommandTrigger};

fn key_press(key: egui::Key, modifiers: egui::Modifiers) -> egui::Event {
    egui::Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers,
    }
}

fn has_inside_focus_stroke(shapes: &[egui::epaint::ClippedShape], color: egui::Color32) -> bool {
    fn check_shape(shape: &egui::Shape, color: egui::Color32) -> bool {
        match shape {
            egui::Shape::Rect(rect) => {
                rect.stroke == egui::Stroke::new(2.0_f32, color)
                    && rect.stroke_kind == egui::StrokeKind::Inside
            }
            egui::Shape::Vec(nested) => nested.iter().any(|s| check_shape(s, color)),
            _ => false,
        }
    }
    shapes.iter().any(|cs| check_shape(&cs.shape, color))
}

struct DummyFocusTool;

impl crate::scientific_metadata::theory::TheoryDescribable for DummyFocusTool {
    fn theory_description(&self) -> String {
        "Dummy focus test tool".to_string()
    }
    fn phonetic_description(&self) -> String {
        "Dummy focus test tool".to_string()
    }
    fn theory_citation(&self) -> String {
        String::new()
    }
    fn available_descriptions(&self) -> HashMap<String, String> {
        HashMap::new()
    }
}

impl crate::framework::InteractiveTool for DummyFocusTool {
    fn name(&self) -> &'static str {
        "Dummy Focus Tool"
    }
    fn theory(&self) -> &dyn crate::scientific_metadata::theory::TheoryDescribable {
        self
    }
}

math_explorer_gui_framework::impl_default_tool_capabilities!(DummyFocusTool: input, persistence, atlas, challenge, exporter, stepping, sonifier);

fn focus_graph_canvas_via_tab(ctx: &egui::Context, tool: &mut GraphEditorTool) -> egui::Id {
    for _ in 0..60 {
        run_tool_frame(
            ctx,
            tool,
            vec![key_press(egui::Key::Tab, egui::Modifiers::NONE)],
        );
        if let Some(cid) = tool.focused_canvas_id() {
            if ctx.memory(|m| m.has_focus(cid)) {
                return cid;
            }
        }
    }
    panic!("Tab traversal must reach non-empty graph canvas");
}

#[test]
fn test_tab_and_shift_tab_enter_and_exit_non_empty_canvas_without_trap() {
    let ctx = egui::Context::default();
    let mut tool = GraphEditorTool::default();
    let viewport = egui::Rect::from_min_size(Pos2::ZERO, egui::vec2(800.0, 600.0));
    for _ in 0..3 {
        tool.insert_node_from_keyboard(viewport);
    }
    tool.selected_node = Some(1);
    run_tool_frame(&ctx, &mut tool, Vec::new());

    let reg = ctx.data(|d| {
        d.get_temp::<CommandRegistryData>(egui::Id::new("CMD_REGISTRY"))
            .unwrap_or_default()
    });
    assert!(!reg.commands.iter().any(|e| {
        e.context == "Graph Editor"
            && matches!(
                e.trigger,
                CommandTrigger::Key(egui::Key::Tab) | CommandTrigger::Shortcut(_, egui::Key::Tab)
            )
    }));

    let canvas_id = focus_graph_canvas_via_tab(&ctx, &mut tool);
    assert_eq!(tool.selected_node, Some(1));

    // Shift+Tab exits canvas backward to preceding sidebar control without reverse-cycling nodes.
    run_tool_frame(
        &ctx,
        &mut tool,
        vec![key_press(egui::Key::Tab, egui::Modifiers::SHIFT)],
    );
    if ctx.memory(|m| m.has_focus(canvas_id)) {
        run_tool_frame(&ctx, &mut tool, Vec::new());
    }
    assert!(!ctx.memory(|m| m.has_focus(canvas_id)));
    assert!(ctx.memory(|m| m.focused().is_some()));
    assert_eq!(tool.selected_node, Some(1));

    // Tab from preceding sidebar control re-enters canvas, and a second Tab exits forward without trap.
    run_tool_frame(
        &ctx,
        &mut tool,
        vec![key_press(egui::Key::Tab, egui::Modifiers::NONE)],
    );
    assert!(ctx.memory(|m| m.has_focus(canvas_id)));
    run_tool_frame(
        &ctx,
        &mut tool,
        vec![key_press(egui::Key::Tab, egui::Modifiers::NONE)],
    );
    if ctx.memory(|m| m.focused().is_none()) {
        run_tool_frame(&ctx, &mut tool, Vec::new());
    }
    assert!(!ctx.memory(|m| m.has_focus(canvas_id)));
    assert_eq!(tool.selected_node, Some(1));
}

#[test]
fn test_shared_focus_outlines_across_themes_in_show_and_standalone_draw() {
    for mode in [ThemeMode::Dark, ThemeMode::Light, ThemeMode::HighContrast] {
        let visuals = mode.visuals();
        let outline = focus_outline_color(&visuals);
        assert!(contrast_ratio(outline, visuals.panel_fill) >= 4.5);
        assert!(contrast_ratio(outline, visuals.extreme_bg_color) >= 4.5);

        let ctx = egui::Context::default();
        mode.apply_to_context(&ctx);
        let mut tool = GraphEditorTool::default();
        let canvas_id = egui::Id::new(("standalone_graph_canvas", mode.name()));

        let unfocused = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let rect = egui::Rect::from_min_size(Pos2::ZERO, egui::vec2(320.0, 240.0));
                let resp = ui.interact(rect, canvas_id, egui::Sense::click_and_drag());
                let painter = ui.painter_at(rect);
                tool.draw(ui, &resp, &painter);
            });
        });
        assert!(!has_inside_focus_stroke(&unfocused.shapes, outline));

        ctx.memory_mut(|m| m.request_focus(canvas_id));
        let focused = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let rect = egui::Rect::from_min_size(Pos2::ZERO, egui::vec2(320.0, 240.0));
                let resp = ui.interact(rect, canvas_id, egui::Sense::click_and_drag());
                let painter = ui.painter_at(rect);
                tool.draw(ui, &resp, &painter);
            });
        });
        assert!(has_inside_focus_stroke(&focused.shapes, outline));

        let fw_ctx = egui::Context::default();
        mode.apply_to_context(&fw_ctx);
        let mut dummy = DummyFocusTool;
        let _ = fw_ctx.run(egui::RawInput::default(), |c| dummy.show(c));
        let saw_focused_outline = (0..10).any(|_| {
            let raw = egui::RawInput {
                events: vec![key_press(egui::Key::Tab, egui::Modifiers::NONE)],
                ..Default::default()
            };
            has_inside_focus_stroke(&fw_ctx.run(raw, |c| dummy.show(c)).shapes, outline)
        });
        assert!(saw_focused_outline, "focus ring missing in {mode:?}");
    }
}

#[test]
fn test_keyboard_arbitrary_edges_construct_complete_k4_and_escape_clears_anchor() {
    crate::accessibility::clear_test_announcements();
    let mut tool = GraphEditorTool::default();
    let none = egui::Modifiers::NONE;
    for _ in 0..4 {
        dispatch_key(&mut tool, egui::Key::N, none);
    }
    assert_eq!(
        (tool.node_positions.len(), tool.selected_node),
        (4, Some(3))
    );

    // Select node 0 via [, pin anchor with Space, reject self-loop, then connect (0,1), (0,2), (0,3)
    dispatch_key(&mut tool, egui::Key::OpenBracket, none);
    dispatch_key(&mut tool, egui::Key::Space, none);
    assert_eq!(tool.edge_anchor, Some(0));
    let undo_before = tool.undo_stack.len();
    dispatch_key(&mut tool, egui::Key::E, none);
    assert_eq!((tool.undo_stack.len(), tool.edges.len()), (undo_before, 0));

    for expected_target in [1, 2, 3] {
        dispatch_key(&mut tool, egui::Key::OpenBracket, none);
        assert_eq!(tool.selected_node, Some(expected_target));
        dispatch_key(&mut tool, egui::Key::E, none);
    }

    // Select node 1, pin anchor, connect (1,2) and non-adjacent diagonal (1,3)
    for _ in 0..2 {
        dispatch_key(&mut tool, egui::Key::OpenBracket, none);
    }
    dispatch_key(&mut tool, egui::Key::Space, none);
    for _ in 0..2 {
        dispatch_key(&mut tool, egui::Key::OpenBracket, none);
        dispatch_key(&mut tool, egui::Key::E, none);
    }

    // Select node 2 via ], clear anchor via Escape, then connect remaining (2,3)
    dispatch_key(&mut tool, egui::Key::CloseBracket, none);
    dispatch_key(&mut tool, egui::Key::Escape, none);
    assert!(tool.edge_anchor.is_none());
    dispatch_key(&mut tool, egui::Key::E, none);

    assert_eq!((tool.edges.len(), tool.graph.graph.edge_count()), (6, 6));
    for (u, v) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
        assert!(tool
            .edges
            .iter()
            .any(|&(eu, ev, _)| (eu == u && ev == v) || (eu == v && ev == u)));
    }
}

#[test]
fn test_keyboard_edge_cycling_deletion_node_pruning_and_undo_redo() {
    let mut tool = GraphEditorTool::default();
    let none = egui::Modifiers::NONE;
    for _ in 0..4 {
        dispatch_key(&mut tool, egui::Key::N, none);
    }
    for (src, dst) in [(0, 2), (0, 1), (1, 3)] {
        tool.selected_node = Some(src);
        dispatch_key(&mut tool, egui::Key::Space, none);
        tool.selected_node = Some(dst);
        dispatch_key(&mut tool, egui::Key::E, none);
    }
    assert_eq!(tool.edges.len(), 3);

    // Cycle edges with X and delete edge 1 via Backspace
    dispatch_key(&mut tool, egui::Key::X, none);
    dispatch_key(&mut tool, egui::Key::X, none);
    assert_eq!(tool.selected_edge, Some(1));
    dispatch_key(&mut tool, egui::Key::Backspace, none);
    assert!(tool.selected_edge.is_none());
    assert_eq!((tool.edges.len(), tool.graph.graph.edge_count()), (2, 2));

    // Delete node 1 (incident to (1,3)) via Delete; verify pruning, index rebuild, and next selection
    tool.selected_node = Some(1);
    tool.edge_anchor = Some(1);
    crate::accessibility::clear_test_announcements();
    dispatch_key(&mut tool, egui::Key::Delete, none);
    assert!(!tool.node_positions.contains_key(&1) && !tool.node_indices.contains_key(&1));
    assert!(tool.edge_anchor.is_none() && tool.selected_edge.is_none());
    assert_eq!(
        (tool.selected_node, tool.edges.as_slice()),
        (Some(2), &[(0, 2, 1.0)][..])
    );
    assert_eq!(
        (tool.graph.graph.node_count(), tool.graph.graph.edge_count()),
        (3, 1)
    );
    assert!(last_announcement()
        .unwrap_or_default()
        .contains("Deleted node 1"));

    // Undo, Redo, and try_load_state must restore topology and clear stale transient indices
    tool.edge_anchor = Some(0);
    tool.selected_edge = Some(0);
    tool.undo();
    assert!(tool.edge_anchor.is_none() && tool.selected_edge.is_none());
    assert!(tool.node_positions.contains_key(&1) && tool.edges.len() == 2);

    tool.edge_anchor = Some(1);
    tool.selected_edge = Some(1);
    tool.redo();
    assert!(tool.edge_anchor.is_none() && tool.selected_edge.is_none() && tool.edges.len() == 1);

    tool.edge_anchor = Some(99);
    tool.selected_edge = Some(99);
    let saved = tool.save_state().unwrap();
    tool.try_load_state(&saved).unwrap();
    assert!(tool.edge_anchor.is_none() && tool.selected_edge.is_none());
}

#[test]
fn test_empty_graph_keys_announce_without_pushing_undo_snapshots() {
    let mut tool = GraphEditorTool::default();
    for key in [
        egui::Key::Delete,
        egui::Key::Backspace,
        egui::Key::Space,
        egui::Key::X,
    ] {
        crate::accessibility::clear_test_announcements();
        dispatch_key(&mut tool, key, egui::Modifiers::NONE);
        assert!(
            !tool.can_undo(),
            "Key {key:?} on empty graph must not push undo snapshot"
        );
        assert!(
            last_announcement().is_some(),
            "Key {key:?} on empty graph must emit status announcement"
        );
    }

    // Verify show_ui documents keyboard navigation and editing keys
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let rect = egui::Rect::from_min_size(Pos2::ZERO, egui::vec2(900.0, 600.0));
    let out = ctx.run(
        egui::RawInput {
            screen_rect: Some(rect),
            ..Default::default()
        },
        |c| tool.show(c),
    );
    let ak = out
        .platform_output
        .accesskit_update
        .expect("AccessKit update emitted");
    assert!(ak.nodes.iter().any(|(_, n)| {
        n.value().or_else(|| n.label()).is_some_and(|t| {
            t.contains("Tab/Shift+Tab") && t.contains("[ / ]") && t.contains("Space")
        })
    }));
}

#[test]
fn test_focused_canvas_prevents_held_key_repeat() {
    let ctx = egui::Context::default();
    let mut tool = GraphEditorTool::default();
    run_tool_frame(&ctx, &mut tool, Vec::new());

    let canvas_id = ctx
        .memory(|m| m.focused())
        .or_else(|| {
            let rect = egui::Rect::from_min_size(Pos2::ZERO, egui::vec2(800.0, 600.0));
            let out = ctx.run(
                egui::RawInput {
                    screen_rect: Some(rect),
                    events: vec![egui::Event::Key {
                        key: egui::Key::Tab,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers: egui::Modifiers::NONE,
                    }],
                    ..Default::default()
                },
                |ctx| tool.show(ctx),
            );
            let _ = out;
            ctx.memory(|m| m.focused())
        })
        .expect("Canvas or UI element should accept focus");
    ctx.memory_mut(|m| m.request_focus(canvas_id));

    run_tool_frame(
        &ctx,
        &mut tool,
        vec![egui::Event::Key {
            key: egui::Key::N,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    let after_press = tool.node_positions.len();

    for _ in 0..3 {
        run_tool_frame(&ctx, &mut tool, Vec::new());
    }
    assert_eq!(tool.node_positions.len(), after_press);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn generate_graph_editor_focus_and_keyboard_screenshots() {
    let mut tool = GraphEditorTool::default();
    let coords = [
        Pos2::new(620.0, 220.0),
        Pos2::new(960.0, 220.0),
        Pos2::new(960.0, 540.0),
        Pos2::new(620.0, 540.0),
    ];
    for pos in coords {
        let id = tool.next_node_id;
        let idx = tool.graph.add_node(pos);
        tool.node_indices.insert(id, idx);
        tool.node_positions.insert(id, pos);
        tool.next_node_id += 1;
    }
    for (u, v) in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)] {
        tool.insert_new_edge(u, v);
    }
    tool.edge_anchor = Some(0);
    tool.selected_node = Some(2);
    tool.selected_edge = Some(4);

    let probe_ctx = egui::Context::default();
    let screen = egui::Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 780.0));
    let mut canvas_id = None;
    for _ in 0..60 {
        let raw = egui::RawInput {
            screen_rect: Some(screen),
            events: vec![key_press(egui::Key::Tab, egui::Modifiers::NONE)],
            ..Default::default()
        };
        let _ = probe_ctx.run(raw, |c| {
            egui::CentralPanel::default().show(c, |ui| tool.show_inside(ui));
        });
        if let Some(cid) = tool.focused_canvas_id() {
            canvas_id = Some(cid);
            break;
        }
    }
    let cid = canvas_id.expect("probe context must resolve canvas_id");

    for (theme, name) in [
        (ThemeMode::Dark, "graph_editor_focus_keyboard_dark.png"),
        (
            ThemeMode::HighContrast,
            "graph_editor_focus_keyboard_high_contrast.png",
        ),
    ] {
        let out_path = std::env::temp_dir().join(name);
        crate::test_rasterizer::render_ui_to_png(theme, [1280, 780], &out_path, |ui| {
            ui.memory_mut(|m| m.request_focus(cid));
            tool.show_inside(ui);
        });
        assert_eq!(tool.focused_canvas_id(), Some(cid));
    }
}
