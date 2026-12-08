//! Headless AccessKit WCAG 2.2 SC 2.5.8 (24x24px) pointer target tests for `egui_plot`.

use crate::{
    ImportedDataset, Line, Plot, PlotMemory,
    data_table::{DataTableState, format::render_series_selector_bar},
    plot_overlays::{OverlayViewportSync, render_overlays_menu_contents},
};
use egui::{Context, Id, Pos2, RawInput, Rect, Vec2, Vec2b, accesskit::Role, vec2};

fn raw_screen(size: Vec2, events: Vec<egui::Event>) -> RawInput {
    RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
        events,
        ..Default::default()
    }
}

fn ak_nodes_by_roles(out: &egui::FullOutput, roles: &[Role]) -> Vec<(Role, String, Rect)> {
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
            let rect = Rect::from_min_max(
                egui::pos2(b.x0 as f32, b.y0 as f32),
                egui::pos2(b.x1 as f32, b.y1 as f32),
            );
            Some((role, node.label().unwrap_or_default().to_owned(), rect))
        })
        .collect()
}

#[test]
fn test_data_table_rows_and_series_selector_arrows_meet_24px() {
    let ctx = Context::default();
    ctx.enable_accesskit();
    ctx.all_styles_mut(|s| {
        s.spacing.interact_size = vec2(40.0, 24.0);
        s.spacing.button_padding = vec2(6.0, 4.0);
    });
    let plot_id = Id::new("wcag_data_table_24px");
    let mut active_series = 0usize;

    let mut run = |c: &Context| {
        egui::CentralPanel::default().show(c, |ui| {
            if let Some(chosen) = render_series_selector_bar(
                ui,
                Id::new("wcag_series_combo"),
                15,
                active_series,
                |i| format!("Series {i}"),
            ) {
                active_series = chosen;
            }
            Plot::new(plot_id).id(plot_id).show(ui, |p| {
                p.line(Line::new(
                    "Curve A",
                    vec![[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]],
                ));
            });
        });
    };
    let _ = ctx.run(raw_screen(vec2(800.0, 600.0), Vec::new()), &mut run);
    let out = ctx.run(raw_screen(vec2(800.0, 600.0), Vec::new()), &mut run);

    let buttons = ak_nodes_by_roles(&out, &[Role::Button, Role::ComboBox]);
    assert!(
        buttons.len() >= 3,
        "Expected prev/next arrows and combo box"
    );
    for (role, label, rect) in &buttons {
        assert!(
            rect.width() >= 23.5 && rect.height() >= 23.5,
            "{role:?} '{label}' below 24x24px target: {rect:?}"
        );
    }
    const { assert!(crate::data_table::ROW_H >= 24.0) };
    let _ = DataTableState::default();
}

#[test]
fn test_overlay_series_row_controls_meet_24px() {
    let ctx = Context::default();
    ctx.enable_accesskit();
    let plot_id = Id::new("wcag_overlays_24px");
    let _ = ctx.run(raw_screen(vec2(600.0, 300.0), Vec::new()), |c| {
        egui::CentralPanel::default().show(c, |ui| {
            Plot::new(plot_id).id(plot_id).show(ui, |p| {
                p.line(Line::new("Base", vec![[0.0, 0.0], [1.0, 1.0]]));
            });
        });
    });
    let mut mem = PlotMemory::load(&ctx, plot_id).expect("PlotMemory initialized");
    mem.imported_datasets.push(ImportedDataset {
        name: "Experiment.csv".to_owned(),
        points: vec![[0.0, 0.0], [1.0, 1.0]],
        visible: true,
        show_points: true,
        show_lines: true,
    });
    let mut access_state = crate::AccessState::default();
    let linked = None;
    let sync = OverlayViewportSync {
        data_aspect: None,
        linked_axes: &linked,
        default_auto_bounds: Vec2b::TRUE,
    };

    let mut run = |c: &Context| {
        egui::CentralPanel::default().show(c, |ui| {
            render_overlays_menu_contents(ui, &mut mem, &mut access_state, &sync, false);
        });
    };
    let _ = ctx.run(raw_screen(vec2(600.0, 300.0), Vec::new()), &mut run);
    let out = ctx.run(raw_screen(vec2(600.0, 300.0), Vec::new()), &mut run);

    let controls = ak_nodes_by_roles(&out, &[Role::Button, Role::CheckBox]);
    assert!(
        controls.len() >= 4,
        "Expected Points, Lines, Zoom Fit, Delete"
    );
    for (role, label, rect) in &controls {
        assert!(
            rect.width() >= 23.5 && rect.height() >= 23.5,
            "Overlay {role:?} '{label}' below 24x24px target: {rect:?}"
        );
    }
}
