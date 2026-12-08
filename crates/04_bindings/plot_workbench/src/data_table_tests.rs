use std::borrow::Cow;

use egui::{
    Color32, Context, Event, FullOutput, Id, Key, Modifiers, OutputCommand, PointerButton, Pos2,
    RawInput, Rect, TextureId, pos2, vec2,
};

use crate::{
    AccessState,
    data_table::{
        DataTableState, data_table_clipboard_status_id,
        format::{TableSeriesRef, format_tsv, series_share_x},
        format_table_value, show_data_table_modal_with_pois,
    },
};
use egui_plot::{
    Line, Plot, PlotIdSource, PlotImage, PlotMemory, PlotPoint, PlotPoints, SavedCallout,
    humanize_plot_label,
};

fn screen_input() -> RawInput {
    RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
        ..Default::default()
    }
}

fn key_input(key: Key) -> RawInput {
    let mut input = screen_input();
    input.events.push(Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    });
    input
}

fn click_at(
    ctx: &Context,
    pos: Pos2,
    button: PointerButton,
    mut ui_fn: impl FnMut(&Context),
) -> FullOutput {
    let mut down = screen_input();
    down.events = vec![
        Event::PointerMoved(pos),
        Event::PointerButton {
            pos,
            button,
            pressed: true,
            modifiers: Modifiers::NONE,
        },
    ];
    let _ = ctx.run(down, &mut ui_fn);
    let mut up = screen_input();
    up.events = vec![Event::PointerButton {
        pos,
        button,
        pressed: false,
        modifiers: Modifiers::NONE,
    }];
    ctx.run(up, ui_fn)
}

fn run_modal(
    ctx: &Context,
    raw: RawInput,
    id: Id,
    open: &mut bool,
    st: &mut DataTableState,
    ds: &[(String, Vec<[f64; 2]>, Color32)],
) -> FullOutput {
    ctx.run(raw, |c| {
        show_data_table_modal_with_pois(c, id, "Data Table - SIR Plot", open, st, ds, &[])
    })
}

fn collect_texts(output: &FullOutput) -> Vec<(String, Pos2)> {
    let mut out = Vec::new();
    let mut stack: Vec<&egui::epaint::Shape> = output.shapes.iter().map(|c| &c.shape).collect();
    while let Some(shape) = stack.pop() {
        match shape {
            egui::epaint::Shape::Text(t) => {
                out.push((
                    t.galley.job.text.clone(),
                    t.pos + t.galley.rect.center().to_vec2(),
                ));
            }
            egui::epaint::Shape::Vec(v) => stack.extend(v.iter().rev()),
            _ => {}
        }
    }
    out
}

fn find_text_center(output: &FullOutput, needle: &str) -> Option<Pos2> {
    collect_texts(output)
        .into_iter()
        .find_map(|(txt, pos)| txt.contains(needle).then_some(pos))
}

fn render_dose_image_plot(ctx: &Context, plot_id: Id) {
    egui::CentralPanel::default().show(ctx, |ui| {
        Plot::new("dose_heatmap").id(plot_id).show(ui, |p| {
            p.image(PlotImage::new(
                "dose",
                TextureId::Managed(0),
                PlotPoint::new(0.0, 0.0),
                [20.0, 20.0],
            ));
        });
    });
}

fn access_state(ctx: &Context, id: Id) -> AccessState {
    ctx.data(|d| d.get_temp::<AccessState>(id))
        .unwrap_or_default()
}

fn sample_sir_datasets() -> Vec<(String, Vec<[f64; 2]>, Color32)> {
    let c = Color32::from_rgb(70, 140, 240);
    [
        ("Susceptible", [[0.0, 9990.0], [0.1, 9985.5], [0.2, 4.2e-5]]),
        ("Infected", [[0.0, 10.0], [0.1, 13.25], [0.2, 16.5]]),
        ("Recovered", [[0.0, 0.0], [0.1, 1.25], [0.2, 2.75]]),
    ]
    .into_iter()
    .map(|(n, pts)| (n.to_owned(), pts.to_vec(), c))
    .collect()
}

fn sample_pois() -> Vec<crate::poi::CriticalPoint> {
    use crate::poi::{CriticalPoint, CriticalPointKind};
    vec![
        CriticalPoint {
            kind: CriticalPointKind::LocalMax,
            point: [0.1, 13.25],
            primary_series: "Infected".to_owned(),
            secondary_series: None,
            item_id: Id::new("poi_infected"),
        },
        CriticalPoint {
            kind: CriticalPointKind::Intersection,
            point: [0.2, 2.75],
            primary_series: "Susceptible Trajectory".to_owned(),
            secondary_series: Some("Recovered Envelope".to_owned()),
            item_id: Id::new("poi_intersect"),
        },
    ]
}

fn run_modal_with_pois(
    ctx: &Context,
    raw: RawInput,
    id: Id,
    open: &mut bool,
    st: &mut DataTableState,
    ds: &[(String, Vec<[f64; 2]>, Color32)],
    pois: &[crate::poi::CriticalPoint],
) -> FullOutput {
    ctx.run(raw, |c| {
        crate::data_table::show_data_table_modal_with_pois(
            c,
            id,
            "Data Table - SIR Plot",
            open,
            st,
            ds,
            pois,
        );
    })
}

fn high_contrast_visuals() -> egui::Visuals {
    let mut v = egui::Visuals::dark();
    v.window_fill = Color32::BLACK;
    v.panel_fill = Color32::BLACK;
    v.extreme_bg_color = Color32::BLACK;
    v.faint_bg_color = Color32::from_rgb(16, 16, 16);
    v.selection.bg_fill = Color32::from_rgb(0, 90, 158);
    v.selection.stroke = egui::Stroke::new(2.0_f32, Color32::from_rgb(255, 255, 0));
    v
}

fn collect_circles_and_strokes(output: &FullOutput) -> (Vec<(Pos2, Color32)>, Vec<egui::Stroke>) {
    let (mut circles, mut strokes) = (Vec::new(), Vec::new());
    let mut stack: Vec<&egui::epaint::Shape> = output.shapes.iter().map(|c| &c.shape).collect();
    while let Some(shape) = stack.pop() {
        match shape {
            egui::epaint::Shape::Circle(c) if c.fill != Color32::TRANSPARENT => {
                circles.push((c.center, c.fill));
            }
            egui::epaint::Shape::Rect(r) if r.stroke.width >= 2.0 => {
                strokes.push(r.stroke);
            }
            egui::epaint::Shape::Vec(v) => stack.extend(v.iter().rev()),
            _ => {}
        }
    }
    (circles, strokes)
}

fn tab_to_ak_node(
    ctx: &Context,
    role: egui::accesskit::Role,
    needle: &str,
    mut step: impl FnMut(RawInput) -> FullOutput,
) -> (Id, FullOutput) {
    let initial = step(screen_input());
    let target_raw = initial
        .platform_output
        .accesskit_update
        .as_ref()
        .and_then(|ak| {
            ak.nodes.iter().find_map(|(nid, node)| {
                (node.role() == role && node.label().is_some_and(|l| l.contains(needle)))
                    .then_some(nid.0)
            })
        })
        .unwrap_or_else(|| panic!("Missing AccessKit {role:?} matching '{needle}'"));
    for _ in 0..32 {
        if let Some(fid) = ctx.memory(|m| m.focused())
            && fid.value() == target_raw
        {
            let settled = step(screen_input());
            return (fid, settled);
        }
        let _ = step(key_input(Key::Tab));
    }
    panic!("Tab navigation never reached {role:?} '{needle}'");
}

fn polite_live(ctx: &Context) -> Option<String> {
    ctx.data(|d| d.get_temp::<String>(Id::new("aria_live_message")))
}

fn assertive_live(ctx: &Context) -> Option<String> {
    ctx.data(|d| d.get_temp::<String>(Id::new("aria_live_assertive_message")))
}

fn assert_table_hierarchy(
    ak: &egui::accesskit::TreeUpdate,
    table_label: &str,
    expected_rows: usize,
    expected_cols: usize,
    expected_first_row_sub: &str,
) {
    use egui::accesskit::Role;
    let map: std::collections::HashMap<_, _> = ak.nodes.iter().map(|(id, n)| (*id, n)).collect();
    let (_, tbl) = ak
        .nodes
        .iter()
        .find(|(_, n)| n.role() == Role::Table && n.label() == Some(table_label))
        .expect("Role::Table node");
    assert_eq!(
        (tbl.row_count(), tbl.column_count()),
        (Some(expected_rows), Some(expected_cols))
    );
    let rows: Vec<_> = tbl
        .children()
        .iter()
        .filter_map(|cid| map.get(cid).copied())
        .filter(|n| n.role() == Role::Row)
        .collect();
    assert_eq!(rows.len(), expected_rows);
    let hdr_roles: Vec<_> = rows[0]
        .children()
        .iter()
        .filter_map(|cid| map.get(cid).map(|n| n.role()))
        .collect();
    assert_eq!(hdr_roles, vec![Role::ColumnHeader; expected_cols]);
    assert_eq!(rows[1].is_selected(), Some(true));
    assert!(
        rows[1]
            .label()
            .is_some_and(|l| l.contains(expected_first_row_sub))
    );
    let mut expected_data_roles = vec![Role::Cell; expected_cols];
    expected_data_roles[0] = Role::RowHeader;
    let data_roles: Vec<_> = rows[1]
        .children()
        .iter()
        .filter_map(|cid| map.get(cid).map(|n| n.role()))
        .collect();
    assert_eq!(data_roles, expected_data_roles);
}

#[path = "data_table_a11y_tests.rs"]
mod a11y_tests;
#[path = "data_table_basic_tests.rs"]
mod basic_tests;
#[path = "data_table_tabs_tests.rs"]
mod tabs_tests;
