//! Shared 2D and 3D table cell painting and AccessKit cell registration helpers.

use egui::{Color32, Id, Rect, Sense, TextStyle, Ui, vec2};

use crate::a11y::{
    AccessibleTooltipExt as _, CellNodeSpec, accessible_marker_color, composite_over,
    register_cell_node, scope_table_row,
};

use super::{HDR_H, ROW_H, RowCells, TableSeriesRef, format_table_value};

pub(super) fn paint_and_register_2d_row(
    row_ui: &mut Ui,
    rect: Rect,
    row_idx: usize,
    sel: bool,
    row_bg: Color32,
    active: &[TableSeriesRef<'_>],
    cols: &[(String, Color32)],
) {
    let x_txt = format_table_value(active[0].points[row_idx][0]);
    let y_txts: Vec<String> = active
        .iter()
        .map(|s| format_table_value(s.points[row_idx][1]))
        .collect();
    let (idx_rect, x_rect, y_rects) = {
        let cells = RowCells {
            ui: row_ui,
            rect,
            height: ROW_H,
            font: TextStyle::Monospace.resolve(row_ui.style()),
        };
        let fg = if sel {
            accessible_marker_color(
                row_ui.visuals(),
                row_ui.visuals().selection.stroke.color,
                row_bg,
            )
        } else {
            row_ui.visuals().text_color()
        };
        let idx_rect = cells.paint(
            0,
            &(row_idx + 1).to_string(),
            row_ui.visuals().weak_text_color(),
            None,
        );
        let x_rect = cells.paint(1, &x_txt, fg, None);
        let y_rects: Vec<Rect> = y_txts
            .iter()
            .enumerate()
            .map(|(i, y_txt)| cells.paint(i + 2, y_txt, fg, None))
            .collect();
        (idx_rect, x_rect, y_rects)
    };
    register_2d_row_cells(
        row_ui,
        row_idx,
        row_bg,
        (idx_rect, x_rect, y_rects),
        (&x_txt, &y_txts),
        cols,
    );
}

fn register_2d_row_cells(
    row_ui: &Ui,
    row_idx: usize,
    row_bg: Color32,
    rects: (Rect, Rect, Vec<Rect>),
    values: (&str, &[String]),
    cols: &[(String, Color32)],
) {
    let (idx_rect, x_rect, y_rects) = rects;
    let (x_txt, y_txts) = values;
    let row_id = row_ui.unique_id();
    let _ = register_cell_node(
        row_ui,
        CellNodeSpec {
            cell_id: row_id.with("row_hdr"),
            rect: idx_rect,
            role: egui::accesskit::Role::RowHeader,
            col_idx: 0,
            label: format!("Row {}", row_idx + 1),
            focusable: false,
            cell_bg: row_bg,
        },
    );
    let _ = register_cell_node(
        row_ui,
        CellNodeSpec {
            cell_id: row_id.with("cell_x"),
            rect: x_rect,
            role: egui::accesskit::Role::Cell,
            col_idx: 1,
            label: format!("X: {x_txt}"),
            focusable: false,
            cell_bg: row_bg,
        },
    );
    for (i, y_rect) in y_rects.into_iter().enumerate() {
        let col_name = cols.get(i).map_or("Y", |(name, _)| name.as_str());
        let spoken_col = crate::latex::format_math_for_speech(col_name);
        let _ = register_cell_node(
            row_ui,
            CellNodeSpec {
                cell_id: row_id.with(("cell_y", i)),
                rect: y_rect,
                role: egui::accesskit::Role::Cell,
                col_idx: i + 2,
                label: format!("{spoken_col}: {}", y_txts[i]),
                focusable: false,
                cell_bg: row_bg,
            },
        );
    }
}

pub(super) fn render_header_row(ui: &mut Ui, table_id: Id, cols: &[(String, Color32)], width: f32) {
    let _ = scope_table_row(
        ui,
        table_id,
        "series_hdr_row",
        vec2(width, HDR_H),
        Sense::hover(),
        0,
        |hdr_ui, rect, _| {
            let faint = hdr_ui.visuals().faint_bg_color;
            hdr_ui.painter().rect_filled(rect, 3.0_f32, faint);
            let hdr_bg = composite_over(faint, hdr_ui.visuals().window_fill);
            let (idx_rect, x_rect, col_rects) = {
                let cells = RowCells {
                    ui: hdr_ui,
                    rect,
                    height: HDR_H,
                    font: TextStyle::Body.resolve(hdr_ui.style()),
                };
                let fg = hdr_ui.visuals().strong_text_color();
                let idx_rect = cells.paint(0, "#", fg, None);
                let x_rect = cells.paint(1, "X", fg, None);
                let col_rects: Vec<Rect> = cols
                    .iter()
                    .enumerate()
                    .map(|(i, (name, c))| {
                        let dot = accessible_marker_color(hdr_ui.visuals(), *c, hdr_bg);
                        cells.paint(i + 2, name, fg, Some(dot))
                    })
                    .collect();
                (idx_rect, x_rect, col_rects)
            };
            register_header_cells(hdr_ui, hdr_bg, idx_rect, x_rect, col_rects, cols);
            ("Column headers".to_owned(), None)
        },
    );
}

fn register_header_cells(
    hdr_ui: &Ui,
    hdr_bg: Color32,
    idx_rect: Rect,
    x_rect: Rect,
    col_rects: Vec<Rect>,
    cols: &[(String, Color32)],
) {
    let row_id = hdr_ui.unique_id();
    for (salt, rect, col_idx, label) in [("hdr_idx", idx_rect, 0, "#"), ("hdr_x", x_rect, 1, "X")] {
        let _ = register_cell_node(
            hdr_ui,
            CellNodeSpec {
                cell_id: row_id.with(salt),
                rect,
                role: egui::accesskit::Role::ColumnHeader,
                col_idx,
                label: label.to_owned(),
                focusable: false,
                cell_bg: hdr_bg,
            },
        );
    }
    for (i, ((name, _), cell_rect)) in cols.iter().zip(col_rects).enumerate() {
        let spoken_name = crate::latex::format_math_for_speech(name);
        let _ = register_cell_node(
            hdr_ui,
            CellNodeSpec {
                cell_id: row_id.with(("hdr_col", i)),
                rect: cell_rect,
                role: egui::accesskit::Role::ColumnHeader,
                col_idx: i + 2,
                label: spoken_name,
                focusable: true,
                cell_bg: hdr_bg,
            },
        )
        .accessible_tooltip(name.as_str());
    }
}

pub(super) fn register_3d_row_cell_nodes(
    row_ui: &Ui,
    row_idx: usize,
    row_bg: Color32,
    rects: (Rect, Rect, Rect, Rect),
    xyz: (&str, &str, &str),
) {
    let row_id = row_ui.unique_id();
    let specs = [
        (
            "row_hdr",
            rects.0,
            egui::accesskit::Role::RowHeader,
            format!("Row {}", row_idx + 1),
        ),
        (
            "cell_x",
            rects.1,
            egui::accesskit::Role::Cell,
            format!("X: {}", xyz.0),
        ),
        (
            "cell_y",
            rects.2,
            egui::accesskit::Role::Cell,
            format!("Y: {}", xyz.1),
        ),
        (
            "cell_z",
            rects.3,
            egui::accesskit::Role::Cell,
            format!("Z: {}", xyz.2),
        ),
    ];
    for (col_idx, (salt, rect, role, label)) in specs.into_iter().enumerate() {
        let _ = register_cell_node(
            row_ui,
            CellNodeSpec {
                cell_id: row_id.with(salt),
                rect,
                role,
                col_idx,
                label,
                focusable: false,
                cell_bg: row_bg,
            },
        );
    }
}

pub(super) fn render_header_row_3d(ui: &mut Ui, table_id: Id, color: Color32, width: f32) {
    let _ = scope_table_row(
        ui,
        table_id,
        "series_3d_header_row",
        vec2(width, HDR_H),
        Sense::hover(),
        0,
        |row_ui, rect, _| {
            let hdr_bg = composite_over(
                row_ui.visuals().faint_bg_color,
                row_ui.visuals().window_fill,
            );
            row_ui
                .painter()
                .rect_filled(rect, 3.0_f32, row_ui.visuals().faint_bg_color);
            let (idx_r, x_r, y_r, z_r) = {
                let cells = RowCells {
                    ui: row_ui,
                    rect,
                    height: HDR_H,
                    font: TextStyle::Body.resolve(row_ui.style()),
                };
                let fg = row_ui.visuals().strong_text_color();
                (
                    cells.paint(0, "#", fg, None),
                    cells.paint(1, "X", fg, Some(color)),
                    cells.paint(2, "Y", fg, None),
                    cells.paint(3, "Z", fg, None),
                )
            };
            let hdr_id = row_ui.unique_id();
            for (col_idx, (salt, col_rect, label)) in [
                ("col_idx", idx_r, "Row number"),
                ("col_x", x_r, "X"),
                ("col_y", y_r, "Y"),
                ("col_z", z_r, "Z"),
            ]
            .into_iter()
            .enumerate()
            {
                let _ = register_cell_node(
                    row_ui,
                    CellNodeSpec {
                        cell_id: hdr_id.with(salt),
                        rect: col_rect,
                        role: egui::accesskit::Role::ColumnHeader,
                        col_idx,
                        label: label.to_owned(),
                        focusable: false,
                        cell_bg: hdr_bg,
                    },
                );
            }
            ("Table column headers".to_owned(), None)
        },
    );
}
