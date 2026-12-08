//! Row and column-header cell painting and AccessKit registration for [`crate::data_table`].

use egui::{Color32, Id, Rect, Sense, TextStyle, Ui, vec2};

use crate::{
    a11y::{
        AccessibleTooltipExt as _, CellNodeSpec, accessible_marker_color, composite_over,
        register_cell_node, scope_table_row,
    },
    data_table::{HDR_H, ROW_H, RowCells, format::TableSeriesRef},
};

pub(super) struct RowPaintCtx<'a> {
    pub(super) row_idx: usize,
    pub(super) rows: usize,
    pub(super) active: &'a [TableSeriesRef<'a>],
    pub(super) cols: &'a [(String, Color32)],
    pub(super) width: f32,
}

pub(super) fn paint_series_row_spans(
    row_ui: &Ui,
    rect: Rect,
    sel: bool,
    row_bg: Color32,
    row_idx: usize,
    x_txt: &str,
    y_txts: &[String],
) -> (Rect, Rect, Vec<Rect>) {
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
    let x_rect = cells.paint(1, x_txt, fg, None);
    let y_rects: Vec<Rect> = y_txts
        .iter()
        .enumerate()
        .map(|(i, y_txt)| cells.paint(i + 2, y_txt, fg, None))
        .collect();
    (idx_rect, x_rect, y_rects)
}

pub(super) fn register_series_row_cells(
    row_ui: &Ui,
    row_idx: usize,
    row_bg: Color32,
    rects: (Rect, Rect, Vec<Rect>),
    data: (&str, &[String], &[(String, Color32)]),
) {
    let (idx_rect, x_rect, y_rects) = rects;
    let (x_txt, y_txts, cols) = data;
    let row_id = row_ui.unique_id();
    let _ = register_cell_node(
        row_ui,
        row_id.with("row_hdr"),
        idx_rect,
        CellNodeSpec {
            role: egui::accesskit::Role::RowHeader,
            col_index: 0,
            label: format!("Row {}", row_idx + 1),
            focusable: false,
            row_bg,
        },
    );
    let _ = register_cell_node(
        row_ui,
        row_id.with("cell_x"),
        x_rect,
        CellNodeSpec {
            role: egui::accesskit::Role::Cell,
            col_index: 1,
            label: format!("X: {x_txt}"),
            focusable: false,
            row_bg,
        },
    );
    for (i, y_rect) in y_rects.into_iter().enumerate() {
        let col_name = cols.get(i).map_or("Y", |(name, _)| name.as_str());
        let _ = register_cell_node(
            row_ui,
            row_id.with(("cell_y", i)),
            y_rect,
            CellNodeSpec {
                role: egui::accesskit::Role::Cell,
                col_index: i + 2,
                label: format!("{col_name}: {}", y_txts[i]),
                focusable: false,
                row_bg,
            },
        );
    }
}

fn register_header_cells(
    hdr_ui: &Ui,
    hdr_bg: Color32,
    rects: (Rect, Rect, Vec<Rect>),
    cols: &[(String, Color32)],
) {
    let (idx_rect, x_rect, col_rects) = rects;
    let row_id = hdr_ui.unique_id();
    let _ = register_cell_node(
        hdr_ui,
        row_id.with("hdr_idx"),
        idx_rect,
        CellNodeSpec {
            role: egui::accesskit::Role::ColumnHeader,
            col_index: 0,
            label: "#".to_owned(),
            focusable: false,
            row_bg: hdr_bg,
        },
    );
    let _ = register_cell_node(
        hdr_ui,
        row_id.with("hdr_x"),
        x_rect,
        CellNodeSpec {
            role: egui::accesskit::Role::ColumnHeader,
            col_index: 1,
            label: "X".to_owned(),
            focusable: false,
            row_bg: hdr_bg,
        },
    );
    for (i, ((name, _), cell_rect)) in cols.iter().zip(col_rects).enumerate() {
        let _ = register_cell_node(
            hdr_ui,
            row_id.with(("hdr_col", i)),
            cell_rect,
            CellNodeSpec {
                role: egui::accesskit::Role::ColumnHeader,
                col_index: i + 2,
                label: name.clone(),
                focusable: true,
                row_bg: hdr_bg,
            },
        )
        .accessible_tooltip(name.as_str());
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
            let rects = {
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
            register_header_cells(hdr_ui, hdr_bg, rects, cols);
            ("Column headers".to_owned(), None)
        },
    );
}
