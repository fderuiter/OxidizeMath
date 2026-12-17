use super::{
    MathBox,
    job::{append_bounded, math_box_to_layout_job_mode},
    paint::{BoxGeom, get_color, measure_math_box_bounded, paint_math_box_bounded},
};
use egui::{
    Align, Color32, Pos2, Ui, Vec2,
    text::{LayoutJob, TextFormat},
};

const ALIGNED_COL_GAP: f32 = 6.0;
const ALIGNED_PAIR_GAP: f32 = 16.0;
const ALIGNED_ROW_GAP: f32 = 6.0;

fn column_gap_after(col_idx: usize) -> f32 {
    if col_idx.is_multiple_of(2) {
        ALIGNED_COL_GAP
    } else {
        ALIGNED_PAIR_GAP
    }
}

fn compute_column_widths(row_geoms: &[BoxGeom]) -> Vec<f32> {
    let max_cols = row_geoms
        .iter()
        .map(|rg| rg.children.len())
        .max()
        .unwrap_or(0);
    let mut col_widths = vec![0.0_f32; max_cols];
    for rg in row_geoms {
        for (c, cg) in rg.children.iter().enumerate() {
            col_widths[c] = col_widths[c].max(cg.size.x);
        }
    }
    col_widths
}

pub(super) fn measure_aligned_box(ui: &Ui, rows: &[Vec<MathBox>], depth: usize) -> BoxGeom {
    let mut row_geoms = Vec::with_capacity(rows.len());
    for row in rows {
        let mut cell_geoms = Vec::with_capacity(row.len());
        let mut row_h = 12.0_f32;
        for cell in row {
            let cg = measure_math_box_bounded(ui, cell, depth + 1);
            row_h = row_h.max(cg.size.y);
            cell_geoms.push(cg);
        }
        row_geoms.push(BoxGeom {
            size: Vec2::new(0.0, row_h),
            children: cell_geoms,
        });
    }

    let col_widths = compute_column_widths(&row_geoms);
    let mut total_w = 0.0_f32;
    for (c, &w) in col_widths.iter().enumerate() {
        total_w += w;
        if c + 1 < col_widths.len() {
            total_w += column_gap_after(c);
        }
    }
    let mut total_h = 0.0_f32;
    for (r, rg) in row_geoms.iter_mut().enumerate() {
        rg.size.x = total_w;
        total_h += rg.size.y;
        if r + 1 < rows.len() {
            total_h += ALIGNED_ROW_GAP;
        }
    }

    BoxGeom {
        size: Vec2::new(total_w, total_h.max(12.0)),
        children: row_geoms,
    }
}

pub(super) fn paint_aligned_box(
    painter: &egui::Painter,
    origin: Pos2,
    rows: &[Vec<MathBox>],
    row_geoms: &[BoxGeom],
    depth: usize,
) {
    let col_widths = compute_column_widths(row_geoms);
    let multi_col = col_widths.len() > 1;
    let mut y = origin.y;

    for (row, rg) in rows.iter().zip(row_geoms) {
        let row_h = rg.size.y;
        let mut x = origin.x;
        for (c, (cell, cg)) in row.iter().zip(&rg.children).enumerate() {
            let col_w = col_widths.get(c).copied().unwrap_or(cg.size.x);
            let cell_x = if multi_col && c.is_multiple_of(2) {
                x + (col_w - cg.size.x)
            } else {
                x
            };
            let cell_y = y + (row_h - cg.size.y) * 0.5;
            paint_math_box_bounded(painter, Pos2::new(cell_x, cell_y), cell, cg, depth + 1);
            x += col_w;
            if c + 1 < col_widths.len() {
                x += column_gap_after(c);
            }
        }
        y += row_h + ALIGNED_ROW_GAP;
    }
}

pub(super) fn aligned_to_layout_job(
    rows: &[Vec<MathBox>],
    job: &mut LayoutJob,
    depth: usize,
    remaining_chars: &mut usize,
    inline_fractions: bool,
) {
    let sep_fmt = TextFormat {
        color: rows
            .first()
            .and_then(|r| r.first())
            .and_then(|b| get_color(b, depth + 1))
            .unwrap_or(Color32::WHITE),
        valign: Align::Center,
        ..Default::default()
    };
    let row_sep = if inline_fractions { "; " } else { "\n" };

    for (r_idx, row) in rows.iter().enumerate() {
        if *remaining_chars == 0 {
            break;
        }
        if r_idx > 0 {
            append_bounded(job, row_sep, 0.0, sep_fmt.clone(), remaining_chars);
        }
        for (c_idx, cell) in row.iter().enumerate() {
            if *remaining_chars == 0 {
                break;
            }
            if c_idx > 0 {
                append_bounded(job, " ", 0.0, sep_fmt.clone(), remaining_chars);
            }
            math_box_to_layout_job_mode(cell, job, depth + 1, remaining_chars, inline_fractions);
        }
    }
}
