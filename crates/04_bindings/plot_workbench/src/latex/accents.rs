//! Over-symbol math accents (`\dot`, `\ddot`, `\hat`, `\bar`, `\vec`, `\tilde`) layout and painting.

use egui::epaint::text::ByteRangeExt as _;
use egui::{
    Align, Color32, Pos2, Stroke, Ui, Vec2,
    text::{LayoutJob, TextFormat},
};
use latex_math::MathAccent;

use super::{
    MathBox,
    job::{append_bounded, append_job_sections, math_box_to_layout_job_mode},
    paint::{BoxGeom, measure_math_box_bounded, paint_math_box_bounded},
};

fn format_accented_slice(slice: &str, kind: MathAccent) -> String {
    let mark = kind.combining_mark();
    if slice.is_empty() {
        return format!(" {mark}");
    }
    if kind == MathAccent::Bar && slice.chars().count() > 1 {
        let mut out = String::with_capacity(slice.len() * 2);
        for c in slice.chars() {
            out.push(c);
            out.push(mark);
        }
        out
    } else {
        let mut out = String::with_capacity(slice.len() + mark.len_utf8());
        out.push_str(slice);
        out.push(mark);
        out
    }
}

pub(super) fn accent_to_layout_job(
    base: &MathBox,
    kind: MathAccent,
    color: Color32,
    job: &mut LayoutJob,
    depth: usize,
    remaining_chars: &mut usize,
    inline_fractions: bool,
) {
    let mut sub_budget = *remaining_chars;
    let mut base_job = LayoutJob::default();
    math_box_to_layout_job_mode(
        base,
        &mut base_job,
        depth + 1,
        &mut sub_budget,
        inline_fractions,
    );
    if base_job.sections.is_empty() {
        let fmt = TextFormat {
            color,
            valign: Align::Center,
            ..Default::default()
        };
        let mut buf = [0u8; 4];
        let mark = kind.combining_mark().encode_utf8(&mut buf);
        append_bounded(job, mark, 0.0, fmt, remaining_chars);
        return;
    }
    let mut attached = false;
    for section in &base_job.sections {
        if *remaining_chars == 0 {
            break;
        }
        let slice = &base_job.text[section.byte_range.as_usize()];
        if !attached && !slice.trim().is_empty() {
            let accented = format_accented_slice(slice, kind);
            append_bounded(
                job,
                &accented,
                section.leading_space,
                section.format.clone(),
                remaining_chars,
            );
            attached = true;
        } else {
            append_bounded(
                job,
                slice,
                section.leading_space,
                section.format.clone(),
                remaining_chars,
            );
        }
    }
    if !attached {
        append_job_sections(&base_job, job, None, remaining_chars);
    }
}

pub(super) fn measure_accent_box(ui: &Ui, base: &MathBox, depth: usize) -> BoxGeom {
    let base_g = measure_math_box_bounded(ui, base, depth + 1);
    let headroom = (base_g.size.y * 0.28).clamp(4.0, 7.0);
    let w = if base_g.size.x.is_finite() && base_g.size.x > 0.0 {
        base_g.size.x
    } else {
        0.0
    };
    BoxGeom {
        size: Vec2::new(w.max(6.0), base_g.size.y + headroom),
        children: vec![base_g],
    }
}

pub(super) struct AccentPaintSpec<'a> {
    pub(super) base: &'a MathBox,
    pub(super) kind: MathAccent,
    pub(super) color: Color32,
    pub(super) geom: &'a BoxGeom,
    pub(super) base_g: &'a BoxGeom,
}

pub(super) fn paint_accent_box(
    painter: &egui::Painter,
    origin: Pos2,
    spec: &AccentPaintSpec<'_>,
    depth: usize,
) {
    let headroom = (spec.geom.size.y - spec.base_g.size.y).max(3.0);
    let base_x = origin.x + (spec.geom.size.x - spec.base_g.size.x) * 0.5;
    paint_math_box_bounded(
        painter,
        Pos2::new(base_x, origin.y + headroom),
        spec.base,
        spec.base_g,
        depth + 1,
    );
    let center = Pos2::new(
        origin.x + spec.geom.size.x * 0.5,
        origin.y + headroom * 0.48,
    );
    paint_accent_mark(painter, center, spec.base_g.size, spec.kind, spec.color);
}

fn paint_accent_mark(
    painter: &egui::Painter,
    center: Pos2,
    base_size: Vec2,
    kind: MathAccent,
    color: Color32,
) {
    let (cx, cy) = (center.x, center.y);
    let r = (base_size.y * 0.085).clamp(1.3, 2.3);
    let stroke = Stroke::new(1.2_f32, color);
    match kind {
        MathAccent::Dot => {
            painter.circle_filled(center, r, color);
        }
        MathAccent::Ddot => {
            let sep = (r * 1.75).max(2.2);
            painter.circle_filled(Pos2::new(cx - sep, cy), r, color);
            painter.circle_filled(Pos2::new(cx + sep, cy), r, color);
        }
        MathAccent::Bar => {
            let hw = (base_size.x * 0.42).max(2.5);
            painter.line_segment([Pos2::new(cx - hw, cy), Pos2::new(cx + hw, cy)], stroke);
        }
        MathAccent::Hat => {
            let hw = (base_size.x * 0.38).max(2.5);
            painter.line_segment(
                [Pos2::new(cx - hw, cy + 1.5), Pos2::new(cx, cy - 1.5)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(cx, cy - 1.5), Pos2::new(cx + hw, cy + 1.5)],
                stroke,
            );
        }
        MathAccent::VecArrow => paint_vec_arrow_accent(painter, cx, cy, base_size.x, stroke),
        MathAccent::Tilde => paint_tilde_accent(painter, cx, cy, base_size.x, stroke),
    }
}

fn paint_vec_arrow_accent(painter: &egui::Painter, cx: f32, cy: f32, base_w: f32, stroke: Stroke) {
    let hw = (base_w * 0.42).max(3.0);
    painter.line_segment([Pos2::new(cx - hw, cy), Pos2::new(cx + hw, cy)], stroke);
    painter.line_segment(
        [Pos2::new(cx + hw - 2.2, cy - 1.8), Pos2::new(cx + hw, cy)],
        stroke,
    );
    painter.line_segment(
        [Pos2::new(cx + hw - 2.2, cy + 1.8), Pos2::new(cx + hw, cy)],
        stroke,
    );
}

fn paint_tilde_accent(painter: &egui::Painter, cx: f32, cy: f32, base_w: f32, stroke: Stroke) {
    let hw = (base_w * 0.38).max(2.8);
    let pts = [
        Pos2::new(cx - hw, cy + 0.8),
        Pos2::new(cx - hw * 0.3, cy - 1.0),
        Pos2::new(cx + hw * 0.3, cy + 1.0),
        Pos2::new(cx + hw, cy - 0.8),
    ];
    for pair in pts.windows(2) {
        painter.line_segment([pair[0], pair[1]], stroke);
    }
}
