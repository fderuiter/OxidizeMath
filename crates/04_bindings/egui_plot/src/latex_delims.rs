use super::{
    BoxGeom, MAX_LATEX_DEPTH, MathBox, append_bounded, math_box_to_layout_job_mode,
    measure_math_box_bounded, paint_math_box_bounded,
};
use egui::{
    Align, Color32, FontId, Pos2, Stroke, Ui, Vec2,
    text::{LayoutJob, TextFormat},
};
use latex_math::{MathAccent, MathDelimiter};

pub(super) fn contains_tall_math(b: &MathBox, depth: usize) -> bool {
    if depth > MAX_LATEX_DEPTH {
        return false;
    }
    match b {
        MathBox::Fraction { .. } | MathBox::Sqrt(_) => true,
        MathBox::Row(children) => children.iter().any(|c| contains_tall_math(c, depth + 1)),
        MathBox::Delimited { body, .. } => contains_tall_math(body, depth + 1),
        MathBox::Accent { base, .. } => contains_tall_math(base, depth + 1),
        MathBox::Script { base, sup, sub } => {
            base.as_deref()
                .is_some_and(|c| contains_tall_math(c, depth + 1))
                || sup
                    .as_deref()
                    .is_some_and(|c| contains_tall_math(c, depth + 1))
                || sub
                    .as_deref()
                    .is_some_and(|c| contains_tall_math(c, depth + 1))
        }
        MathBox::Aligned(rows) => {
            rows.len() > 1
                || rows
                    .iter()
                    .flat_map(|r| r.iter())
                    .any(|c| contains_tall_math(c, depth + 1))
        }
        MathBox::Text { .. } => false,
    }
}

pub(super) fn delimited_to_layout_job(
    spec: &DelimPaintSpec<'_>,
    job: &mut LayoutJob,
    depth: usize,
    remaining_chars: &mut usize,
    inline_fractions: bool,
) {
    let tall = !inline_fractions && contains_tall_math(spec.body, depth + 1);
    let delim_size = if tall {
        spec.font_id.size * 1.3
    } else {
        spec.font_id.size
    };
    let fmt = TextFormat {
        font_id: FontId::new(delim_size, spec.font_id.family.clone()),
        color: spec.color,
        valign: Align::Center,
        ..Default::default()
    };
    if !spec.open.glyph().is_empty() {
        append_bounded(job, spec.open.glyph(), 0.0, fmt.clone(), remaining_chars);
    }
    math_box_to_layout_job_mode(spec.body, job, depth + 1, remaining_chars, inline_fractions);
    if !spec.close.glyph().is_empty() {
        append_bounded(job, spec.close.glyph(), 0.0, fmt, remaining_chars);
    }
}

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
        return;
    }
    let last_idx = base_job.sections.len() - 1;
    for (idx, section) in base_job.sections.into_iter().enumerate() {
        if *remaining_chars == 0 {
            break;
        }
        let slice = &base_job.text[section.byte_range];
        if idx == last_idx && *remaining_chars > slice.chars().count() {
            let combined = format_accented_slice(slice, kind);
            let mut fmt = section.format;
            fmt.color = color;
            append_bounded(job, &combined, section.leading_space, fmt, remaining_chars);
        } else {
            append_bounded(
                job,
                slice,
                section.leading_space,
                section.format,
                remaining_chars,
            );
        }
    }
}

fn scaled_delim_width(delim: MathDelimiter, height: f32) -> f32 {
    match delim {
        MathDelimiter::None => 0.0,
        MathDelimiter::Pipe => (height * 0.16).clamp(4.0, 9.0),
        MathDelimiter::DoublePipe => (height * 0.22).clamp(6.0, 11.0),
        _ => (height * 0.24).clamp(6.0, 15.0),
    }
}

pub(super) fn measure_delimited_box(
    ui: &Ui,
    open: MathDelimiter,
    body: &MathBox,
    close: MathDelimiter,
    font_id: &FontId,
    color: Color32,
    depth: usize,
) -> BoxGeom {
    let body_g = measure_math_box_bounded(ui, body, depth + 1);
    let tall = contains_tall_math(body, depth + 1) || body_g.size.y > font_id.size * 1.55;
    if !tall {
        let measure_glyph = |d: MathDelimiter| -> f32 {
            let g = d.glyph();
            if g.is_empty() {
                0.0
            } else {
                ui.painter()
                    .layout_no_wrap(g.to_owned(), font_id.clone(), color)
                    .size()
                    .x
            }
        };
        let ow = measure_glyph(open);
        let cw = measure_glyph(close);
        return BoxGeom {
            size: Vec2::new(ow + body_g.size.x + cw, body_g.size.y.max(12.0)),
            children: vec![body_g],
        };
    }

    let height = body_g.size.y + 4.0;
    let ow = scaled_delim_width(open, height);
    let cw = scaled_delim_width(close, height);
    let pad = if ow > 0.0 { 1.5 } else { 0.0 } + if cw > 0.0 { 1.5 } else { 0.0 };
    BoxGeom {
        size: Vec2::new(ow + body_g.size.x + cw + pad, height),
        children: vec![body_g],
    }
}

pub(super) struct DelimPaintSpec<'a> {
    pub open: MathDelimiter,
    pub body: &'a MathBox,
    pub close: MathDelimiter,
    pub font_id: &'a FontId,
    pub color: Color32,
}

pub(super) fn paint_delimited_box(
    painter: &egui::Painter,
    origin: Pos2,
    spec: &DelimPaintSpec<'_>,
    geom: &BoxGeom,
    body_g: &BoxGeom,
    depth: usize,
) {
    let tall = contains_tall_math(spec.body, depth + 1) || body_g.size.y > spec.font_id.size * 1.55;
    if !tall {
        let mut x = origin.x;
        if !spec.open.glyph().is_empty() {
            let g = painter.layout_no_wrap(
                spec.open.glyph().to_owned(),
                spec.font_id.clone(),
                spec.color,
            );
            let w = g.size().x;
            let y = origin.y + (geom.size.y - g.size().y) * 0.5;
            painter.galley(Pos2::new(x, y), g, spec.color);
            x += w;
        }
        let body_y = origin.y + (geom.size.y - body_g.size.y) * 0.5;
        paint_math_box_bounded(painter, Pos2::new(x, body_y), spec.body, body_g, depth + 1);
        x += body_g.size.x;
        if !spec.close.glyph().is_empty() {
            let g = painter.layout_no_wrap(
                spec.close.glyph().to_owned(),
                spec.font_id.clone(),
                spec.color,
            );
            let y = origin.y + (geom.size.y - g.size().y) * 0.5;
            painter.galley(Pos2::new(x, y), g, spec.color);
        }
        return;
    }

    let h = geom.size.y;
    let ow = scaled_delim_width(spec.open, h);
    let cw = scaled_delim_width(spec.close, h);
    let left_pad = if ow > 0.0 { 1.5 } else { 0.0 };
    paint_vector_delimiter(painter, origin, Vec2::new(ow, h), spec.open, spec.color);
    let body_pos = Pos2::new(
        origin.x + ow + left_pad,
        origin.y + (h - body_g.size.y) * 0.5,
    );
    paint_math_box_bounded(painter, body_pos, spec.body, body_g, depth + 1);
    let close_pos = Pos2::new(origin.x + geom.size.x - cw, origin.y);
    paint_vector_delimiter(painter, close_pos, Vec2::new(cw, h), spec.close, spec.color);
}

fn paint_vector_delimiter(
    painter: &egui::Painter,
    pos: Pos2,
    size: Vec2,
    delim: MathDelimiter,
    color: Color32,
) {
    if size.x <= 0.0 || delim == MathDelimiter::None {
        return;
    }
    let stroke = Stroke::new(1.4_f32, color);
    let (top, bot) = (pos.y + 1.0, pos.y + size.y - 1.0);
    let (left, right) = (pos.x + 1.0, pos.x + size.x - 1.0);
    let (mid_x, mid_y) = ((left + right) * 0.5, (top + bot) * 0.5);

    match delim {
        MathDelimiter::Pipe => {
            painter.line_segment([Pos2::new(mid_x, top), Pos2::new(mid_x, bot)], stroke);
        }
        MathDelimiter::DoublePipe => {
            let sep = ((right - left) * 0.28).clamp(1.2, 2.4);
            painter.line_segment(
                [Pos2::new(mid_x - sep, top), Pos2::new(mid_x - sep, bot)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(mid_x + sep, top), Pos2::new(mid_x + sep, bot)],
                stroke,
            );
        }
        MathDelimiter::BracketOpen => {
            painter.line_segment([Pos2::new(right, top), Pos2::new(left, top)], stroke);
            painter.line_segment([Pos2::new(left, top), Pos2::new(left, bot)], stroke);
            painter.line_segment([Pos2::new(left, bot), Pos2::new(right, bot)], stroke);
        }
        MathDelimiter::BracketClose => {
            painter.line_segment([Pos2::new(left, top), Pos2::new(right, top)], stroke);
            painter.line_segment([Pos2::new(right, top), Pos2::new(right, bot)], stroke);
            painter.line_segment([Pos2::new(right, bot), Pos2::new(left, bot)], stroke);
        }
        MathDelimiter::FloorOpen => {
            painter.line_segment([Pos2::new(left, top), Pos2::new(left, bot)], stroke);
            painter.line_segment([Pos2::new(left, bot), Pos2::new(right, bot)], stroke);
        }
        MathDelimiter::FloorClose => {
            painter.line_segment([Pos2::new(right, top), Pos2::new(right, bot)], stroke);
            painter.line_segment([Pos2::new(right, bot), Pos2::new(left, bot)], stroke);
        }
        MathDelimiter::CeilOpen => {
            painter.line_segment([Pos2::new(right, top), Pos2::new(left, top)], stroke);
            painter.line_segment([Pos2::new(left, top), Pos2::new(left, bot)], stroke);
        }
        MathDelimiter::CeilClose => {
            painter.line_segment([Pos2::new(left, top), Pos2::new(right, top)], stroke);
            painter.line_segment([Pos2::new(right, top), Pos2::new(right, bot)], stroke);
        }
        MathDelimiter::ParenOpen | MathDelimiter::ParenClose => {
            let (tip_x, ctrl_x) = if delim == MathDelimiter::ParenOpen {
                (right, left - (right - left) * 0.35)
            } else {
                (left, right + (right - left) * 0.35)
            };
            paint_quad_curve(
                painter,
                Pos2::new(tip_x, top),
                Pos2::new(ctrl_x, mid_y),
                Pos2::new(tip_x, bot),
                stroke,
            );
        }
        MathDelimiter::BraceOpen | MathDelimiter::BraceClose => {
            paint_curly_brace(
                painter,
                (left, mid_x, right),
                (top, mid_y, bot),
                delim,
                stroke,
            );
        }
        MathDelimiter::AngleOpen => {
            painter.line_segment([Pos2::new(right, top), Pos2::new(left, mid_y)], stroke);
            painter.line_segment([Pos2::new(left, mid_y), Pos2::new(right, bot)], stroke);
        }
        MathDelimiter::AngleClose => {
            painter.line_segment([Pos2::new(left, top), Pos2::new(right, mid_y)], stroke);
            painter.line_segment([Pos2::new(right, mid_y), Pos2::new(left, bot)], stroke);
        }
        MathDelimiter::None => {}
    }
}

fn paint_curly_brace(
    painter: &egui::Painter,
    xs: (f32, f32, f32),
    ys: (f32, f32, f32),
    delim: MathDelimiter,
    stroke: Stroke,
) {
    let (left, mid_x, right) = xs;
    let (top, mid_y, bot) = ys;
    let (tip_x, cusp_x) = if delim == MathDelimiter::BraceOpen {
        (right, left)
    } else {
        (left, right)
    };
    painter.line_segment([Pos2::new(tip_x, top), Pos2::new(mid_x, top + 2.0)], stroke);
    painter.line_segment(
        [Pos2::new(mid_x, top + 2.0), Pos2::new(mid_x, mid_y - 2.5)],
        stroke,
    );
    painter.line_segment(
        [Pos2::new(mid_x, mid_y - 2.5), Pos2::new(cusp_x, mid_y)],
        stroke,
    );
    painter.line_segment(
        [Pos2::new(cusp_x, mid_y), Pos2::new(mid_x, mid_y + 2.5)],
        stroke,
    );
    painter.line_segment(
        [Pos2::new(mid_x, mid_y + 2.5), Pos2::new(mid_x, bot - 2.0)],
        stroke,
    );
    painter.line_segment([Pos2::new(mid_x, bot - 2.0), Pos2::new(tip_x, bot)], stroke);
}

fn paint_quad_curve(painter: &egui::Painter, p0: Pos2, p1: Pos2, p2: Pos2, stroke: Stroke) {
    let steps = 12usize;
    let mut prev = p0;
    for step in 1..=steps {
        let t = step as f32 / steps as f32;
        let omt = 1.0 - t;
        let x = omt * omt * p0.x + 2.0 * omt * t * p1.x + t * t * p2.x;
        let y = omt * omt * p0.y + 2.0 * omt * t * p1.y + t * t * p2.y;
        let next = Pos2::new(x, y);
        painter.line_segment([prev, next], stroke);
        prev = next;
    }
}

pub(super) fn measure_accent_box(ui: &Ui, base: &MathBox, depth: usize) -> BoxGeom {
    let base_g = measure_math_box_bounded(ui, base, depth + 1);
    let headroom = (base_g.size.y * 0.28).clamp(4.0, 7.0);
    BoxGeom {
        size: Vec2::new(
            truncate_nonneg(base_g.size.x).max(6.0),
            base_g.size.y + headroom,
        ),
        children: vec![base_g],
    }
}

fn truncate_nonneg(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn paint_accent_box(
    painter: &egui::Painter,
    origin: Pos2,
    base: &MathBox,
    kind: MathAccent,
    color: Color32,
    geom: &BoxGeom,
    base_g: &BoxGeom,
    depth: usize,
) {
    let headroom = (geom.size.y - base_g.size.y).max(3.0);
    let base_x = origin.x + (geom.size.x - base_g.size.x) * 0.5;
    paint_math_box_bounded(
        painter,
        Pos2::new(base_x, origin.y + headroom),
        base,
        base_g,
        depth + 1,
    );
    let center = Pos2::new(origin.x + geom.size.x * 0.5, origin.y + headroom * 0.48);
    paint_accent_mark(painter, center, base_g.size, kind, color);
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
        MathAccent::VecArrow => {
            let hw = (base_size.x * 0.42).max(3.0);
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
        MathAccent::Tilde => {
            let hw = (base_size.x * 0.38).max(2.8);
            painter.line_segment(
                [
                    Pos2::new(cx - hw, cy + 0.8),
                    Pos2::new(cx - hw * 0.3, cy - 1.0),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(cx - hw * 0.3, cy - 1.0),
                    Pos2::new(cx + hw * 0.3, cy + 1.0),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(cx + hw * 0.3, cy + 1.0),
                    Pos2::new(cx + hw, cy - 0.8),
                ],
                stroke,
            );
        }
    }
}
