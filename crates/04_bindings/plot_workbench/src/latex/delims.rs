use super::{
    MAX_LATEX_DEPTH, MathBox,
    job::{append_bounded, math_box_to_layout_job_mode},
    paint::{BoxGeom, measure_math_box_bounded, paint_math_box_bounded},
};
use egui::{
    Align, Color32, FontId, Pos2, Stroke, Ui, Vec2,
    text::{LayoutJob, TextFormat},
};
use latex_math::MathDelimiter;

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
    let bounds = DelimBounds {
        left: pos.x + 1.0,
        right: pos.x + size.x - 1.0,
        top: pos.y + 1.0,
        bot: pos.y + size.y - 1.0,
    };
    match delim {
        MathDelimiter::Pipe | MathDelimiter::DoublePipe => {
            paint_pipe_delimiter(painter, bounds, delim, stroke);
        }
        MathDelimiter::BracketOpen
        | MathDelimiter::BracketClose
        | MathDelimiter::FloorOpen
        | MathDelimiter::FloorClose
        | MathDelimiter::CeilOpen
        | MathDelimiter::CeilClose => {
            paint_square_delimiter(painter, bounds, delim, stroke);
        }
        MathDelimiter::ParenOpen | MathDelimiter::ParenClose => {
            paint_paren_delimiter(painter, bounds, delim, stroke);
        }
        MathDelimiter::BraceOpen | MathDelimiter::BraceClose => {
            paint_curly_brace(
                painter,
                (bounds.left, bounds.mid_x(), bounds.right),
                (bounds.top, bounds.mid_y(), bounds.bot),
                delim,
                stroke,
            );
        }
        MathDelimiter::AngleOpen | MathDelimiter::AngleClose => {
            paint_angle_delimiter(painter, bounds, delim, stroke);
        }
        MathDelimiter::None => {}
    }
}

#[derive(Clone, Copy)]
struct DelimBounds {
    left: f32,
    right: f32,
    top: f32,
    bot: f32,
}

impl DelimBounds {
    fn mid_x(self) -> f32 {
        (self.left + self.right) * 0.5
    }

    fn mid_y(self) -> f32 {
        (self.top + self.bot) * 0.5
    }
}

fn paint_pipe_delimiter(
    painter: &egui::Painter,
    b: DelimBounds,
    delim: MathDelimiter,
    stroke: Stroke,
) {
    let mx = b.mid_x();
    if delim == MathDelimiter::Pipe {
        painter.line_segment([Pos2::new(mx, b.top), Pos2::new(mx, b.bot)], stroke);
    } else {
        let sep = ((b.right - b.left) * 0.28).clamp(1.2, 2.4);
        painter.line_segment(
            [Pos2::new(mx - sep, b.top), Pos2::new(mx - sep, b.bot)],
            stroke,
        );
        painter.line_segment(
            [Pos2::new(mx + sep, b.top), Pos2::new(mx + sep, b.bot)],
            stroke,
        );
    }
}

fn paint_square_delimiter(
    painter: &egui::Painter,
    b: DelimBounds,
    delim: MathDelimiter,
    stroke: Stroke,
) {
    let is_open = matches!(
        delim,
        MathDelimiter::BracketOpen | MathDelimiter::FloorOpen | MathDelimiter::CeilOpen
    );
    let (spine_x, serif_x) = if is_open {
        (b.left, b.right)
    } else {
        (b.right, b.left)
    };
    painter.line_segment(
        [Pos2::new(spine_x, b.top), Pos2::new(spine_x, b.bot)],
        stroke,
    );
    if !matches!(delim, MathDelimiter::FloorOpen | MathDelimiter::FloorClose) {
        painter.line_segment(
            [Pos2::new(spine_x, b.top), Pos2::new(serif_x, b.top)],
            stroke,
        );
    }
    if !matches!(delim, MathDelimiter::CeilOpen | MathDelimiter::CeilClose) {
        painter.line_segment(
            [Pos2::new(spine_x, b.bot), Pos2::new(serif_x, b.bot)],
            stroke,
        );
    }
}

fn paint_paren_delimiter(
    painter: &egui::Painter,
    b: DelimBounds,
    delim: MathDelimiter,
    stroke: Stroke,
) {
    let (tip_x, ctrl_x) = if delim == MathDelimiter::ParenOpen {
        (b.right, b.left - (b.right - b.left) * 0.35)
    } else {
        (b.left, b.right + (b.right - b.left) * 0.35)
    };
    paint_quad_curve(
        painter,
        Pos2::new(tip_x, b.top),
        Pos2::new(ctrl_x, b.mid_y()),
        Pos2::new(tip_x, b.bot),
        stroke,
    );
}

fn paint_angle_delimiter(
    painter: &egui::Painter,
    b: DelimBounds,
    delim: MathDelimiter,
    stroke: Stroke,
) {
    let (tip_x, apex_x) = if delim == MathDelimiter::AngleOpen {
        (b.right, b.left)
    } else {
        (b.left, b.right)
    };
    let my = b.mid_y();
    painter.line_segment([Pos2::new(tip_x, b.top), Pos2::new(apex_x, my)], stroke);
    painter.line_segment([Pos2::new(apex_x, my), Pos2::new(tip_x, b.bot)], stroke);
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
