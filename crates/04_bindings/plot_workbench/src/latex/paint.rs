//! Measurement and 2D painting for [`MathBox`] trees.

use egui::{Color32, FontId, Pos2, Stroke, Ui, Vec2};

use super::{MAX_LATEX_DEPTH, MAX_LAYOUT_CHARS, MathBox, accents, aligned, delims, truncate_chars};

#[derive(Clone, Debug)]
pub(super) struct BoxGeom {
    pub(super) size: Vec2,
    pub(super) children: Vec<BoxGeom>,
}

pub(super) fn measure_math_box(ui: &Ui, b: &MathBox) -> BoxGeom {
    measure_math_box_bounded(ui, b, 0)
}

fn measure_script_box(
    ui: &Ui,
    base: Option<&MathBox>,
    sup: Option<&MathBox>,
    sub: Option<&MathBox>,
    depth: usize,
) -> BoxGeom {
    let mut children = Vec::new();
    let mut width: f32 = 0.0;
    let mut base_h: f32 = 12.0;
    if let Some(b) = base {
        let bg = measure_math_box_bounded(ui, b, depth + 1);
        width += bg.size.x;
        base_h = bg.size.y;
        children.push(bg);
    }
    let mut script_w: f32 = 0.0;
    if let Some(sp) = sup {
        let spg = measure_math_box_bounded(ui, sp, depth + 1);
        script_w = script_w.max(spg.size.x);
        children.push(spg);
    }
    if let Some(sb) = sub {
        let sbg = measure_math_box_bounded(ui, sb, depth + 1);
        script_w = script_w.max(sbg.size.x);
        children.push(sbg);
    }
    BoxGeom {
        size: Vec2::new(width + script_w, base_h * 1.2),
        children,
    }
}

fn measure_text_box(ui: &Ui, text: &str, font_id: &FontId, color: Color32) -> BoxGeom {
    let bounded_text = truncate_chars(text, MAX_LAYOUT_CHARS).to_owned();
    let galley = ui
        .painter()
        .layout_no_wrap(bounded_text.clone(), font_id.clone(), color);
    let raw_size = galley.size();
    let size = if !bounded_text.is_empty() && (raw_size.x <= 0.0 || raw_size.y <= 0.0) {
        Vec2::new(
            (bounded_text.chars().count() as f32 * font_id.size * 0.55).max(1.0),
            font_id.size.max(10.0),
        )
    } else {
        raw_size
    };
    BoxGeom {
        size,
        children: Vec::new(),
    }
}

fn measure_row_box(ui: &Ui, boxes: &[MathBox], depth: usize) -> BoxGeom {
    let (mut width, mut height, mut children) = (0.0_f32, 0.0_f32, Vec::new());
    for child in boxes {
        let cg = measure_math_box_bounded(ui, child, depth + 1);
        width += cg.size.x;
        height = height.max(cg.size.y);
        children.push(cg);
    }
    BoxGeom {
        size: Vec2::new(width, height.max(12.0)),
        children,
    }
}

pub(super) fn measure_math_box_bounded(ui: &Ui, b: &MathBox, depth: usize) -> BoxGeom {
    if depth > MAX_LATEX_DEPTH {
        return BoxGeom {
            size: Vec2::ZERO,
            children: Vec::new(),
        };
    }
    match b {
        MathBox::Text {
            text,
            font_id,
            color,
            ..
        } => measure_text_box(ui, text, font_id, *color),
        MathBox::Row(boxes) => measure_row_box(ui, boxes, depth),
        MathBox::Fraction {
            numerator,
            denominator,
        } => {
            let num_g = measure_math_box_bounded(ui, numerator, depth + 1);
            let den_g = measure_math_box_bounded(ui, denominator, depth + 1);
            let size = Vec2::new(
                num_g.size.x.max(den_g.size.x) + 6.0,
                num_g.size.y + den_g.size.y + 4.0,
            );
            BoxGeom {
                size,
                children: vec![num_g, den_g],
            }
        }
        MathBox::Sqrt(radicand) => {
            let rad_g = measure_math_box_bounded(ui, radicand, depth + 1);
            let size = Vec2::new(rad_g.size.y * 0.6 + rad_g.size.x + 4.0, rad_g.size.y + 3.0);
            BoxGeom {
                size,
                children: vec![rad_g],
            }
        }
        MathBox::Script { base, sup, sub } => {
            measure_script_box(ui, base.as_deref(), sup.as_deref(), sub.as_deref(), depth)
        }
        MathBox::Delimited {
            open,
            body,
            close,
            font_id,
            color,
        } => delims::measure_delimited_box(ui, *open, body, *close, font_id, *color, depth),
        MathBox::Accent { base, .. } => accents::measure_accent_box(ui, base, depth),
        MathBox::Aligned(rows) => aligned::measure_aligned_box(ui, rows, depth),
    }
}

pub(super) fn paint_math_box(
    painter: &egui::Painter,
    origin: Pos2,
    math_box: &MathBox,
    geom: &BoxGeom,
) {
    paint_math_box_bounded(painter, origin, math_box, geom, 0);
}

struct FractionPaint<'a> {
    width: f32,
    numerator: &'a MathBox,
    denominator: &'a MathBox,
    num_g: &'a BoxGeom,
    den_g: &'a BoxGeom,
}

fn paint_fraction_box(
    painter: &egui::Painter,
    origin: Pos2,
    spec: FractionPaint<'_>,
    depth: usize,
) {
    let num_x = origin.x + (spec.width - spec.num_g.size.x) / 2.0;
    paint_math_box_bounded(
        painter,
        Pos2::new(num_x, origin.y),
        spec.numerator,
        spec.num_g,
        depth + 1,
    );
    let line_y = origin.y + spec.num_g.size.y + 2.0;
    let stroke_color = get_color(spec.numerator, depth + 1).unwrap_or(Color32::WHITE);
    painter.line_segment(
        [
            Pos2::new(origin.x, line_y),
            Pos2::new(origin.x + spec.width, line_y),
        ],
        Stroke::new(1.2_f32, stroke_color),
    );
    let den_x = origin.x + (spec.width - spec.den_g.size.x) / 2.0;
    paint_math_box_bounded(
        painter,
        Pos2::new(den_x, line_y + 2.0),
        spec.denominator,
        spec.den_g,
        depth + 1,
    );
}

fn paint_sqrt_box(
    painter: &egui::Painter,
    origin: Pos2,
    radicand: &MathBox,
    rad_g: &BoxGeom,
    depth: usize,
) {
    let sqrt_w = rad_g.size.y * 0.5;
    let color = get_color(radicand, depth + 1).unwrap_or(Color32::WHITE);
    let galley = painter.layout_no_wrap(
        "√".to_string(),
        FontId::proportional(rad_g.size.y.max(1.0)),
        color,
    );
    painter.galley(origin, galley, color);
    let rad_origin = Pos2::new(origin.x + sqrt_w + 2.0, origin.y + 3.0);
    paint_math_box_bounded(painter, rad_origin, radicand, rad_g, depth + 1);
    let bar_y = origin.y + 2.0;
    let bar_start = origin.x + sqrt_w + 1.0;
    painter.line_segment(
        [
            Pos2::new(bar_start, bar_y),
            Pos2::new(bar_start + rad_g.size.x + 2.0, bar_y),
        ],
        Stroke::new(1.2_f32, color),
    );
}

fn paint_script_box(
    painter: &egui::Painter,
    origin: Pos2,
    geom: &BoxGeom,
    base: Option<&MathBox>,
    sup: Option<&MathBox>,
    sub: Option<&MathBox>,
    depth: usize,
) {
    let mut idx = 0;
    let mut x = origin.x;
    if let (Some(b), Some(bg)) = (base, geom.children.get(idx)) {
        paint_math_box_bounded(painter, Pos2::new(x, origin.y), b, bg, depth + 1);
        x += bg.size.x;
        idx += 1;
    }
    if let (Some(sp), Some(spg)) = (sup, geom.children.get(idx)) {
        paint_math_box_bounded(painter, Pos2::new(x, origin.y), sp, spg, depth + 1);
        idx += 1;
    }
    if let (Some(sb), Some(sbg)) = (sub, geom.children.get(idx)) {
        let sub_y = origin.y + geom.size.y - sbg.size.y;
        paint_math_box_bounded(painter, Pos2::new(x, sub_y), sb, sbg, depth + 1);
    }
}

fn paint_row_boxes(
    painter: &egui::Painter,
    origin: Pos2,
    row_height: f32,
    boxes: &[MathBox],
    children: &[BoxGeom],
    depth: usize,
) {
    let mut x = origin.x;
    for (child_box, child_geom) in boxes.iter().zip(children) {
        let child_y = origin.y + (row_height - child_geom.size.y) * 0.5;
        paint_math_box_bounded(
            painter,
            Pos2::new(x, child_y),
            child_box,
            child_geom,
            depth + 1,
        );
        x += child_geom.size.x;
    }
}

fn paint_decorated_box(
    painter: &egui::Painter,
    origin: Pos2,
    math_box: &MathBox,
    geom: &BoxGeom,
    depth: usize,
) {
    match (math_box, geom.children.as_slice()) {
        (MathBox::Script { base, sup, sub }, _) => {
            paint_script_box(
                painter,
                origin,
                geom,
                base.as_deref(),
                sup.as_deref(),
                sub.as_deref(),
                depth,
            );
        }
        (
            MathBox::Delimited {
                open,
                body,
                close,
                font_id,
                color,
            },
            [body_g],
        ) => {
            let spec = delims::DelimPaintSpec {
                open: *open,
                body,
                close: *close,
                font_id,
                color: *color,
            };
            delims::paint_delimited_box(painter, origin, &spec, geom, body_g, depth);
        }
        (MathBox::Accent { base, kind, color }, [base_g]) => {
            let spec = accents::AccentPaintSpec {
                base,
                kind: *kind,
                color: *color,
                geom,
                base_g,
            };
            accents::paint_accent_box(painter, origin, &spec, depth);
        }
        (MathBox::Aligned(rows), row_geoms) => {
            aligned::paint_aligned_box(painter, origin, rows, row_geoms, depth);
        }
        _ => {}
    }
}

pub(super) fn paint_math_box_bounded(
    painter: &egui::Painter,
    origin: Pos2,
    math_box: &MathBox,
    geom: &BoxGeom,
    depth: usize,
) {
    if depth > MAX_LATEX_DEPTH {
        return;
    }
    match (math_box, geom.children.as_slice()) {
        (
            MathBox::Text {
                text,
                font_id,
                color,
                ..
            },
            _,
        ) => {
            let bounded_text = truncate_chars(text, MAX_LAYOUT_CHARS).to_owned();
            let galley = painter.layout_no_wrap(bounded_text, font_id.clone(), *color);
            painter.galley(origin, galley, *color);
        }
        (MathBox::Row(boxes), children) => {
            paint_row_boxes(painter, origin, geom.size.y, boxes, children, depth);
        }
        (
            MathBox::Fraction {
                numerator,
                denominator,
            },
            [num_g, den_g],
        ) => {
            let spec = FractionPaint {
                width: geom.size.x,
                numerator,
                denominator,
                num_g,
                den_g,
            };
            paint_fraction_box(painter, origin, spec, depth);
        }
        (MathBox::Sqrt(radicand), [rad_g]) => {
            paint_sqrt_box(painter, origin, radicand, rad_g, depth);
        }
        _ => paint_decorated_box(painter, origin, math_box, geom, depth),
    }
}

pub(super) fn get_color(b: &MathBox, depth: usize) -> Option<Color32> {
    if depth > MAX_LATEX_DEPTH {
        return None;
    }
    match b {
        MathBox::Text { color, .. } => Some(*color),
        MathBox::Row(vec) => vec.first().and_then(|child| get_color(child, depth + 1)),
        MathBox::Fraction { numerator, .. } => get_color(numerator, depth + 1),
        MathBox::Sqrt(r) => get_color(r, depth + 1),
        MathBox::Script { base, .. } => base
            .as_deref()
            .and_then(|child| get_color(child, depth + 1)),
        MathBox::Delimited { color, .. } | MathBox::Accent { color, .. } => Some(*color),
        MathBox::Aligned(rows) => rows
            .iter()
            .flat_map(|r| r.iter())
            .find_map(|cell| get_color(cell, depth + 1)),
    }
}
