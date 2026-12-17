//! LaTeX 2D box layout, single-line `LayoutJob` formatting, and screen-reader speech synthesis.

mod accents;
mod aligned;
mod delims;
mod job;
mod lower;
mod paint;
mod prose;
mod speech;

#[cfg(test)]
mod audit_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod unify_tests;

use egui::{
    Color32, FontId, Response, Sense, TextStyle, Ui,
    text::{LayoutJob, TextFormat},
};
use latex_math::ParseBudget;
pub use latex_math::{LatexParseError, MathAccent, MathDelimiter};

pub(crate) use self::speech::math_box_to_speech;
pub use self::{job::math_box_to_layout_job, speech::format_math_for_speech};

/// A 2D box node representing TeX mathematical layout elements.
#[derive(Clone, Debug, PartialEq)]
pub enum MathBox {
    /// Plain text or symbol fragment.
    Text {
        /// Rendered text payload.
        text: String,
        /// Font used to measure and paint the text.
        font_id: FontId,
        /// Foreground text color.
        color: Color32,
        /// Whether the fragment is rendered in math italics.
        italics: bool,
    },
    /// Horizontal sequence of boxes.
    Row(Vec<MathBox>),
    /// Stacked fraction numerator over denominator.
    Fraction {
        /// Numerator expression above the fraction bar.
        numerator: Box<MathBox>,
        /// Denominator expression below the fraction bar.
        denominator: Box<MathBox>,
    },
    /// Square root expression with radicand.
    Sqrt(Box<MathBox>),
    /// Superscript and/or subscript attached to an optional base.
    Script {
        /// Optional base expression.
        base: Option<Box<MathBox>>,
        /// Optional superscript expression.
        sup: Option<Box<MathBox>>,
        /// Optional subscript expression.
        sub: Option<Box<MathBox>>,
    },
    /// Height-scaled paired delimiters wrapping an inner `MathBox`.
    Delimited {
        /// Opening delimiter kind.
        open: MathDelimiter,
        /// Enclosed body expression.
        body: Box<MathBox>,
        /// Closing delimiter kind.
        close: MathDelimiter,
        /// Font size reference for delimiter sizing.
        font_id: FontId,
        /// Stroke and glyph color.
        color: Color32,
    },
    /// Over-symbol accent (such as `\dot{x}` or `\ddot{x}`).
    Accent {
        /// Base expression under the accent.
        base: Box<MathBox>,
        /// Accent mark kind.
        kind: MathAccent,
        /// Accent stroke color.
        color: Color32,
    },
    /// Multi-row, multi-column 2D aligned grid (such as `\begin{aligned}...\end{aligned}`).
    Aligned(Vec<Vec<MathBox>>),
}

pub(super) const MAX_LATEX_INPUT_BYTES: usize = ParseBudget::UI.max_bytes;
pub(super) const MAX_LATEX_DEPTH: usize = ParseBudget::UI.max_depth;
pub(super) const MAX_MATH_BOX_NODES: usize = ParseBudget::UI.max_nodes;
pub(super) const MAX_LAYOUT_CHARS: usize = 4_096;
pub(super) const MAX_FALLBACK_CHARS: usize = 2_048;

pub(super) fn truncate_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &text[..byte_idx],
        None => text,
    }
}

pub(super) fn consume_node(remaining_nodes: &mut usize) -> Result<(), LatexParseError> {
    if *remaining_nodes == 0 {
        return Err(LatexParseError::NodeBudgetExceeded);
    }
    *remaining_nodes -= 1;
    Ok(())
}

/// Renders a mathematical LaTeX formula using 2D box layout in egui UI.
pub fn render_math_label(
    ui: &mut Ui,
    text: &str,
    style: TextStyle,
    default_color: Color32,
) -> Response {
    let font_id = style.resolve(ui.style());
    let color = default_color;
    let math_box = parse_latex_to_box(text, &font_id, color).unwrap_or_else(|_| MathBox::Text {
        text: truncate_chars(text, MAX_FALLBACK_CHARS).to_string(),
        font_id: font_id.clone(),
        color,
        italics: false,
    });

    render_math_box_ui(ui, &math_box)
}

/// Renders a `MathBox` tree directly onto egui UI canvas.
pub fn render_math_box_ui(ui: &mut Ui, math_box: &MathBox) -> Response {
    let geom = paint::measure_math_box(ui, math_box);
    let (rect, response) = ui.allocate_exact_size(geom.size, Sense::hover());

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        paint::paint_math_box(painter, rect.min, math_box, &geom);
    }

    let spoken = math_box_to_speech(math_box);
    if !spoken.is_empty() {
        let enabled = ui.is_enabled();
        let info_label = spoken.clone();
        response.widget_info(move || {
            egui::WidgetInfo::labeled(egui::WidgetType::Label, enabled, info_label.clone())
        });
        ui.ctx().accesskit_node_builder(response.id, |builder| {
            builder.set_role(egui::accesskit::Role::Label);
            builder.set_label(spoken);
        });
    }

    response
}

/// Parses a LaTeX string into an `egui::text::LayoutJob`.
pub fn parse_latex_to_layout_job(
    text: &str,
    style: TextStyle,
    ui: &Ui,
    default_color: Color32,
) -> LayoutJob {
    let font_id = style.resolve(ui.style());
    parse_latex_with_font(text, font_id, default_color)
}

/// Parses an axis, legend, or plot annotation label into a single-line `LayoutJob`.
///
/// Labels containing `$` delegate to [`parse_prose_with_inline_math`] (keeping unmatched currency
/// `$` labels upright), labels containing `\` delegate to single-line LaTeX layout, and plain
/// labels render upright while formatting full alphanumeric `_` and `^` runs as scripts.
pub fn parse_plot_label_to_layout_job(
    text: &str,
    style: TextStyle,
    ui: &Ui,
    default_color: Color32,
) -> LayoutJob {
    let font_id = style.resolve(ui.style());
    parse_plot_label_with_font(text, font_id, default_color)
}

/// Parses a plot label using an explicit `FontId` and base `Color32`.
///
/// ```
/// use egui::{Color32, FontId};
/// use plot_workbench::latex::parse_plot_label_with_font;
///
/// let job = parse_plot_label_with_font("x_0 + \\alpha", FontId::proportional(14.0), Color32::WHITE);
/// assert!(!job.text.is_empty());
/// ```
pub fn parse_plot_label_with_font(text: &str, font_id: FontId, color: Color32) -> LayoutJob {
    if text.is_empty() {
        return LayoutJob::default();
    }
    if text.contains('$') {
        return parse_prose_with_font(text, font_id, color);
    }
    if text.contains('\\') {
        return parse_latex_single_line_with_font(text, font_id, color);
    }
    if text.len() > MAX_LATEX_INPUT_BYTES {
        let mut job = LayoutJob::default();
        append_upright_fallback(&mut job, text, font_id, color, MAX_FALLBACK_CHARS);
        return job;
    }
    prose::layout_prose_without_dollars(text, font_id, color, false)
}

fn parse_latex_single_line_with_font(text: &str, font_id: FontId, color: Color32) -> LayoutJob {
    let mut job = LayoutJob::default();
    match parse_latex_to_box(text, &font_id, color) {
        Ok(math_box) => {
            let mut remaining_chars = MAX_LAYOUT_CHARS;
            job::math_box_to_layout_job_mode(&math_box, &mut job, 0, &mut remaining_chars, true);
        }
        Err(_) => append_upright_fallback(&mut job, text, font_id, color, MAX_FALLBACK_CHARS),
    }
    job
}

/// Parses prose containing optional `$...$` or `$$...$$` inline LaTeX math into a `LayoutJob`.
pub fn parse_prose_with_inline_math(
    text: &str,
    style: TextStyle,
    ui: &Ui,
    default_color: Color32,
) -> LayoutJob {
    let font_id = style.resolve(ui.style());
    parse_prose_with_font(text, font_id, default_color)
}

/// Parses prose with optional `$...$` inline math using an explicit `FontId` and `Color32`.
pub fn parse_prose_with_font(text: &str, font_id: FontId, color: Color32) -> LayoutJob {
    let mut job = LayoutJob::default();
    if text.is_empty() {
        return job;
    }
    if !text.contains('$') {
        return prose::layout_prose_without_dollars(text, font_id, color, true);
    }
    match parse_prose_to_box(text, &font_id, color) {
        Ok(math_box) => {
            let mut remaining_chars = MAX_LAYOUT_CHARS;
            job::math_box_to_layout_job_mode(&math_box, &mut job, 0, &mut remaining_chars, true);
        }
        Err(_) => append_upright_fallback(&mut job, text, font_id, color, MAX_FALLBACK_CHARS),
    }
    job
}

pub(super) fn append_upright_fallback(
    job: &mut LayoutJob,
    text: &str,
    font_id: FontId,
    color: Color32,
    max_chars: usize,
) {
    job.append(
        truncate_chars(text, max_chars),
        0.0,
        TextFormat {
            font_id,
            color,
            ..Default::default()
        },
    );
}

/// Parses a LaTeX string using a specific `FontId` and base `Color32`.
pub fn parse_latex_with_font(text: &str, font_id: FontId, color: Color32) -> LayoutJob {
    let mut job = LayoutJob::default();
    if text.is_empty() {
        return job;
    }

    match parse_latex_to_box(text, &font_id, color) {
        Ok(math_box) => {
            math_box_to_layout_job(&math_box, &mut job);
        }
        Err(_) => append_upright_fallback(&mut job, text, font_id, color, MAX_FALLBACK_CHARS),
    }

    job
}

pub(super) fn split_prose_math_spans(text: &str) -> Result<Vec<(bool, &str)>, LatexParseError> {
    let mut spans = Vec::new();
    let mut cursor = 0;
    while let Some(rel_dollar) = text[cursor..].find('$') {
        let dollar_idx = cursor + rel_dollar;
        if dollar_idx > cursor {
            spans.push((false, &text[cursor..dollar_idx]));
        }
        let delim = if text[dollar_idx..].starts_with("$$") {
            "$$"
        } else {
            "$"
        };
        let math_start = dollar_idx + delim.len();
        let rel_end = text[math_start..]
            .find(delim)
            .ok_or(LatexParseError::SyntaxError)?;
        spans.push((true, &text[math_start..math_start + rel_end]));
        cursor = math_start + rel_end + delim.len();
    }
    if cursor < text.len() {
        spans.push((false, &text[cursor..]));
    }
    Ok(spans)
}

fn parse_prose_to_box(
    text: &str,
    base_font_id: &FontId,
    color: Color32,
) -> Result<MathBox, LatexParseError> {
    if text.len() > MAX_LATEX_INPUT_BYTES {
        return Err(LatexParseError::InputTooLong);
    }
    let mut remaining_nodes = MAX_MATH_BOX_NODES;
    let spans = split_prose_math_spans(text)?;
    let mut boxes = Vec::new();
    for (is_math, part) in spans {
        if part.is_empty() {
            continue;
        }
        if is_math {
            let sub = lower::parse_math_expression_boxes(
                part,
                base_font_id,
                color,
                1,
                &mut remaining_nodes,
            )?;
            boxes.extend(sub);
        } else {
            consume_node(&mut remaining_nodes)?;
            boxes.push(MathBox::Text {
                text: part.to_string(),
                font_id: base_font_id.clone(),
                color,
                italics: false,
            });
        }
    }
    simplify_boxes(boxes, &mut remaining_nodes)
}

/// Parses a LaTeX string into a [`MathBox`] AST tree.
pub fn parse_latex_to_box(
    text: &str,
    base_font_id: &FontId,
    color: Color32,
) -> Result<MathBox, LatexParseError> {
    if text.len() > MAX_LATEX_INPUT_BYTES {
        return Err(LatexParseError::InputTooLong);
    }
    let mut remaining_nodes = MAX_MATH_BOX_NODES;
    parse_latex_to_box_bounded(text, base_font_id, color, 0, &mut remaining_nodes)
}

pub(super) fn parse_latex_to_box_bounded(
    text: &str,
    base_font_id: &FontId,
    color: Color32,
    depth: usize,
    remaining_nodes: &mut usize,
) -> Result<MathBox, LatexParseError> {
    if text.len() > MAX_LATEX_INPUT_BYTES {
        return Err(LatexParseError::InputTooLong);
    }
    if depth > MAX_LATEX_DEPTH {
        return Err(LatexParseError::DepthLimitExceeded);
    }
    if text.is_empty() {
        consume_node(remaining_nodes)?;
        return Ok(MathBox::Row(Vec::new()));
    }
    if text.contains('$')
        && let Some(res) =
            parse_dollar_delimited_boxes(text, base_font_id, color, depth, remaining_nodes)
    {
        return res;
    }
    let boxes =
        lower::parse_math_expression_boxes(text, base_font_id, color, depth, remaining_nodes)?;
    simplify_boxes(boxes, remaining_nodes)
}

fn parse_dollar_delimited_boxes(
    text: &str,
    base_font_id: &FontId,
    color: Color32,
    depth: usize,
    remaining_nodes: &mut usize,
) -> Option<Result<MathBox, LatexParseError>> {
    let parts: Vec<&str> = text.split('$').collect();
    if parts.len() % 2 != 1 {
        return None;
    }
    let mut boxes = Vec::new();
    for (idx, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if idx % 2 == 1 {
            match lower::parse_math_expression_boxes(
                part,
                base_font_id,
                color,
                depth + 1,
                remaining_nodes,
            ) {
                Ok(sub_boxes) => boxes.extend(sub_boxes),
                Err(err) => return Some(Err(err)),
            }
        } else {
            if let Err(err) = consume_node(remaining_nodes) {
                return Some(Err(err));
            }
            boxes.push(MathBox::Text {
                text: (*part).to_string(),
                font_id: base_font_id.clone(),
                color,
                italics: false,
            });
        }
    }
    Some(simplify_boxes(boxes, remaining_nodes))
}

fn finish_line_row(
    cur_row: Vec<MathBox>,
    remaining_nodes: &mut usize,
) -> Result<MathBox, LatexParseError> {
    if cur_row.len() == 1 {
        Ok(cur_row.into_iter().next().unwrap())
    } else {
        consume_node(remaining_nodes)?;
        Ok(MathBox::Row(cur_row))
    }
}

fn simplify_boxes(
    boxes: Vec<MathBox>,
    remaining_nodes: &mut usize,
) -> Result<MathBox, LatexParseError> {
    let has_line_break = boxes
        .iter()
        .any(|b| matches!(b, MathBox::Text { text, .. } if text == "\n"));
    if has_line_break {
        let mut rows: Vec<Vec<MathBox>> = Vec::new();
        let mut cur_row: Vec<MathBox> = Vec::new();
        for b in boxes {
            if matches!(&b, MathBox::Text { text, .. } if text == "\n") {
                rows.push(vec![finish_line_row(
                    std::mem::take(&mut cur_row),
                    remaining_nodes,
                )?]);
            } else {
                cur_row.push(b);
            }
        }
        if !cur_row.is_empty() {
            rows.push(vec![finish_line_row(cur_row, remaining_nodes)?]);
        }
        consume_node(remaining_nodes)?;
        return Ok(MathBox::Aligned(rows));
    }
    if boxes.len() == 1 {
        Ok(boxes.into_iter().next().unwrap())
    } else {
        consume_node(remaining_nodes)?;
        Ok(MathBox::Row(boxes))
    }
}
