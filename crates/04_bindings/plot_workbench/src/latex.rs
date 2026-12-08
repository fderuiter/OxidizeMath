use egui::{
    Align, Color32, FontId, Response, Sense, TextStyle, Ui,
    text::{LayoutJob, TextFormat},
};

#[path = "latex_delims.rs"]
mod latex_delims;
#[path = "latex_layout.rs"]
mod layout;
#[path = "latex_paint.rs"]
mod paint;
#[path = "latex_parse.rs"]
mod parse;
#[path = "latex_parse_cmds.rs"]
mod parse_cmds;
#[path = "latex_symbols.rs"]
mod symbols;

pub use layout::math_box_to_layout_job;
use layout::{BoxGeom, append_bounded, math_box_to_layout_job_mode};
use paint::{measure_math_box, measure_math_box_bounded, paint_math_box, paint_math_box_bounded};
use parse::{parse_latex_to_box_bounded, parse_math_expression_boxes, simplify_boxes};

pub use latex_delims::{MathAccent, MathDelimiter};

/// A 2D box node representing TeX mathematical layout elements.
#[derive(Clone, Debug, PartialEq)]
pub enum MathBox {
    /// Plain text or symbol fragment.
    Text {
        /// Text content to render.
        text: String,
        /// Font used for this fragment.
        font_id: FontId,
        /// Foreground color for this fragment.
        color: Color32,
        /// Whether to render the fragment in italic style.
        italics: bool,
    },
    /// Horizontal sequence of boxes.
    Row(Vec<MathBox>),
    /// Stacked fraction numerator over denominator.
    Fraction {
        /// Numerator box positioned above the fraction bar.
        numerator: Box<MathBox>,
        /// Denominator box positioned below the fraction bar.
        denominator: Box<MathBox>,
    },
    /// Square root expression with radicand.
    Sqrt(Box<MathBox>),
    /// Superscript and/or subscript attached to an optional base.
    Script {
        /// Optional base box receiving the scripts.
        base: Option<Box<MathBox>>,
        /// Optional superscript box.
        sup: Option<Box<MathBox>>,
        /// Optional subscript box.
        sub: Option<Box<MathBox>>,
    },
    /// Height-scaled paired delimiters wrapping an inner `MathBox`.
    Delimited {
        /// Opening delimiter glyph.
        open: MathDelimiter,
        /// Inner mathematical expression.
        body: Box<MathBox>,
        /// Closing delimiter glyph.
        close: MathDelimiter,
        /// Font used for delimiter sizing and fallback glyphs.
        font_id: FontId,
        /// Foreground color for the delimiters.
        color: Color32,
    },
    /// Over-symbol accent (such as `\dot{x}` or `\ddot{x}`).
    Accent {
        /// Base expression under the accent.
        base: Box<MathBox>,
        /// Accent mark kind drawn above `base`.
        kind: MathAccent,
        /// Foreground color for the accent mark.
        color: Color32,
    },
}

const MAX_LATEX_INPUT_BYTES: usize = 2_048;
const MAX_LATEX_DEPTH: usize = 16;
const MAX_MATH_BOX_NODES: usize = 256;
const MAX_LAYOUT_CHARS: usize = 4_096;
const MAX_FALLBACK_CHARS: usize = 2_048;

fn truncate_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &text[..byte_idx],
        None => text,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Error returned when bounded LaTeX math parsing fails.
pub enum LatexParseError {
    /// Input string exceeded maximum byte budget.
    InputTooLong,
    /// Expression nesting exceeded maximum recursion depth.
    DepthLimitExceeded,
    /// Parsed `MathBox` AST exceeded maximum node budget.
    NodeBudgetExceeded,
    /// Malformed LaTeX syntax (unbalanced braces or missing command argument).
    SyntaxError,
}

impl std::fmt::Display for LatexParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InputTooLong => f.write_str("LaTeX input exceeds maximum length"),
            Self::DepthLimitExceeded => f.write_str("LaTeX nesting exceeds maximum depth"),
            Self::NodeBudgetExceeded => f.write_str("LaTeX AST exceeds maximum node budget"),
            Self::SyntaxError => f.write_str("Malformed LaTeX math expression"),
        }
    }
}

impl std::error::Error for LatexParseError {}

fn consume_node(remaining_nodes: &mut usize) -> Result<(), LatexParseError> {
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
    let geom = measure_math_box(ui, math_box);
    let (rect, response) = ui.allocate_exact_size(geom.size, Sense::hover());

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        paint_math_box(painter, rect.min, math_box, &geom);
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
    layout_plain_plot_label(text, font_id, color)
}

fn parse_latex_single_line_with_font(text: &str, font_id: FontId, color: Color32) -> LayoutJob {
    let mut job = LayoutJob::default();
    match parse_latex_to_box(text, &font_id, color) {
        Ok(math_box) => {
            let mut remaining_chars = MAX_LAYOUT_CHARS;
            math_box_to_layout_job_mode(&math_box, &mut job, 0, &mut remaining_chars, true);
        }
        Err(_) => append_upright_fallback(&mut job, text, font_id, color, MAX_FALLBACK_CHARS),
    }
    job
}

fn read_plain_label_script(rest: &str) -> Option<(&str, usize)> {
    let first = rest.chars().next()?;
    if first == '{' {
        let mut depth = 0_usize;
        for (idx, ch) in rest.char_indices() {
            if ch == '\n' {
                return None;
            }
            if ch == '{' {
                depth += 1;
                if depth > MAX_LATEX_DEPTH {
                    return None;
                }
            } else if ch == '}' {
                depth -= 1;
                if depth == 0 {
                    let inner = &rest[1..idx];
                    return (!inner.is_empty()).then_some((inner, idx + 1));
                }
            }
        }
        return None;
    }
    let sign_len = if matches!(first, '+' | '-') {
        first.len_utf8()
    } else {
        0
    };
    let alnum_len: usize = rest[sign_len..]
        .chars()
        .take_while(|c| c.is_alphanumeric())
        .map(char::len_utf8)
        .sum();
    if alnum_len > 0 {
        let end = sign_len + alnum_len;
        return Some((&rest[..end], end));
    }
    if matches!(first, '+' | '-' | '*' | '′') {
        let len = first.len_utf8();
        return Some((&rest[..len], len));
    }
    None
}

fn layout_plain_plot_label(text: &str, font_id: FontId, color: Color32) -> LayoutJob {
    let mut job = LayoutJob::default();
    let script_font_id = FontId::new((font_id.size * 0.75).max(8.0), font_id.family.clone());
    let base_fmt = TextFormat {
        font_id,
        color,
        valign: Align::Center,
        ..Default::default()
    };
    let mut remaining_chars = MAX_LAYOUT_CHARS;
    let mut remaining_nodes = MAX_MATH_BOX_NODES;
    let mut plain_start = 0_usize;
    let mut cursor = 0_usize;
    let mut has_base = false;

    while cursor < text.len() && remaining_chars > 0 {
        let ch = text[cursor..].chars().next().unwrap_or('\0');
        let ch_len = ch.len_utf8();
        if (ch == '_' || ch == '^')
            && has_base
            && remaining_nodes > 0
            && let Some((script, consumed)) = read_plain_label_script(&text[cursor + ch_len..])
        {
            append_bounded(
                &mut job,
                &text[plain_start..cursor],
                0.0,
                base_fmt.clone(),
                &mut remaining_chars,
            );
            let script_fmt = TextFormat {
                font_id: script_font_id.clone(),
                color,
                valign: if ch == '_' { Align::Max } else { Align::Min },
                ..Default::default()
            };
            append_bounded(&mut job, script, 0.0, script_fmt, &mut remaining_chars);
            remaining_nodes -= 1;
            cursor += ch_len + consumed;
            plain_start = cursor;
            has_base = true;
            continue;
        }
        has_base = !ch.is_whitespace() && !matches!(ch, '(' | '[' | '{' | '=' | '/' | ',' | ':');
        cursor += ch_len;
    }
    append_bounded(
        &mut job,
        &text[plain_start..],
        0.0,
        base_fmt,
        &mut remaining_chars,
    );
    job
}

/// Parses prose containing optional `$...$` or `$$...$$` inline LaTeX math into a `LayoutJob`.
///
/// Text outside `$...$` delimiters renders as upright prose without math italicization or
/// `_`/`^` script parsing, and inline `\frac{num}{den}` terms format on one line with `⁄`.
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
        let cap = if text.len() > MAX_LATEX_INPUT_BYTES {
            MAX_FALLBACK_CHARS
        } else {
            MAX_LAYOUT_CHARS
        };
        append_upright_fallback(&mut job, text, font_id, color, cap);
        return job;
    }
    match parse_prose_to_box(text, &font_id, color) {
        Ok(math_box) => {
            let mut remaining_chars = MAX_LAYOUT_CHARS;
            math_box_to_layout_job_mode(&math_box, &mut job, 0, &mut remaining_chars, true);
        }
        Err(_) => append_upright_fallback(&mut job, text, font_id, color, MAX_FALLBACK_CHARS),
    }
    job
}

fn append_upright_fallback(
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

fn split_prose_math_spans(text: &str) -> Result<Vec<(bool, &str)>, LatexParseError> {
    let mut spans = Vec::new();
    let mut cursor = 0;
    while let Some(rel_dollar) = text[cursor..].find('$') {
        let dollar_idx = cursor + rel_dollar;
        if dollar_idx > cursor {
            spans.push((false, &text[cursor..dollar_idx]));
        }
        if text[dollar_idx..].starts_with("$$") {
            let math_start = dollar_idx + 2;
            let rel_end = text[math_start..]
                .find("$$")
                .ok_or(LatexParseError::SyntaxError)?;
            spans.push((true, &text[math_start..math_start + rel_end]));
            cursor = math_start + rel_end + 2;
        } else {
            let math_start = dollar_idx + 1;
            let rel_end = text[math_start..]
                .find('$')
                .ok_or(LatexParseError::SyntaxError)?;
            spans.push((true, &text[math_start..math_start + rel_end]));
            cursor = math_start + rel_end + 1;
        }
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
            let sub =
                parse_math_expression_boxes(part, base_font_id, color, 1, &mut remaining_nodes)?;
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

/// Parses LaTeX string into `MathBox` AST tree.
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

#[cfg(test)]
#[path = "latex_audit_tests.rs"]
mod latex_audit_tests;

#[cfg(test)]
#[path = "latex_tests.rs"]
mod tests;
