use super::{
    LatexParseError, MAX_LATEX_DEPTH, MathBox, consume_node, parse_latex_to_box_bounded,
    symbols::{read_command, read_group_arg, skip_whitespace},
};
use egui::{Color32, FontId};

#[path = "latex_delims_paint.rs"]
mod paint;

pub(super) use paint::{
    DelimPaintSpec, accent_to_layout_job, delimited_to_layout_job, measure_accent_box,
    measure_delimited_box, paint_accent_box, paint_delimited_box,
};

/// Paired or single mathematical delimiter rendered by `MathBox::Delimited`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathDelimiter {
    /// Opening parenthesis `(`.
    ParenOpen,
    /// Closing parenthesis `)`.
    ParenClose,
    /// Opening square bracket `[`.
    BracketOpen,
    /// Closing square bracket `]`.
    BracketClose,
    /// Vertical bar `|`.
    Pipe,
    /// Double vertical norm bar `‖` (`\|`).
    DoublePipe,
    /// Opening curly brace `{`.
    BraceOpen,
    /// Closing curly brace `}`.
    BraceClose,
    /// Opening angle bracket `⟨`.
    AngleOpen,
    /// Closing angle bracket `⟩`.
    AngleClose,
    /// Opening floor bracket `⌊` (`\lfloor`).
    FloorOpen,
    /// Closing floor bracket `⌋` (`\rfloor`).
    FloorClose,
    /// Opening ceiling bracket `⌈` (`\lceil`).
    CeilOpen,
    /// Closing ceiling bracket `⌉` (`\rceil`).
    CeilClose,
    /// Null delimiter `.` (invisible boundary in `\left.` / `\right.`).
    None,
}

impl MathDelimiter {
    /// Textual glyph representation for single-line and `LayoutJob` rendering.
    #[must_use]
    pub const fn glyph(self) -> &'static str {
        match self {
            Self::ParenOpen => "(",
            Self::ParenClose => ")",
            Self::BracketOpen => "[",
            Self::BracketClose => "]",
            Self::Pipe => "|",
            Self::DoublePipe => "‖",
            Self::BraceOpen => "{",
            Self::BraceClose => "}",
            Self::AngleOpen => "⟨",
            Self::AngleClose => "⟩",
            Self::FloorOpen => "⌊",
            Self::FloorClose => "⌋",
            Self::CeilOpen => "⌈",
            Self::CeilClose => "⌉",
            Self::None => "",
        }
    }
}

/// Over-symbol accent kind rendered by `MathBox::Accent`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathAccent {
    /// Single over-dot time derivative (`\dot{x}`).
    Dot,
    /// Double over-dot second derivative (`\ddot{x}`).
    Ddot,
    /// Circumflex hat (`\hat{x}`).
    Hat,
    /// Overbar (`\bar{x}`).
    Bar,
    /// Vector arrow (`\vec{x}`).
    VecArrow,
    /// Tilde wave (`\tilde{\psi}`).
    Tilde,
}

impl MathAccent {
    const fn combining_mark(self) -> char {
        match self {
            Self::Dot => '\u{0307}',
            Self::Ddot => '\u{0308}',
            Self::Hat => '\u{0302}',
            Self::Bar => '\u{0304}',
            Self::VecArrow => '\u{20D7}',
            Self::Tilde => '\u{0303}',
        }
    }
}

pub(super) fn accent_kind_from_cmd(cmd: &str) -> Option<MathAccent> {
    match cmd {
        "dot" => Some(MathAccent::Dot),
        "ddot" => Some(MathAccent::Ddot),
        "hat" | "widehat" => Some(MathAccent::Hat),
        "bar" | "overline" => Some(MathAccent::Bar),
        "vec" => Some(MathAccent::VecArrow),
        "tilde" | "widetilde" => Some(MathAccent::Tilde),
        _ => None,
    }
}

pub(super) fn read_delimiter(
    chars: &[char],
    i: &mut usize,
) -> Result<MathDelimiter, LatexParseError> {
    skip_whitespace(chars, i);
    if *i >= chars.len() {
        return Err(LatexParseError::SyntaxError);
    }
    let c = chars[*i];
    *i += 1;
    match c {
        '(' => Ok(MathDelimiter::ParenOpen),
        ')' => Ok(MathDelimiter::ParenClose),
        '[' => Ok(MathDelimiter::BracketOpen),
        ']' => Ok(MathDelimiter::BracketClose),
        '|' => Ok(MathDelimiter::Pipe),
        '.' => Ok(MathDelimiter::None),
        '\\' => {
            let (cmd, next_i) = read_command(chars, *i)?;
            *i = next_i;
            match cmd.as_str() {
                "{" | "lbrace" => Ok(MathDelimiter::BraceOpen),
                "}" | "rbrace" => Ok(MathDelimiter::BraceClose),
                "|" | "lVert" | "rVert" | "Vert" => Ok(MathDelimiter::DoublePipe),
                "lvert" | "rvert" | "mid" | "vert" => Ok(MathDelimiter::Pipe),
                "langle" => Ok(MathDelimiter::AngleOpen),
                "rangle" => Ok(MathDelimiter::AngleClose),
                "lfloor" => Ok(MathDelimiter::FloorOpen),
                "rfloor" => Ok(MathDelimiter::FloorClose),
                "lceil" => Ok(MathDelimiter::CeilOpen),
                "rceil" => Ok(MathDelimiter::CeilClose),
                _ => Ok(MathDelimiter::None),
            }
        }
        _ => Err(LatexParseError::SyntaxError),
    }
}

fn find_matching_right(chars: &[char], start: usize) -> Option<(String, usize)> {
    let mut pos = start;
    let mut brace_depth: usize = 0;
    let mut left_depth: usize = 1;

    while pos < chars.len() {
        match chars[pos] {
            '{' => {
                brace_depth += 1;
                pos += 1;
            }
            '}' => {
                if brace_depth == 0 {
                    return None;
                }
                brace_depth -= 1;
                pos += 1;
            }
            '\\' => {
                let cmd_start = pos;
                let Ok((cmd, next_pos)) = read_command(chars, pos + 1) else {
                    return None;
                };
                if brace_depth == 0 {
                    if cmd == "left" {
                        left_depth += 1;
                    } else if cmd == "right" {
                        left_depth -= 1;
                        if left_depth == 0 {
                            let inner: String = chars[start..cmd_start].iter().collect();
                            return Some((inner, next_pos));
                        }
                    }
                }
                pos = next_pos;
            }
            _ => pos += 1,
        }
    }
    None
}

pub(super) struct LatexParseCtx<'a> {
    pub chars: &'a [char],
    pub base_font_id: &'a FontId,
    pub color: Color32,
    pub depth: usize,
}

pub(super) fn process_left_command(
    ctx: &LatexParseCtx<'_>,
    i: &mut usize,
    remaining_nodes: &mut usize,
    boxes: &mut Vec<MathBox>,
) -> Result<(), LatexParseError> {
    let open = read_delimiter(ctx.chars, i)?;
    if let Some((body_str, after_right)) = find_matching_right(ctx.chars, *i) {
        let mut next_pos = after_right;
        let close = read_delimiter(ctx.chars, &mut next_pos).unwrap_or(MathDelimiter::None);
        *i = next_pos;
        let body_box = parse_latex_to_box_bounded(
            &body_str,
            ctx.base_font_id,
            ctx.color,
            ctx.depth + 1,
            remaining_nodes,
        )?;
        consume_node(remaining_nodes)?;
        boxes.push(MathBox::Delimited {
            open,
            body: Box::new(body_box),
            close,
            font_id: ctx.base_font_id.clone(),
            color: ctx.color,
        });
    } else if !open.glyph().is_empty() {
        consume_node(remaining_nodes)?;
        boxes.push(MathBox::Text {
            text: open.glyph().to_string(),
            font_id: ctx.base_font_id.clone(),
            color: ctx.color,
            italics: false,
        });
    }
    Ok(())
}

pub(super) fn process_stray_right_command(
    ctx: &LatexParseCtx<'_>,
    i: &mut usize,
    remaining_nodes: &mut usize,
    boxes: &mut Vec<MathBox>,
) -> Result<(), LatexParseError> {
    if let Ok(close) = read_delimiter(ctx.chars, i)
        && !close.glyph().is_empty()
    {
        consume_node(remaining_nodes)?;
        boxes.push(MathBox::Text {
            text: close.glyph().to_string(),
            font_id: ctx.base_font_id.clone(),
            color: ctx.color,
            italics: false,
        });
    }
    Ok(())
}

pub(super) fn process_accent_command(
    kind: MathAccent,
    ctx: &LatexParseCtx<'_>,
    i: &mut usize,
    remaining_nodes: &mut usize,
    boxes: &mut Vec<MathBox>,
) -> Result<(), LatexParseError> {
    skip_whitespace(ctx.chars, i);
    if *i >= ctx.chars.len() {
        return Err(LatexParseError::SyntaxError);
    }
    let arg = if ctx.chars[*i] == '{' {
        let (group, next_i) = read_group_arg(ctx.chars, *i + 1)?;
        *i = next_i;
        group
    } else if ctx.chars[*i] == '\\' {
        let (cmd, next_i) = read_command(ctx.chars, *i + 1)?;
        *i = next_i;
        format!("\\{cmd}")
    } else {
        let ch = ctx.chars[*i];
        *i += 1;
        ch.to_string()
    };
    let base_box = parse_latex_to_box_bounded(
        &arg,
        ctx.base_font_id,
        ctx.color,
        ctx.depth + 1,
        remaining_nodes,
    )?;
    consume_node(remaining_nodes)?;
    boxes.push(MathBox::Accent {
        base: Box::new(base_box),
        kind,
        color: ctx.color,
    });
    Ok(())
}

pub(super) fn map_blackboard_bold(input: &str) -> String {
    input
        .chars()
        .map(|c| match c {
            'R' => 'ℝ',
            'Z' => 'ℤ',
            'N' => 'ℕ',
            'Q' => 'ℚ',
            'C' => 'ℂ',
            'E' => '𝔼',
            'P' => 'ℙ',
            'F' => '𝔽',
            'H' => 'ℍ',
            '1' => '𝟙',
            other => other,
        })
        .collect()
}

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
        MathBox::Text { .. } => false,
    }
}

fn plain_delim_token(b: &MathBox) -> Option<(MathDelimiter, &FontId, Color32)> {
    if let MathBox::Text {
        text,
        font_id,
        color,
        italics: false,
    } = b
    {
        match text.as_str() {
            "(" => Some((MathDelimiter::ParenOpen, font_id, *color)),
            ")" => Some((MathDelimiter::ParenClose, font_id, *color)),
            "[" => Some((MathDelimiter::BracketOpen, font_id, *color)),
            "]" => Some((MathDelimiter::BracketClose, font_id, *color)),
            _ => None,
        }
    } else {
        None
    }
}

fn find_matching_plain_close(
    boxes: &[MathBox],
    start: usize,
    open: MathDelimiter,
) -> Option<usize> {
    let target_close = match open {
        MathDelimiter::ParenOpen => MathDelimiter::ParenClose,
        MathDelimiter::BracketOpen => MathDelimiter::BracketClose,
        _ => return None,
    };
    let mut depth = 1usize;
    for (offset, item) in boxes[start..].iter().enumerate() {
        if let Some((d, _, _)) = plain_delim_token(item) {
            if d == open {
                depth += 1;
            } else if d == target_close {
                depth -= 1;
                if depth == 0 {
                    return Some(start + offset);
                }
            }
        }
    }
    None
}

/// Upgrades matched plain `(...)` or `[...]` sequences into `MathBox::Delimited`
/// whenever their interior contains a stacked fraction or radical.
pub(super) fn upgrade_tall_plain_delimiters(boxes: Vec<MathBox>) -> Vec<MathBox> {
    if boxes.len() < 3 {
        return boxes;
    }
    let mut out = Vec::with_capacity(boxes.len());
    let mut idx = 0;
    while idx < boxes.len() {
        if let Some((open, font_id, color)) = plain_delim_token(&boxes[idx])
            && matches!(open, MathDelimiter::ParenOpen | MathDelimiter::BracketOpen)
            && let Some(close_idx) = find_matching_plain_close(&boxes, idx + 1, open)
            && boxes[idx + 1..close_idx]
                .iter()
                .any(|b| contains_tall_math(b, 0))
        {
            let close = plain_delim_token(&boxes[close_idx])
                .map_or(MathDelimiter::ParenClose, |(d, _, _)| d);
            let font_clone = font_id.clone();
            let inner_vec = upgrade_tall_plain_delimiters(boxes[idx + 1..close_idx].to_vec());
            let body = if inner_vec.len() == 1 {
                inner_vec.into_iter().next().unwrap()
            } else {
                MathBox::Row(inner_vec)
            };
            out.push(MathBox::Delimited {
                open,
                body: Box::new(body),
                close,
                font_id: font_clone,
                color,
            });
            idx = close_idx + 1;
            continue;
        }
        out.push(boxes[idx].clone());
        idx += 1;
    }
    out
}
