//! Conversion of [`MathBox`] trees into single-line or display `egui::text::LayoutJob`s.

use egui::epaint::text::ByteRangeExt as _;
use egui::{
    Align,
    text::{LayoutJob, TextFormat},
};
use latex_math::MathDelimiter;

use super::{MAX_LATEX_DEPTH, MAX_LAYOUT_CHARS, MathBox, accents, aligned, delims, truncate_chars};

/// Converts a [`MathBox`] tree into an `egui::text::LayoutJob`.
pub fn math_box_to_layout_job(box_node: &MathBox, job: &mut LayoutJob) {
    let existing_chars = job.text.chars().take(MAX_LAYOUT_CHARS + 1).count();
    let mut remaining_chars = MAX_LAYOUT_CHARS.saturating_sub(existing_chars);
    math_box_to_layout_job_mode(box_node, job, 0, &mut remaining_chars, false);
}

pub(super) fn append_bounded(
    job: &mut LayoutJob,
    text: &str,
    leading_space: f32,
    format: TextFormat,
    remaining_chars: &mut usize,
) {
    if *remaining_chars == 0 || text.is_empty() {
        return;
    }
    let truncated = truncate_chars(text, *remaining_chars);
    let added = truncated.chars().count();
    if added > 0 {
        job.append(truncated, leading_space, format);
        *remaining_chars = remaining_chars.saturating_sub(added);
    }
}

pub(super) fn append_job_sections(
    src: &LayoutJob,
    dst: &mut LayoutJob,
    override_valign: Option<Align>,
    remaining_chars: &mut usize,
) {
    for section in &src.sections {
        if *remaining_chars == 0 {
            break;
        }
        let txt = &src.text[section.byte_range.as_usize()];
        let mut fmt = section.format.clone();
        if let Some(valign) = override_valign {
            fmt.valign = valign;
        }
        append_bounded(dst, txt, section.leading_space, fmt, remaining_chars);
    }
}

fn append_script_job(
    script_box: &MathBox,
    job: &mut LayoutJob,
    valign: Align,
    depth: usize,
    remaining_chars: &mut usize,
    inline_fractions: bool,
) {
    if *remaining_chars == 0 {
        return;
    }
    let mut sub_budget = *remaining_chars;
    let mut script_job = LayoutJob::default();
    math_box_to_layout_job_mode(
        script_box,
        &mut script_job,
        depth,
        &mut sub_budget,
        inline_fractions,
    );
    append_job_sections(&script_job, job, Some(valign), remaining_chars);
}

fn has_balanced_outer_parens(text: &str) -> bool {
    let trimmed = text.trim();
    if !trimmed.starts_with('(') || !trimmed.ends_with(')') {
        return false;
    }
    let mut depth = 0_i32;
    let total = trimmed.chars().count();
    for (idx, ch) in trimmed.chars().enumerate() {
        if ch == '(' {
            depth += 1;
        } else if ch == ')' {
            depth -= 1;
            if depth == 0 && idx + 1 < total {
                return false;
            }
        }
    }
    depth == 0
}

fn is_compound_inline_term(node: &MathBox, rendered_text: &str) -> bool {
    if has_balanced_outer_parens(rendered_text) {
        return false;
    }
    match node {
        MathBox::Fraction { .. } => true,
        MathBox::Row(items) => {
            let non_ws: Vec<&MathBox> = items
                .iter()
                .filter(|b| !matches!(b, MathBox::Text { text, .. } if text.trim().is_empty()))
                .collect();
            if non_ws.len() == 1 {
                is_compound_inline_term(non_ws[0], rendered_text)
            } else {
                non_ws.len() > 1
            }
        }
        MathBox::Text { text, .. } => {
            let trimmed = text.trim();
            trimmed.chars().count() > 1 && trimmed.contains(['+', '-', ' ', '/', '⁄'])
        }
        MathBox::Delimited {
            open, body, close, ..
        } => {
            if *open != MathDelimiter::None && *close != MathDelimiter::None {
                false
            } else {
                is_compound_inline_term(body, rendered_text)
            }
        }
        MathBox::Sqrt(_)
        | MathBox::Script { .. }
        | MathBox::Accent { .. }
        | MathBox::Aligned(_) => false,
    }
}

fn append_inline_fraction(
    numerator: &MathBox,
    denominator: &MathBox,
    job: &mut LayoutJob,
    depth: usize,
    remaining_chars: &mut usize,
) {
    let mut sub_budget = *remaining_chars;
    let mut num_job = LayoutJob::default();
    math_box_to_layout_job_mode(numerator, &mut num_job, depth + 1, &mut sub_budget, true);
    let mut den_job = LayoutJob::default();
    math_box_to_layout_job_mode(denominator, &mut den_job, depth + 1, &mut sub_budget, true);

    let mut upright_fmt = num_job
        .sections
        .first()
        .or_else(|| den_job.sections.first())
        .map(|s| s.format.clone())
        .unwrap_or_default();
    upright_fmt.italics = false;
    upright_fmt.valign = Align::Center;

    let wrap_num = is_compound_inline_term(numerator, &num_job.text);
    let wrap_den = is_compound_inline_term(denominator, &den_job.text);
    if wrap_num {
        append_bounded(job, "(", 0.0, upright_fmt.clone(), remaining_chars);
    }
    append_job_sections(&num_job, job, None, remaining_chars);
    if wrap_num {
        append_bounded(job, ")", 0.0, upright_fmt.clone(), remaining_chars);
    }
    append_bounded(job, "⁄", 0.0, upright_fmt.clone(), remaining_chars);
    if wrap_den {
        append_bounded(job, "(", 0.0, upright_fmt.clone(), remaining_chars);
    }
    append_job_sections(&den_job, job, None, remaining_chars);
    if wrap_den {
        append_bounded(job, ")", 0.0, upright_fmt, remaining_chars);
    }
}

fn append_display_fraction(
    numerator: &MathBox,
    denominator: &MathBox,
    job: &mut LayoutJob,
    depth: usize,
    remaining_chars: &mut usize,
) {
    let mut sub_budget = *remaining_chars;
    let mut num_job = LayoutJob::default();
    math_box_to_layout_job_mode(numerator, &mut num_job, depth + 1, &mut sub_budget, false);
    let mut den_job = LayoutJob::default();
    math_box_to_layout_job_mode(denominator, &mut den_job, depth + 1, &mut sub_budget, false);

    let width_chars = num_job
        .text
        .chars()
        .count()
        .max(den_job.text.chars().count())
        .clamp(1, MAX_LAYOUT_CHARS);
    let first_fmt = num_job
        .sections
        .first()
        .or_else(|| den_job.sections.first())
        .map(|s| s.format.clone())
        .unwrap_or_default();

    append_bounded(job, &num_job.text, 0.0, first_fmt.clone(), remaining_chars);
    if *remaining_chars > 0 {
        let bar = "─".repeat(width_chars.min(*remaining_chars));
        append_bounded(
            job,
            &format!("\n{bar}\n"),
            0.0,
            first_fmt.clone(),
            remaining_chars,
        );
    }
    append_bounded(job, &den_job.text, 0.0, first_fmt, remaining_chars);
}

fn append_sqrt_job(
    radicand: &MathBox,
    job: &mut LayoutJob,
    depth: usize,
    remaining_chars: &mut usize,
    inline_fractions: bool,
) {
    let mut rad_budget = *remaining_chars;
    let mut rad_job = LayoutJob::default();
    math_box_to_layout_job_mode(
        radicand,
        &mut rad_job,
        depth + 1,
        &mut rad_budget,
        inline_fractions,
    );
    let first_fmt = rad_job
        .sections
        .first()
        .map(|s| s.format.clone())
        .unwrap_or_default();

    append_bounded(job, "√", 0.0, first_fmt.clone(), remaining_chars);
    let mut overbar_text = String::new();
    let mut count = 0;
    for c in rad_job.text.chars().filter(|&c| c != '\u{0305}') {
        if count >= *remaining_chars {
            break;
        }
        overbar_text.push(c);
        count += 1;
        if count < *remaining_chars {
            overbar_text.push('\u{0305}');
            count += 1;
        }
    }
    if !overbar_text.is_empty() {
        job.append(&overbar_text, 0.0, first_fmt);
        *remaining_chars = remaining_chars.saturating_sub(count);
    }
}

struct ScriptParts<'a> {
    base: Option<&'a MathBox>,
    sup: Option<&'a MathBox>,
    sub: Option<&'a MathBox>,
}

fn append_script_box_job(
    parts: ScriptParts<'_>,
    job: &mut LayoutJob,
    depth: usize,
    remaining_chars: &mut usize,
    inline_fractions: bool,
) {
    if let Some(b) = parts.base {
        math_box_to_layout_job_mode(b, job, depth + 1, remaining_chars, inline_fractions);
    }
    if let Some(s) = parts.sup {
        append_script_job(
            s,
            job,
            Align::Min,
            depth + 1,
            remaining_chars,
            inline_fractions,
        );
    }
    if let Some(s) = parts.sub {
        append_script_job(
            s,
            job,
            Align::Max,
            depth + 1,
            remaining_chars,
            inline_fractions,
        );
    }
}

fn append_compound_box_job(
    box_node: &MathBox,
    job: &mut LayoutJob,
    depth: usize,
    remaining_chars: &mut usize,
    inline_fractions: bool,
) {
    match box_node {
        MathBox::Script { base, sup, sub } => {
            let parts = ScriptParts {
                base: base.as_deref(),
                sup: sup.as_deref(),
                sub: sub.as_deref(),
            };
            append_script_box_job(parts, job, depth, remaining_chars, inline_fractions);
        }
        MathBox::Delimited {
            open,
            body,
            close,
            font_id,
            color,
        } => {
            let spec = delims::DelimPaintSpec {
                open: *open,
                body,
                close: *close,
                font_id,
                color: *color,
            };
            delims::delimited_to_layout_job(&spec, job, depth, remaining_chars, inline_fractions);
        }
        MathBox::Accent { base, kind, color } => {
            accents::accent_to_layout_job(
                base,
                *kind,
                *color,
                job,
                depth,
                remaining_chars,
                inline_fractions,
            );
        }
        MathBox::Aligned(rows) => {
            aligned::aligned_to_layout_job(rows, job, depth, remaining_chars, inline_fractions);
        }
        _ => {}
    }
}

pub(super) fn math_box_to_layout_job_mode(
    box_node: &MathBox,
    job: &mut LayoutJob,
    depth: usize,
    remaining_chars: &mut usize,
    inline_fractions: bool,
) {
    if depth > MAX_LATEX_DEPTH || *remaining_chars == 0 {
        return;
    }
    match box_node {
        MathBox::Text {
            text,
            font_id,
            color,
            italics,
        } => {
            let fmt = TextFormat {
                font_id: font_id.clone(),
                color: *color,
                italics: *italics,
                valign: Align::Center,
                ..Default::default()
            };
            append_bounded(job, text, 0.0, fmt, remaining_chars);
        }
        MathBox::Row(boxes) => {
            for b in boxes {
                if *remaining_chars == 0 {
                    break;
                }
                math_box_to_layout_job_mode(b, job, depth + 1, remaining_chars, inline_fractions);
            }
        }
        MathBox::Fraction {
            numerator,
            denominator,
        } if inline_fractions => {
            append_inline_fraction(numerator, denominator, job, depth, remaining_chars);
        }
        MathBox::Fraction {
            numerator,
            denominator,
        } => {
            append_display_fraction(numerator, denominator, job, depth, remaining_chars);
        }
        MathBox::Sqrt(radicand) => {
            append_sqrt_job(radicand, job, depth, remaining_chars, inline_fractions);
        }
        other => append_compound_box_job(other, job, depth, remaining_chars, inline_fractions),
    }
}
