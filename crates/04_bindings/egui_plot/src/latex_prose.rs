use super::{
    MAX_FALLBACK_CHARS, MAX_LATEX_DEPTH, MAX_LATEX_INPUT_BYTES, MAX_LAYOUT_CHARS,
    MAX_MATH_BOX_NODES, append_bounded, append_upright_fallback, math_box_to_layout_job_mode,
    parse_latex_to_box_bounded,
};
use egui::{
    Align, Color32, FontId,
    text::{LayoutJob, TextFormat},
};
use latex_math::{
    accent_kind_from_cmd, is_upright_function, lookup_symbol, read_command, read_group_arg,
    skip_whitespace,
};

/// Reads a plain-label or prose script argument immediately following `_` or `^`.
///
/// Supports:
/// - Braced groups `{...}` (balanced up to `MAX_LATEX_DEPTH`, single-line).
/// - Parenthesized groups `(...)` (balanced up to `MAX_LATEX_DEPTH`, single-line), e.g. `D^(3+alpha)`.
/// - Optional leading `+`/`-` followed by alphanumeric tokens and comma-separated alphanumeric
///   subscripts such as `p_A,0` or `f_m,n` (without consuming a comma followed by whitespace).
/// - Single trailing symbol scripts `+`, `-`, `*`, `′`.
pub(super) fn read_plain_label_script(rest: &str) -> Option<(&str, usize)> {
    let first = rest.chars().next()?;
    if first == '{' {
        return read_balanced_delim_script(rest, '{', '}');
    }
    if first == '(' {
        return read_balanced_delim_script(rest, '(', ')');
    }
    let sign_len = if matches!(first, '+' | '-') {
        first.len_utf8()
    } else {
        0
    };
    let mut end = sign_len
        + rest[sign_len..]
            .chars()
            .take_while(|c| c.is_alphanumeric())
            .map(char::len_utf8)
            .sum::<usize>();
    if end > sign_len {
        while rest[end..].starts_with(',') {
            let after_comma = &rest[end + 1..];
            let next_alnum: usize = after_comma
                .chars()
                .take_while(|c| c.is_alphanumeric())
                .map(char::len_utf8)
                .sum();
            if next_alnum == 0 {
                break;
            }
            end += 1 + next_alnum;
        }
        return Some((&rest[..end], end));
    }
    if matches!(first, '+' | '-' | '*' | '′') {
        let len = first.len_utf8();
        return Some((&rest[..len], len));
    }
    None
}

fn read_balanced_delim_script(rest: &str, open: char, close: char) -> Option<(&str, usize)> {
    let mut depth = 0_usize;
    for (idx, ch) in rest.char_indices() {
        if ch == '\n' {
            return None;
        }
        if ch == open {
            depth += 1;
            if depth > MAX_LATEX_DEPTH {
                return None;
            }
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                let inner = &rest[open.len_utf8()..idx];
                return (!inner.is_empty()).then_some((inner, idx + close.len_utf8()));
            }
        }
    }
    None
}

/// Returns `true` when an unbraced `_` at `underscore_idx` belongs to a snake-case identifier
/// (such as `prime_p`, `expected_growth_rate`, `g_na_bar`, or `p_a_base`) rather than a math subscript.
pub(super) fn is_snake_case_underscore(text: &str, underscore_idx: usize, consumed: usize) -> bool {
    let after_idx = underscore_idx + 1;
    let rest = &text[after_idx..];
    // Explicit TeX braces `_{...}` are always math subscripts.
    if rest.starts_with('{') {
        return false;
    }

    // Count contiguous ASCII alphabetic/numeric identifier characters immediately before `_`.
    let before = &text[..underscore_idx];
    let mut ascii_word_len = 0_usize;
    let mut has_lowercase = false;
    let mut prev_has_underscore = false;
    for ch in before.chars().rev() {
        if ch.is_ascii_alphanumeric() {
            ascii_word_len += 1;
            if ch.is_ascii_lowercase() {
                has_lowercase = true;
            }
        } else {
            prev_has_underscore = ch == '_';
            break;
        }
    }
    // Multi-character lowercase ASCII identifier prefix (e.g. `prime_p`, `step_size`) or
    // continuation of an earlier snake-case segment (e.g. `g_na_bar`) stays upright.
    if (ascii_word_len >= 2 && has_lowercase) || prev_has_underscore {
        return true;
    }

    // Three-part snake_case starting with a single letter (e.g. `g_na_bar`, `p_a_base`):
    // if the subscript token is immediately followed by `_` + ASCII alphanumeric, keep upright.
    let after_script = &rest[consumed..];
    if let Some(tail) = after_script.strip_prefix('_')
        && tail
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphanumeric())
    {
        return true;
    }

    false
}

/// Checks whether a backslash command at `text[bs_idx..]` is a recognized inline TeX command
/// and returns `(command_slice_len, formatted_box)` when it should be rendered as math.
fn try_read_inline_tex_command(text: &str, bs_idx: usize) -> Option<usize> {
    let chars: Vec<char> = text[bs_idx..].chars().collect();
    if chars.len() < 2 || chars[0] != '\\' {
        return None;
    }
    let (cmd, mut next_i) = read_command(&chars, 1).ok()?;
    let recognized = lookup_symbol(&cmd).is_some()
        || is_upright_function(&cmd)
        || accent_kind_from_cmd(&cmd).is_some()
        || matches!(
            cmd.as_str(),
            "frac"
                | "dfrac"
                | "tfrac"
                | "text"
                | "mathrm"
                | "mathbf"
                | "operatorname"
                | "mathcal"
                | "mathbb"
                | "left"
                | "right"
                | "pmod"
                | "not"
                | "quad"
                | "qquad"
                | ","
                | ":"
                | ";"
                | "!"
                | "begin"
                | "end"
        );
    if !recognized {
        return None;
    }

    // Include command arguments so `\frac{a}{b}`, `\sqrt{x}`, `\mathbb{R}`, `\dot{x}` are parsed whole.
    let arg_count = match cmd.as_str() {
        "frac" | "dfrac" | "tfrac" => 2,
        "sqrt" | "text" | "mathrm" | "mathbf" | "operatorname" | "mathcal" | "mathbb" | "pmod"
        | "dot" | "ddot" | "hat" | "widehat" | "bar" | "overline" | "vec" | "tilde"
        | "widetilde" => 1,
        _ => 0,
    };
    for _ in 0..arg_count {
        let mut probe = next_i;
        skip_whitespace(&chars, &mut probe);
        if probe < chars.len()
            && chars[probe] == '{'
            && let Ok((_, after)) = read_group_arg(&chars, probe + 1)
        {
            next_i = after;
        }
    }
    if cmd == "not" {
        let mut probe = next_i;
        skip_whitespace(&chars, &mut probe);
        if probe < chars.len() && chars[probe] == '\\' {
            if let Ok((_, after)) = read_command(&chars, probe + 1) {
                next_i = after;
            }
        } else if probe < chars.len() {
            next_i = probe + 1;
        }
    }

    let byte_len: usize = chars[..next_i].iter().map(|c| c.len_utf8()).sum();
    Some(byte_len)
}

/// Formats dollar-free prose or plot labels into a single-line `LayoutJob`.
///
/// Keeps plain English words and snake-case identifiers (`prime_p`, `g_na_bar`) upright while
/// formatting recognized TeX commands (`\Delta`, `\tau`, `\frac{a}{b}`, `\le`) and math scripts
/// (`N_{t+1}`, `2^{F_{n+1}}`, `D^(3+alpha)`, `p_A,0`, `b_eq`, `β_OAR`, `[0, 6]^4`).
pub(super) fn layout_prose_without_dollars(
    text: &str,
    font_id: FontId,
    color: Color32,
    respect_snake_case: bool,
) -> LayoutJob {
    let mut job = LayoutJob::default();
    if text.is_empty() {
        return job;
    }
    if text.len() > MAX_LATEX_INPUT_BYTES {
        append_upright_fallback(&mut job, text, font_id, color, MAX_FALLBACK_CHARS);
        return job;
    }
    let mut remaining_chars = MAX_LAYOUT_CHARS;
    let mut remaining_nodes = MAX_MATH_BOX_NODES;
    layout_prose_segment(
        text,
        &font_id,
        color,
        Align::Center,
        respect_snake_case,
        0,
        &mut remaining_chars,
        &mut remaining_nodes,
        &mut job,
    );
    job
}

#[allow(clippy::too_many_arguments)]
fn layout_prose_segment(
    text: &str,
    font_id: &FontId,
    color: Color32,
    valign: Align,
    respect_snake_case: bool,
    depth: usize,
    remaining_chars: &mut usize,
    remaining_nodes: &mut usize,
    job: &mut LayoutJob,
) {
    if depth > MAX_LATEX_DEPTH || *remaining_chars == 0 || text.is_empty() {
        return;
    }
    let base_fmt = TextFormat {
        font_id: font_id.clone(),
        color,
        valign,
        ..Default::default()
    };
    let script_font_id = FontId::new((font_id.size * 0.75).max(8.0), font_id.family.clone());

    let mut plain_start = 0_usize;
    let mut cursor = 0_usize;
    let mut has_base = false;

    while cursor < text.len() && *remaining_chars > 0 {
        let ch = text[cursor..].chars().next().unwrap_or('\0');
        let ch_len = ch.len_utf8();

        if ch == '\\'
            && *remaining_nodes > 0
            && let Some(cmd_bytes) = try_read_inline_tex_command(text, cursor)
        {
            append_bounded(
                job,
                &text[plain_start..cursor],
                0.0,
                base_fmt.clone(),
                remaining_chars,
            );
            let cmd_str = &text[cursor..cursor + cmd_bytes];
            if let Ok(math_box) =
                parse_latex_to_box_bounded(cmd_str, font_id, color, depth + 1, remaining_nodes)
            {
                let mut sub_job = LayoutJob::default();
                let mut sub_budget = *remaining_chars;
                math_box_to_layout_job_mode(
                    &math_box,
                    &mut sub_job,
                    depth + 1,
                    &mut sub_budget,
                    true,
                );
                let override_valign = (valign != Align::Center).then_some(valign);
                super::append_job_sections(&sub_job, job, override_valign, remaining_chars);
            } else {
                append_bounded(job, cmd_str, 0.0, base_fmt.clone(), remaining_chars);
            }
            cursor += cmd_bytes;
            plain_start = cursor;
            has_base = true;
            continue;
        }

        if (ch == '_' || ch == '^')
            && has_base
            && *remaining_nodes > 0
            && let Some((script, consumed)) = read_plain_label_script(&text[cursor + ch_len..])
            && (ch == '^'
                || !respect_snake_case
                || !is_snake_case_underscore(text, cursor, consumed))
        {
            append_bounded(
                job,
                &text[plain_start..cursor],
                0.0,
                base_fmt.clone(),
                remaining_chars,
            );
            *remaining_nodes = remaining_nodes.saturating_sub(1);
            let script_valign = if ch == '_' { Align::Max } else { Align::Min };
            if depth < MAX_LATEX_DEPTH
                && (script.contains('_') || script.contains('^') || script.contains('\\'))
            {
                layout_prose_segment(
                    script,
                    &script_font_id,
                    color,
                    script_valign,
                    false,
                    depth + 1,
                    remaining_chars,
                    remaining_nodes,
                    job,
                );
            } else {
                let script_fmt = TextFormat {
                    font_id: script_font_id.clone(),
                    color,
                    valign: script_valign,
                    ..Default::default()
                };
                append_bounded(job, script, 0.0, script_fmt, remaining_chars);
            }
            cursor += ch_len + consumed;
            plain_start = cursor;
            has_base = true;
            continue;
        }

        has_base = !ch.is_whitespace() && !matches!(ch, '(' | '[' | '{' | '=' | '/' | ',' | ':');
        cursor += ch_len;
    }

    append_bounded(job, &text[plain_start..], 0.0, base_fmt, remaining_chars);
}
