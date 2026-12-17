use super::{
    MAX_FALLBACK_CHARS, MAX_LATEX_DEPTH, MAX_LATEX_INPUT_BYTES, MAX_LAYOUT_CHARS,
    MAX_MATH_BOX_NODES, append_upright_fallback,
    job::{append_bounded, append_job_sections, math_box_to_layout_job_mode},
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

pub(super) fn read_inline_tex_command_bytes(
    text: &str,
    bs_idx: usize,
    extra_cmds: &[&str],
) -> Option<usize> {
    let chars: Vec<char> = text[bs_idx..].chars().collect();
    if chars.len() < 2 || chars[0] != '\\' {
        return None;
    }
    let (cmd, mut next_i) = read_command(&chars, 1).ok()?;
    let recognized = lookup_symbol(&cmd).is_some()
        || is_upright_function(&cmd)
        || accent_kind_from_cmd(&cmd).is_some()
        || extra_cmds.contains(&cmd.as_str())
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
        );
    if !recognized {
        return None;
    }

    let arg_count = match cmd.as_str() {
        "frac" | "dfrac" | "tfrac" => 2,
        "sqrt" | "text" | "mathrm" | "mathbf" | "operatorname" | "mathcal" | "mathbb" | "pmod"
        | "dot" | "ddot" | "hat" | "widehat" | "bar" | "overline" | "vec" | "tilde"
        | "widetilde" => 1,
        _ => 0,
    };
    advance_command_args(&chars, &cmd, arg_count, &mut next_i);
    let byte_len: usize = chars[..next_i].iter().map(|c| c.len_utf8()).sum();
    Some(byte_len)
}

fn advance_command_args(chars: &[char], cmd: &str, arg_count: usize, next_i: &mut usize) {
    for _ in 0..arg_count {
        let mut probe = *next_i;
        skip_whitespace(chars, &mut probe);
        if probe < chars.len()
            && chars[probe] == '{'
            && let Ok((_, after)) = read_group_arg(chars, probe + 1)
        {
            *next_i = after;
        }
    }
    if cmd == "not" {
        let mut probe = *next_i;
        skip_whitespace(chars, &mut probe);
        if probe < chars.len() && chars[probe] == '\\' {
            if let Ok((_, after)) = read_command(chars, probe + 1) {
                *next_i = after;
            }
        } else if probe < chars.len() {
            *next_i = probe + 1;
        }
    }
}

struct ProseLayoutCtx<'a> {
    font_id: &'a FontId,
    color: Color32,
    valign: Align,
    respect_snake_case: bool,
    depth: usize,
}

/// Formats dollar-free prose or plot labels into a single-line `LayoutJob`.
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
    let ctx = ProseLayoutCtx {
        font_id: &font_id,
        color,
        valign: Align::Center,
        respect_snake_case,
        depth: 0,
    };
    layout_prose_segment(
        text,
        &ctx,
        &mut remaining_chars,
        &mut remaining_nodes,
        &mut job,
    );
    job
}

fn append_inline_tex_cmd(
    cmd_str: &str,
    ctx: &ProseLayoutCtx<'_>,
    base_fmt: &TextFormat,
    remaining_chars: &mut usize,
    remaining_nodes: &mut usize,
    job: &mut LayoutJob,
) {
    if let Ok(math_box) = parse_latex_to_box_bounded(
        cmd_str,
        ctx.font_id,
        ctx.color,
        ctx.depth + 1,
        remaining_nodes,
    ) {
        let mut sub_job = LayoutJob::default();
        let mut sub_budget = *remaining_chars;
        math_box_to_layout_job_mode(
            &math_box,
            &mut sub_job,
            ctx.depth + 1,
            &mut sub_budget,
            true,
        );
        let override_valign = (ctx.valign != Align::Center).then_some(ctx.valign);
        append_job_sections(&sub_job, job, override_valign, remaining_chars);
    } else {
        append_bounded(job, cmd_str, 0.0, base_fmt.clone(), remaining_chars);
    }
}

fn append_prose_script(
    script: &str,
    script_font_id: &FontId,
    ctx: &ProseLayoutCtx<'_>,
    script_valign: Align,
    remaining_chars: &mut usize,
    remaining_nodes: &mut usize,
    job: &mut LayoutJob,
) {
    if ctx.depth < MAX_LATEX_DEPTH
        && (script.contains('_') || script.contains('^') || script.contains('\\'))
    {
        let child_ctx = ProseLayoutCtx {
            font_id: script_font_id,
            color: ctx.color,
            valign: script_valign,
            respect_snake_case: false,
            depth: ctx.depth + 1,
        };
        layout_prose_segment(script, &child_ctx, remaining_chars, remaining_nodes, job);
    } else {
        let script_fmt = TextFormat {
            font_id: script_font_id.clone(),
            color: ctx.color,
            valign: script_valign,
            ..Default::default()
        };
        append_bounded(job, script, 0.0, script_fmt, remaining_chars);
    }
}

struct ProseCursorState<'a> {
    plain_start: usize,
    cursor: usize,
    has_base: bool,
    remaining_chars: &'a mut usize,
    remaining_nodes: &'a mut usize,
}

fn try_consume_prose_special(
    text: &str,
    ch: char,
    ctx: &ProseLayoutCtx<'_>,
    base_fmt: &TextFormat,
    script_font_id: &FontId,
    st: &mut ProseCursorState<'_>,
    job: &mut LayoutJob,
) -> bool {
    if ch == '\\'
        && *st.remaining_nodes > 0
        && let Some(cmd_bytes) = read_inline_tex_command_bytes(text, st.cursor, &["begin", "end"])
    {
        append_bounded(
            job,
            &text[st.plain_start..st.cursor],
            0.0,
            base_fmt.clone(),
            st.remaining_chars,
        );
        append_inline_tex_cmd(
            &text[st.cursor..st.cursor + cmd_bytes],
            ctx,
            base_fmt,
            st.remaining_chars,
            st.remaining_nodes,
            job,
        );
        st.cursor += cmd_bytes;
        st.plain_start = st.cursor;
        st.has_base = true;
        return true;
    }
    let ch_len = ch.len_utf8();
    if (ch == '_' || ch == '^')
        && st.has_base
        && *st.remaining_nodes > 0
        && let Some((script, consumed)) = read_plain_label_script(&text[st.cursor + ch_len..])
        && (ch == '^'
            || !ctx.respect_snake_case
            || !is_snake_case_underscore(text, st.cursor, consumed))
    {
        append_bounded(
            job,
            &text[st.plain_start..st.cursor],
            0.0,
            base_fmt.clone(),
            st.remaining_chars,
        );
        *st.remaining_nodes = st.remaining_nodes.saturating_sub(1);
        let script_valign = if ch == '_' { Align::Max } else { Align::Min };
        append_prose_script(
            script,
            script_font_id,
            ctx,
            script_valign,
            st.remaining_chars,
            st.remaining_nodes,
            job,
        );
        st.cursor += ch_len + consumed;
        st.plain_start = st.cursor;
        st.has_base = true;
        return true;
    }
    false
}

fn layout_prose_segment(
    text: &str,
    ctx: &ProseLayoutCtx<'_>,
    remaining_chars: &mut usize,
    remaining_nodes: &mut usize,
    job: &mut LayoutJob,
) {
    if ctx.depth > MAX_LATEX_DEPTH || *remaining_chars == 0 || text.is_empty() {
        return;
    }
    let base_fmt = TextFormat {
        font_id: ctx.font_id.clone(),
        color: ctx.color,
        valign: ctx.valign,
        ..Default::default()
    };
    let script_font_id = FontId::new(
        (ctx.font_id.size * 0.75).max(8.0),
        ctx.font_id.family.clone(),
    );
    let mut st = ProseCursorState {
        plain_start: 0,
        cursor: 0,
        has_base: false,
        remaining_chars,
        remaining_nodes,
    };

    while st.cursor < text.len() && *st.remaining_chars > 0 {
        let ch = text[st.cursor..].chars().next().unwrap_or('\0');
        if try_consume_prose_special(text, ch, ctx, &base_fmt, &script_font_id, &mut st, job) {
            continue;
        }
        st.has_base = !ch.is_whitespace() && !matches!(ch, '(' | '[' | '{' | '=' | '/' | ',' | ':');
        st.cursor += ch.len_utf8();
    }
    append_bounded(
        job,
        &text[st.plain_start..],
        0.0,
        base_fmt,
        st.remaining_chars,
    );
}
