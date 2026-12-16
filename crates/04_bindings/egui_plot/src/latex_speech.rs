use super::latex_prose::{is_snake_case_underscore, read_plain_label_script};
use super::{
    MAX_FALLBACK_CHARS, MAX_LATEX_DEPTH, MAX_LATEX_INPUT_BYTES, MAX_LAYOUT_CHARS,
    MAX_MATH_BOX_NODES, MathAccent, MathBox, parse_latex_to_box, split_prose_math_spans,
    truncate_chars,
};
use egui::{Color32, FontId};
use latex_math::{
    accent_kind_from_cmd, is_upright_function, lookup_symbol, read_command, read_group_arg,
    skip_whitespace,
};

/// Converts a mathematical or prose string containing optional TeX commands, `$...$` spans,
/// `\begin{aligned}` blocks, or `_`/`^` scripts into deterministic plain mathematical English
/// suitable for `AccessKit` labels and screen-reader live regions.
///
/// Plain text without TeX commands or math scripts (including snake-case identifiers such as
/// `prime_p` and numeric readouts such as `X = 1.2000`) is preserved cleanly without raw syntax.
#[must_use]
pub fn format_math_for_speech(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    if text.len() > MAX_LATEX_INPUT_BYTES {
        return truncate_chars(text, MAX_FALLBACK_CHARS).to_owned();
    }

    if text.contains('$')
        && let Ok(spans) = split_prose_math_spans(text)
    {
        let mut out = String::with_capacity(text.len());
        for (is_math, part) in spans {
            if part.is_empty() {
                continue;
            }
            if is_math {
                let spoken = speak_latex_fragment(part);
                push_spaced_fragment(&mut out, &spoken);
            } else {
                let spoken = speak_dollar_free_prose(part, 0);
                push_spaced_fragment(&mut out, &spoken);
            }
        }
        return normalize_speech_whitespace(&out);
    }

    if text.contains(r"\begin{") {
        let font = FontId::proportional(14.0);
        if let Ok(math_box) = parse_latex_to_box(text, &font, Color32::WHITE) {
            return math_box_to_speech(&math_box);
        }
    }

    let raw = speak_dollar_free_prose(text, 0);
    normalize_speech_whitespace(&raw)
}

/// Converts a parsed `MathBox` AST tree into deterministic plain mathematical English
/// for `WidgetInfo` and `AccessKit` labels.
#[must_use]
pub(crate) fn math_box_to_speech(math_box: &MathBox) -> String {
    let mut out = String::new();
    let mut remaining = MAX_LAYOUT_CHARS;
    append_math_box_speech(math_box, 0, &mut remaining, &mut out);
    normalize_speech_whitespace(&out)
}

fn speak_latex_fragment(fragment: &str) -> String {
    let font = FontId::proportional(14.0);
    match parse_latex_to_box(fragment, &font, Color32::WHITE) {
        Ok(math_box) => math_box_to_speech(&math_box),
        Err(_) => speak_dollar_free_prose(fragment, 0),
    }
}

fn append_speech_bounded(out: &mut String, s: &str, remaining: &mut usize) {
    if *remaining == 0 || s.is_empty() {
        return;
    }
    let truncated = truncate_chars(s, *remaining);
    let added = truncated.chars().count();
    out.push_str(truncated);
    *remaining = remaining.saturating_sub(added);
}

fn append_math_box_speech(node: &MathBox, depth: usize, remaining: &mut usize, out: &mut String) {
    if depth > MAX_LATEX_DEPTH || *remaining == 0 {
        return;
    }
    match node {
        MathBox::Text { text, .. } => {
            if text == "\n" {
                append_speech_bounded(out, "; ", remaining);
            } else {
                let spoken = verbalize_unicode_symbols(text);
                append_speech_bounded(out, &spoken, remaining);
            }
        }
        MathBox::Row(boxes) => {
            for child in boxes {
                if *remaining == 0 {
                    break;
                }
                append_math_box_speech(child, depth + 1, remaining, out);
            }
        }
        MathBox::Aligned(rows) => {
            for (r_idx, row) in rows.iter().enumerate() {
                if *remaining == 0 {
                    break;
                }
                if r_idx > 0 {
                    append_speech_bounded(out, "; ", remaining);
                }
                for (c_idx, cell) in row.iter().enumerate() {
                    if *remaining == 0 {
                        break;
                    }
                    if c_idx > 0 {
                        append_speech_bounded(out, " ", remaining);
                    }
                    append_math_box_speech(cell, depth + 1, remaining, out);
                }
            }
        }
        MathBox::Fraction {
            numerator,
            denominator,
        } => {
            append_math_box_speech(numerator, depth + 1, remaining, out);
            append_speech_bounded(out, " over ", remaining);
            append_math_box_speech(denominator, depth + 1, remaining, out);
        }
        MathBox::Sqrt(radicand) => {
            append_speech_bounded(out, "square root of ", remaining);
            append_math_box_speech(radicand, depth + 1, remaining, out);
        }
        MathBox::Script { base, sup, sub } => {
            if let Some(b) = base {
                append_math_box_speech(b, depth + 1, remaining, out);
            }
            if let Some(sb) = sub {
                let mut sub_str = String::new();
                let mut sub_rem = *remaining;
                append_math_box_speech(sb, depth + 1, &mut sub_rem, &mut sub_str);
                let trimmed = sub_str.trim();
                if !trimmed.is_empty() {
                    append_speech_bounded(out, &format!(" sub {trimmed}"), remaining);
                }
            }
            if let Some(sp) = sup {
                let mut sup_str = String::new();
                let mut sup_rem = *remaining;
                append_math_box_speech(sp, depth + 1, &mut sup_rem, &mut sup_str);
                let trimmed = sup_str.trim();
                if !trimmed.is_empty() {
                    let phrase = format_superscript_phrase(trimmed);
                    append_speech_bounded(out, &phrase, remaining);
                }
            }
        }
        MathBox::Delimited {
            open, body, close, ..
        } => {
            append_speech_bounded(out, open.glyph(), remaining);
            append_math_box_speech(body, depth + 1, remaining, out);
            append_speech_bounded(out, close.glyph(), remaining);
        }
        MathBox::Accent { base, kind, .. } => match kind {
            MathAccent::VecArrow => {
                append_speech_bounded(out, "vector ", remaining);
                append_math_box_speech(base, depth + 1, remaining, out);
            }
            MathAccent::Dot => {
                append_math_box_speech(base, depth + 1, remaining, out);
                append_speech_bounded(out, " dot", remaining);
            }
            MathAccent::Ddot => {
                append_math_box_speech(base, depth + 1, remaining, out);
                append_speech_bounded(out, " double dot", remaining);
            }
            MathAccent::Hat => {
                append_math_box_speech(base, depth + 1, remaining, out);
                append_speech_bounded(out, " hat", remaining);
            }
            MathAccent::Bar => {
                append_math_box_speech(base, depth + 1, remaining, out);
                append_speech_bounded(out, " bar", remaining);
            }
            MathAccent::Tilde => {
                append_math_box_speech(base, depth + 1, remaining, out);
                append_speech_bounded(out, " tilde", remaining);
            }
        },
    }
}

fn format_superscript_phrase(sup: &str) -> String {
    match sup {
        "2" => " squared".to_owned(),
        "3" => " cubed".to_owned(),
        "*" => " star".to_owned(),
        _ => format!(" to the power of {sup}"),
    }
}

fn speak_dollar_free_prose(text: &str, depth: usize) -> String {
    if depth > MAX_LATEX_DEPTH || text.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    let mut has_base = false;
    let mut remaining_ops = MAX_MATH_BOX_NODES;

    while cursor < text.len() && out.len() < MAX_LAYOUT_CHARS {
        let ch = text[cursor..].chars().next().unwrap_or('\0');
        let ch_len = ch.len_utf8();

        if ch == '\\'
            && remaining_ops > 0
            && let Some((spoken, bytes_consumed)) = try_speak_tex_command(text, cursor)
        {
            remaining_ops -= 1;
            push_spoken_token(&mut out, &spoken);
            cursor += bytes_consumed;
            has_base = true;
            continue;
        }

        if (ch == '_' || ch == '^')
            && has_base
            && remaining_ops > 0
            && let Some((script, consumed)) = read_plain_label_script(&text[cursor + ch_len..])
            && (ch == '^' || !is_snake_case_underscore(text, cursor, consumed))
        {
            remaining_ops -= 1;
            let inner = speak_dollar_free_prose(script, depth + 1);
            let inner_trimmed = inner.trim();
            if !inner_trimmed.is_empty() {
                if ch == '_' {
                    out.push_str(" sub ");
                    out.push_str(inner_trimmed);
                } else {
                    out.push_str(&format_superscript_phrase(inner_trimmed));
                }
            }
            cursor += ch_len + consumed;
            has_base = true;
            continue;
        }

        if let Some(word) = unicode_math_symbol_name(ch) {
            push_spoken_token(&mut out, word);
            has_base = true;
        } else {
            out.push(ch);
            has_base =
                !ch.is_whitespace() && !matches!(ch, '(' | '[' | '{' | '=' | '/' | ',' | ':');
        }
        cursor += ch_len;
    }

    out
}

fn try_speak_tex_command(text: &str, bs_idx: usize) -> Option<(String, usize)> {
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
                | "\\"
                | "newline"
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
    let raw_cmd = &text[bs_idx..bs_idx + byte_len];
    let spoken = speak_latex_fragment(raw_cmd);
    Some((spoken, byte_len))
}

fn push_spoken_token(out: &mut String, token: &str) {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return;
    }
    let needs_leading_space = out.chars().last().is_some_and(|c| {
        c.is_alphanumeric() && trimmed.chars().next().is_some_and(char::is_alphanumeric)
    });
    if needs_leading_space {
        out.push(' ');
    }
    out.push_str(trimmed);
}

fn push_spaced_fragment(out: &mut String, fragment: &str) {
    if fragment.is_empty() {
        return;
    }
    let last_alnum = out.chars().last().is_some_and(char::is_alphanumeric);
    let first_alnum = fragment.chars().next().is_some_and(char::is_alphanumeric);
    if last_alnum && first_alnum {
        out.push(' ');
    }
    out.push_str(fragment);
}

fn verbalize_unicode_symbols(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if let Some(word) = unicode_math_symbol_name(ch) {
            push_spoken_token(&mut out, word);
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out
}

fn unicode_math_symbol_name(ch: char) -> Option<&'static str> {
    match ch {
        'α' => Some("alpha"),
        'β' => Some("beta"),
        'γ' => Some("gamma"),
        'δ' => Some("delta"),
        'ε' | 'ϵ' => Some("epsilon"),
        'ζ' => Some("zeta"),
        'η' => Some("eta"),
        'θ' | 'ϑ' => Some("theta"),
        'ι' => Some("iota"),
        'κ' => Some("kappa"),
        'λ' => Some("lambda"),
        'μ' => Some("mu"),
        'ν' => Some("nu"),
        'ξ' => Some("xi"),
        'π' => Some("pi"),
        'ρ' => Some("rho"),
        'σ' | 'ς' => Some("sigma"),
        'τ' => Some("tau"),
        'υ' => Some("upsilon"),
        'φ' | 'ϕ' => Some("phi"),
        'χ' => Some("chi"),
        'ψ' => Some("psi"),
        'ω' => Some("omega"),
        'Γ' => Some("Gamma"),
        'Δ' => Some("Delta"),
        'Θ' => Some("Theta"),
        'Λ' => Some("Lambda"),
        'Ξ' => Some("Xi"),
        'Π' => Some("Pi"),
        'Σ' => Some("Sigma"),
        'Υ' => Some("Upsilon"),
        'Φ' => Some("Phi"),
        'Ψ' => Some("Psi"),
        'Ω' => Some("Omega"),
        '≤' => Some("less than or equal to"),
        '≥' => Some("greater than or equal to"),
        '≠' => Some("not equal to"),
        '≈' => Some("approximately equal to"),
        '≡' => Some("equivalent to"),
        '∈' => Some("in"),
        '∉' => Some("not in"),
        '∞' => Some("infinity"),
        '±' => Some("plus or minus"),
        '×' => Some("times"),
        '·' => Some("times"),
        '÷' => Some("divided by"),
        '→' => Some("to"),
        '←' => Some("from"),
        '↔' => Some("if and only if"),
        '⇒' => Some("implies"),
        '⇔' => Some("if and only if"),
        '∂' => Some("partial"),
        '∇' => Some("del"),
        '∑' => Some("sum"),
        '∏' => Some("product"),
        '∫' => Some("integral"),
        '√' => Some("square root of"),
        'ℝ' => Some("real numbers"),
        'ℂ' => Some("complex numbers"),
        'ℤ' => Some("integers"),
        'ℕ' => Some("natural numbers"),
        'ℚ' => Some("rational numbers"),
        '²' => Some("squared"),
        '³' => Some("cubed"),
        _ => None,
    }
}

fn normalize_speech_whitespace(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = false;
    for ch in input.chars() {
        if ch.is_whitespace() {
            if !out.is_empty() && !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            if prev_space && matches!(ch, ',' | '.' | ';' | ':' | ')' | ']') {
                out.pop();
            }
            out.push(ch);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}
