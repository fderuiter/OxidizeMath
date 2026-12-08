//! Recursive LaTeX expression and command parser for [`crate::latex`].

use egui::{Color32, FontId};

use super::{
    LatexParseError, MAX_LATEX_DEPTH, MAX_LATEX_INPUT_BYTES, MathBox, consume_node, latex_delims,
    parse_cmds::{process_frac_command, process_not_command, process_pmod_command},
    symbols::{
        is_upright_operator_name, map_latex_symbol, read_command, read_group_arg, read_script_arg,
        skip_whitespace,
    },
};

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

    if text.contains('$') {
        let parts: Vec<&str> = text.split('$').collect();
        if parts.len() % 2 == 1 {
            let mut boxes = Vec::new();
            for (idx, part) in parts.iter().enumerate() {
                if part.is_empty() {
                    continue;
                }
                if idx % 2 == 1 {
                    let sub_boxes = parse_math_expression_boxes(
                        part,
                        base_font_id,
                        color,
                        depth + 1,
                        remaining_nodes,
                    )?;
                    boxes.extend(sub_boxes);
                } else {
                    consume_node(remaining_nodes)?;
                    boxes.push(MathBox::Text {
                        text: (*part).to_string(),
                        font_id: base_font_id.clone(),
                        color,
                        italics: false,
                    });
                }
            }
            return simplify_boxes(boxes, remaining_nodes);
        }
    }

    let boxes = parse_math_expression_boxes(text, base_font_id, color, depth, remaining_nodes)?;
    simplify_boxes(boxes, remaining_nodes)
}

pub(super) fn simplify_boxes(
    boxes: Vec<MathBox>,
    remaining_nodes: &mut usize,
) -> Result<MathBox, LatexParseError> {
    if boxes.len() == 1 {
        Ok(boxes.into_iter().next().unwrap())
    } else {
        consume_node(remaining_nodes)?;
        Ok(MathBox::Row(boxes))
    }
}

fn attach_script_box(
    boxes: &mut Vec<MathBox>,
    script_box: MathBox,
    is_sup: bool,
    remaining_nodes: &mut usize,
) -> Result<(), LatexParseError> {
    let prev_box = boxes.pop();
    let (sup_val, sub_val) = if is_sup {
        (Some(Box::new(script_box)), None)
    } else {
        (None, Some(Box::new(script_box)))
    };
    match prev_box {
        Some(MathBox::Script { base, sup, sub }) => {
            boxes.push(MathBox::Script {
                base,
                sup: if is_sup { sup_val } else { sup },
                sub: if !is_sup { sub_val } else { sub },
            });
        }
        Some(b) => {
            consume_node(remaining_nodes)?;
            boxes.push(MathBox::Script {
                base: Some(Box::new(b)),
                sup: sup_val,
                sub: sub_val,
            });
        }
        None => {
            consume_node(remaining_nodes)?;
            boxes.push(MathBox::Script {
                base: None,
                sup: sup_val,
                sub: sub_val,
            });
        }
    }
    Ok(())
}

fn consume_ascii_word(
    chars: &[char],
    i: &mut usize,
    base_font_id: &FontId,
    color: Color32,
    remaining_nodes: &mut usize,
    boxes: &mut Vec<MathBox>,
) -> Result<(), LatexParseError> {
    let start = *i;
    while *i < chars.len() && chars[*i].is_ascii_alphabetic() {
        *i += 1;
    }
    let word: String = chars[start..*i].iter().collect();
    let is_single = word.len() == 1;
    push_text_box(boxes, word, base_font_id, color, is_single, remaining_nodes)
}

pub(super) fn parse_math_expression_boxes(
    expr: &str,
    base_font_id: &FontId,
    color: Color32,
    depth: usize,
    remaining_nodes: &mut usize,
) -> Result<Vec<MathBox>, LatexParseError> {
    if depth > MAX_LATEX_DEPTH {
        return Err(LatexParseError::DepthLimitExceeded);
    }
    let chars: Vec<char> = expr.chars().collect();
    let (mut i, len) = (0, chars.len());
    let mut boxes = Vec::new();
    let script_font_id = FontId::new(
        (base_font_id.size * 0.75).max(8.0),
        base_font_id.family.clone(),
    );

    while i < len {
        let c = chars[i];
        if c == '^' || c == '_' {
            let (script_str, next_i) = read_script_arg(&chars, i + 1)?;
            i = next_i;
            let sbox = parse_latex_to_box_bounded(
                &script_str,
                &script_font_id,
                color,
                depth + 1,
                remaining_nodes,
            )?;
            attach_script_box(&mut boxes, sbox, c == '^', remaining_nodes)?;
        } else if c == '\\' {
            let (cmd, next_i) = read_command(&chars, i + 1)?;
            i = next_i;
            process_command_box(
                &cmd,
                &chars,
                &mut i,
                base_font_id,
                color,
                depth,
                remaining_nodes,
                &mut boxes,
            )?;
        } else if c == '{' {
            let (group_str, next_i) = read_group_arg(&chars, i + 1)?;
            i = next_i;
            boxes.push(parse_latex_to_box_bounded(
                &group_str,
                base_font_id,
                color,
                depth + 1,
                remaining_nodes,
            )?);
        } else if c == '}' {
            return Err(LatexParseError::SyntaxError);
        } else if c.is_ascii_alphabetic() {
            consume_ascii_word(
                &chars,
                &mut i,
                base_font_id,
                color,
                remaining_nodes,
                &mut boxes,
            )?;
        } else {
            push_text_box(
                &mut boxes,
                c.to_string(),
                base_font_id,
                color,
                false,
                remaining_nodes,
            )?;
            i += 1;
        }
    }
    Ok(latex_delims::upgrade_tall_plain_delimiters(boxes))
}

pub(super) fn push_text_box(
    boxes: &mut Vec<MathBox>,
    text: String,
    font_id: &FontId,
    color: Color32,
    italics: bool,
    remaining_nodes: &mut usize,
) -> Result<(), LatexParseError> {
    consume_node(remaining_nodes)?;
    boxes.push(MathBox::Text {
        text,
        font_id: font_id.clone(),
        color,
        italics,
    });
    Ok(())
}

fn process_spacing_or_fallback_command(
    cmd: &str,
    base_font_id: &FontId,
    color: Color32,
    remaining_nodes: &mut usize,
    boxes: &mut Vec<MathBox>,
) -> Result<(), LatexParseError> {
    let literal = match cmd {
        "quad" => Some("  "),
        "qquad" => Some("    "),
        "," | ":" | ";" | " " => Some(" "),
        "\\" | "newline" => Some("\n"),
        "!" | "big" | "Big" | "bigg" | "Bigg" | "bigl" | "bigr" | "Bigl" | "Bigr" | "biggl"
        | "biggr" | "Biggl" | "Biggr" => return Ok(()),
        _ => None,
    };
    let text = if let Some(s) = literal {
        s.to_string()
    } else if !cmd.is_empty() && cmd.chars().all(|c| c.is_ascii_alphabetic()) {
        format!("\\{cmd}")
    } else {
        cmd.to_string()
    };
    push_text_box(boxes, text, base_font_id, color, false, remaining_nodes)
}

#[allow(clippy::too_many_arguments)]
fn process_command_box(
    cmd: &str,
    chars: &[char],
    i: &mut usize,
    base_font_id: &FontId,
    color: Color32,
    depth: usize,
    remaining_nodes: &mut usize,
    boxes: &mut Vec<MathBox>,
) -> Result<(), LatexParseError> {
    if let Some(sym) = map_latex_symbol(cmd) {
        return process_symbol_or_sqrt(
            cmd,
            sym,
            chars,
            i,
            base_font_id,
            color,
            depth,
            remaining_nodes,
            boxes,
        );
    }
    let parse_ctx = latex_delims::LatexParseCtx {
        chars,
        base_font_id,
        color,
        depth,
    };
    if let Some(kind) = latex_delims::accent_kind_from_cmd(cmd) {
        return latex_delims::process_accent_command(kind, &parse_ctx, i, remaining_nodes, boxes);
    }
    if is_upright_operator_name(cmd) {
        return push_text_box(
            boxes,
            cmd.to_string(),
            base_font_id,
            color,
            false,
            remaining_nodes,
        );
    }
    match cmd {
        "text" | "mathrm" | "mathbf" | "operatorname" | "mathcal" => {
            process_text_command(cmd, chars, i, base_font_id, color, remaining_nodes, boxes)
        }
        "mathbb" => process_mathbb_command(chars, i, base_font_id, color, remaining_nodes, boxes),
        "left" => latex_delims::process_left_command(&parse_ctx, i, remaining_nodes, boxes),
        "right" => latex_delims::process_stray_right_command(&parse_ctx, i, remaining_nodes, boxes),
        "frac" | "dfrac" | "tfrac" => {
            process_frac_command(chars, i, base_font_id, color, depth, remaining_nodes, boxes)
        }
        "pmod" => {
            process_pmod_command(chars, i, base_font_id, color, depth, remaining_nodes, boxes)
        }
        "not" => process_not_command(chars, i, base_font_id, color, remaining_nodes, boxes),
        _ => process_spacing_or_fallback_command(cmd, base_font_id, color, remaining_nodes, boxes),
    }
}

#[allow(clippy::too_many_arguments)]
fn process_symbol_or_sqrt(
    cmd: &str,
    sym: &str,
    chars: &[char],
    i: &mut usize,
    base_font_id: &FontId,
    color: Color32,
    depth: usize,
    remaining_nodes: &mut usize,
    boxes: &mut Vec<MathBox>,
) -> Result<(), LatexParseError> {
    if cmd == "sqrt" {
        skip_whitespace(chars, i);
        if *i < chars.len() && chars[*i] == '{' {
            let (arg, next_i) = read_group_arg(chars, *i + 1)?;
            *i = next_i;
            let radicand_box =
                parse_latex_to_box_bounded(&arg, base_font_id, color, depth + 1, remaining_nodes)?;
            consume_node(remaining_nodes)?;
            boxes.push(MathBox::Sqrt(Box::new(radicand_box)));
            return Ok(());
        }
    }
    push_text_box(
        boxes,
        sym.to_string(),
        base_font_id,
        color,
        false,
        remaining_nodes,
    )
}

fn resolve_text_escapes(raw: &str) -> String {
    let chars: Vec<char> = raw.chars().collect();
    let mut out = String::with_capacity(raw.len());
    let mut idx = 0;
    while idx < chars.len() {
        if chars[idx] != '\\' || idx + 1 >= chars.len() {
            out.push(chars[idx]);
            idx += 1;
            continue;
        }
        if let Ok((cmd, next_i)) = read_command(&chars, idx + 1) {
            idx = next_i;
            match cmd.as_str() {
                "AA" => out.push('Å'),
                "deg" => out.push('°'),
                "dots" | "ldots" => out.push('…'),
                "," | ":" | ";" | " " => out.push(' '),
                "%" | "_" | "#" | "&" | "{" | "}" => out.push_str(&cmd),
                other => out.push_str(map_latex_symbol(other).unwrap_or(other)),
            }
        } else {
            out.push(chars[idx]);
            idx += 1;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn process_text_command(
    cmd: &str,
    chars: &[char],
    i: &mut usize,
    base_font_id: &FontId,
    color: Color32,
    remaining_nodes: &mut usize,
    boxes: &mut Vec<MathBox>,
) -> Result<(), LatexParseError> {
    skip_whitespace(chars, i);
    if *i < chars.len() && chars[*i] == '{' {
        let (arg, next_i) = read_group_arg(chars, *i + 1)?;
        *i = next_i;
        let resolved = resolve_text_escapes(&arg);
        push_text_box(
            boxes,
            resolved,
            base_font_id,
            color,
            cmd == "mathcal",
            remaining_nodes,
        )
    } else {
        Err(LatexParseError::SyntaxError)
    }
}

fn process_mathbb_command(
    chars: &[char],
    i: &mut usize,
    base_font_id: &FontId,
    color: Color32,
    remaining_nodes: &mut usize,
    boxes: &mut Vec<MathBox>,
) -> Result<(), LatexParseError> {
    skip_whitespace(chars, i);
    if *i >= chars.len() || chars[*i] != '{' {
        return Err(LatexParseError::SyntaxError);
    }
    let (arg, next_i) = read_group_arg(chars, *i + 1)?;
    *i = next_i;
    let mapped = latex_delims::map_blackboard_bold(&arg);
    push_text_box(boxes, mapped, base_font_id, color, false, remaining_nodes)
}
