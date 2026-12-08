//! Fraction, modulo, and negation command parsers for [`crate::latex`].

use egui::{Color32, FontId};

use super::{
    LatexParseError, MathBox, consume_node,
    parse::{parse_latex_to_box_bounded, push_text_box},
    symbols::{read_command, read_group_arg, skip_whitespace},
};

pub(super) fn process_frac_command(
    chars: &[char],
    i: &mut usize,
    base_font_id: &FontId,
    color: Color32,
    depth: usize,
    remaining_nodes: &mut usize,
    boxes: &mut Vec<MathBox>,
) -> Result<(), LatexParseError> {
    skip_whitespace(chars, i);
    if *i >= chars.len() || chars[*i] != '{' {
        return Err(LatexParseError::SyntaxError);
    }
    let (num, after_num) = read_group_arg(chars, *i + 1)?;
    *i = after_num;
    skip_whitespace(chars, i);
    if *i >= chars.len() || chars[*i] != '{' {
        return Err(LatexParseError::SyntaxError);
    }
    let (den, after_den) = read_group_arg(chars, *i + 1)?;
    *i = after_den;
    let num_box =
        parse_latex_to_box_bounded(&num, base_font_id, color, depth + 1, remaining_nodes)?;
    let den_box =
        parse_latex_to_box_bounded(&den, base_font_id, color, depth + 1, remaining_nodes)?;
    consume_node(remaining_nodes)?;
    boxes.push(MathBox::Fraction {
        numerator: Box::new(num_box),
        denominator: Box::new(den_box),
    });
    Ok(())
}

pub(super) fn process_pmod_command(
    chars: &[char],
    i: &mut usize,
    base_font_id: &FontId,
    color: Color32,
    depth: usize,
    remaining_nodes: &mut usize,
    boxes: &mut Vec<MathBox>,
) -> Result<(), LatexParseError> {
    skip_whitespace(chars, i);
    if *i >= chars.len() || chars[*i] != '{' {
        return Err(LatexParseError::SyntaxError);
    }
    let (arg, next_i) = read_group_arg(chars, *i + 1)?;
    *i = next_i;
    push_text_box(
        boxes,
        " (mod ".to_string(),
        base_font_id,
        color,
        false,
        remaining_nodes,
    )?;
    let inner = parse_latex_to_box_bounded(&arg, base_font_id, color, depth + 1, remaining_nodes)?;
    boxes.push(inner);
    push_text_box(
        boxes,
        ")".to_string(),
        base_font_id,
        color,
        false,
        remaining_nodes,
    )
}

pub(super) fn process_not_command(
    chars: &[char],
    i: &mut usize,
    base_font_id: &FontId,
    color: Color32,
    remaining_nodes: &mut usize,
    boxes: &mut Vec<MathBox>,
) -> Result<(), LatexParseError> {
    skip_whitespace(chars, i);
    if *i < chars.len() && chars[*i] == '\\' {
        let (next_cmd, next_i) = read_command(chars, *i + 1)?;
        let negated = match next_cmd.as_str() {
            "equiv" => Some("≢"),
            "in" => Some("∉"),
            "approx" => Some("≉"),
            _ => None,
        };
        if let Some(sym) = negated {
            *i = next_i;
            return push_text_box(
                boxes,
                sym.to_string(),
                base_font_id,
                color,
                false,
                remaining_nodes,
            );
        }
    } else if *i < chars.len() && chars[*i] == '=' {
        *i += 1;
        return push_text_box(
            boxes,
            "≠".to_string(),
            base_font_id,
            color,
            false,
            remaining_nodes,
        );
    }
    push_text_box(
        boxes,
        "¬".to_string(),
        base_font_id,
        color,
        false,
        remaining_nodes,
    )
}
