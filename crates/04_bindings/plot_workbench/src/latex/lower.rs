//! Lowering from `latex_math::MathNode` AST nodes to `egui` [`MathBox`] trees.

use egui::{Color32, FontId};
use latex_math::{LatexParseError, MathNode, MathSpace, MathStyle, ParseBudget};

use super::{MAX_LATEX_DEPTH, MAX_LATEX_INPUT_BYTES, MathBox};

#[derive(Clone, Copy)]
struct LowerStyle<'a> {
    font_id: &'a FontId,
    color: Color32,
    override_italics: Option<bool>,
    blackboard: bool,
}

impl<'a> LowerStyle<'a> {
    fn text(self, text: String, italics: bool) -> MathBox {
        MathBox::Text {
            text: if self.blackboard {
                latex_math::map_blackboard_bold(&text)
            } else {
                text
            },
            font_id: self.font_id.clone(),
            color: self.color,
            italics,
        }
    }

    fn plain_text(self, text: String) -> MathBox {
        MathBox::Text {
            text,
            font_id: self.font_id.clone(),
            color: self.color,
            italics: false,
        }
    }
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
    let budget = ParseBudget {
        max_bytes: MAX_LATEX_INPUT_BYTES,
        max_depth: MAX_LATEX_DEPTH.saturating_sub(depth),
        max_nodes: *remaining_nodes,
    };
    let node = latex_math::parse_latex_with_budget(expr, budget)?;
    let used = count_math_nodes(&node);
    *remaining_nodes = remaining_nodes.saturating_sub(used);
    let style = LowerStyle {
        font_id: base_font_id,
        color,
        override_italics: None,
        blackboard: false,
    };
    let lowered = lower_math_node(&node, style);
    Ok(match lowered {
        MathBox::Row(items) => items,
        other => vec![other],
    })
}

fn count_math_nodes(node: &MathNode) -> usize {
    match node {
        MathNode::Row(children) => 1 + children.iter().map(count_math_nodes).sum::<usize>(),
        MathNode::Fraction {
            numerator,
            denominator,
        } => 1 + count_math_nodes(numerator) + count_math_nodes(denominator),
        MathNode::Overset { over, base } => 1 + count_math_nodes(over) + count_math_nodes(base),
        MathNode::Binom { top, bottom } => 1 + count_math_nodes(top) + count_math_nodes(bottom),
        MathNode::Root { index, radicand } => {
            1 + index.as_deref().map_or(0, count_math_nodes) + count_math_nodes(radicand)
        }
        MathNode::Script { base, sup, sub } => {
            1 + base.as_deref().map_or(0, count_math_nodes)
                + sup.as_deref().map_or(0, count_math_nodes)
                + sub.as_deref().map_or(0, count_math_nodes)
        }
        MathNode::Delimited { body, .. } | MathNode::Styled { body, .. } | MathNode::Pmod(body) => {
            1 + count_math_nodes(body)
        }
        MathNode::Accent { base, .. } => 1 + count_math_nodes(base),
        MathNode::Environment { rows, .. } => {
            1 + rows
                .iter()
                .flat_map(|r| r.iter())
                .map(count_math_nodes)
                .sum::<usize>()
        }
        MathNode::Text { .. }
        | MathNode::Ident(_)
        | MathNode::Number(_)
        | MathNode::Operator(_)
        | MathNode::Symbol { .. }
        | MathNode::UnknownCommand(_)
        | MathNode::Space(_) => 1,
    }
}

fn lower_math_node(node: &MathNode, style: LowerStyle<'_>) -> MathBox {
    match node {
        MathNode::Text { .. }
        | MathNode::Ident(_)
        | MathNode::Number(_)
        | MathNode::Operator(_)
        | MathNode::Symbol { .. }
        | MathNode::UnknownCommand(_)
        | MathNode::Space(_) => lower_leaf_node(node, style),
        MathNode::Row(children) => {
            MathBox::Row(children.iter().map(|c| lower_math_node(c, style)).collect())
        }
        MathNode::Fraction {
            numerator,
            denominator,
        } => MathBox::Fraction {
            numerator: Box::new(lower_math_node(numerator, style)),
            denominator: Box::new(lower_math_node(denominator, style)),
        },
        MathNode::Overset { over, base } => lower_overset_node(over, base, style),
        MathNode::Binom { top, bottom } => lower_binom_node(top, bottom, style),
        MathNode::Root { index, radicand } => lower_root_node(index.as_deref(), radicand, style),
        MathNode::Script { base, sup, sub } => {
            lower_script_node(base.as_deref(), sup.as_deref(), sub.as_deref(), style)
        }
        MathNode::Delimited { open, body, close } => MathBox::Delimited {
            open: *open,
            body: Box::new(lower_math_node(body, style)),
            close: *close,
            font_id: style.font_id.clone(),
            color: style.color,
        },
        MathNode::Accent { base, kind } => MathBox::Accent {
            base: Box::new(lower_math_node(base, style)),
            kind: *kind,
            color: style.color,
        },
        MathNode::Styled {
            style: math_style,
            body,
        } => lower_styled_node(*math_style, body, style),
        MathNode::Pmod(inner) => MathBox::Row(vec![
            style.plain_text(" (mod ".to_string()),
            lower_math_node(inner, style),
            style.plain_text(")".to_string()),
        ]),
        MathNode::Environment { kind, rows } => lower_environment_node(*kind, rows, style),
    }
}

fn lower_leaf_node(node: &MathNode, style: LowerStyle<'_>) -> MathBox {
    match node {
        MathNode::Text { text, italic } => {
            style.text(text.clone(), style.override_italics.unwrap_or(*italic))
        }
        MathNode::Ident(word) => style.text(
            word.clone(),
            style.override_italics.unwrap_or(word.len() == 1),
        ),
        MathNode::Number(n) => style.text(n.clone(), style.override_italics.unwrap_or(false)),
        MathNode::Operator(op) => style.text(op.clone(), style.override_italics.unwrap_or(false)),
        MathNode::Symbol { text, .. } => {
            style.text(text.clone(), style.override_italics.unwrap_or(false))
        }
        MathNode::UnknownCommand(cmd) => {
            let fallback = if !cmd.is_empty() && cmd.chars().all(|c| c.is_ascii_alphabetic()) {
                format!("\\{cmd}")
            } else {
                cmd.clone()
            };
            style.plain_text(fallback)
        }
        MathNode::Space(space) => {
            let text = match space {
                MathSpace::AsciiSpace | MathSpace::Thin => " ",
                MathSpace::Quad => "  ",
                MathSpace::QQuad => "    ",
                MathSpace::LineBreak => "\n",
            };
            style.plain_text(text.to_string())
        }
        _ => style.plain_text(String::new()),
    }
}

fn lower_overset_node(over: &MathNode, base: &MathNode, style: LowerStyle<'_>) -> MathBox {
    let script_font = FontId::new(
        (style.font_id.size * 0.75).max(8.0),
        style.font_id.family.clone(),
    );
    let over_style = LowerStyle {
        font_id: &script_font,
        ..style
    };
    MathBox::Aligned(vec![
        vec![lower_math_node(over, over_style)],
        vec![lower_math_node(base, style)],
    ])
}

fn lower_binom_node(top: &MathNode, bottom: &MathNode, style: LowerStyle<'_>) -> MathBox {
    MathBox::Delimited {
        open: latex_math::MathDelimiter::ParenOpen,
        body: Box::new(MathBox::Aligned(vec![
            vec![lower_math_node(top, style)],
            vec![lower_math_node(bottom, style)],
        ])),
        close: latex_math::MathDelimiter::ParenClose,
        font_id: style.font_id.clone(),
        color: style.color,
    }
}

fn lower_root_node(
    index: Option<&MathNode>,
    radicand: &MathNode,
    style: LowerStyle<'_>,
) -> MathBox {
    let rad_box = lower_math_node(radicand, style);
    if let Some(idx) = index {
        let script_font = FontId::new(
            (style.font_id.size * 0.75).max(8.0),
            style.font_id.family.clone(),
        );
        let idx_style = LowerStyle {
            font_id: &script_font,
            ..style
        };
        let idx_box = lower_math_node(idx, idx_style);
        MathBox::Row(vec![
            MathBox::Script {
                base: None,
                sup: Some(Box::new(idx_box)),
                sub: None,
            },
            MathBox::Sqrt(Box::new(rad_box)),
        ])
    } else {
        MathBox::Sqrt(Box::new(rad_box))
    }
}

fn lower_script_node(
    base: Option<&MathNode>,
    sup: Option<&MathNode>,
    sub: Option<&MathNode>,
    style: LowerStyle<'_>,
) -> MathBox {
    let script_font = FontId::new(
        (style.font_id.size * 0.75).max(8.0),
        style.font_id.family.clone(),
    );
    let script_style = LowerStyle {
        font_id: &script_font,
        ..style
    };
    MathBox::Script {
        base: base.map(|b| Box::new(lower_math_node(b, style))),
        sup: sup.map(|s| Box::new(lower_math_node(s, script_style))),
        sub: sub.map(|s| Box::new(lower_math_node(s, script_style))),
    }
}

fn lower_styled_node(math_style: MathStyle, body: &MathNode, style: LowerStyle<'_>) -> MathBox {
    let (override_italics, blackboard) = match math_style {
        MathStyle::Blackboard => (Some(false), true),
        MathStyle::Calligraphic | MathStyle::Italic => (Some(true), style.blackboard),
        MathStyle::Normal | MathStyle::Bold | MathStyle::SansSerif => {
            (Some(false), style.blackboard)
        }
    };
    lower_math_node(
        body,
        LowerStyle {
            override_italics,
            blackboard,
            ..style
        },
    )
}

fn lower_environment_node(
    kind: latex_math::MathEnvKind,
    rows: &[Vec<MathNode>],
    style: LowerStyle<'_>,
) -> MathBox {
    let lowered_rows = rows
        .iter()
        .map(|row| {
            row.iter()
                .map(|cell| lower_math_node(cell, style))
                .collect()
        })
        .collect();
    let aligned = MathBox::Aligned(lowered_rows);
    if kind.is_matrix() {
        let (open, close) = kind.delimiters();
        MathBox::Delimited {
            open,
            body: Box::new(aligned),
            close,
            font_id: style.font_id.clone(),
            color: style.color,
        }
    } else {
        aligned
    }
}
