//! Thin Presentation MathML emitter over the shared Tier 0 `latex_math` AST.
//!
//! Uses `ParseBudget::PAPER` (`8_192` bytes, depth `24`, `1_024` nodes) with zero external
//! dependencies and deterministic XML numeric-entity output for non-ASCII math symbols.

use latex_math::{
    MathDelimiter, MathEnvKind, MathNode, MathSpace, ParseBudget, SymbolCategory,
    parse_latex_with_budget,
};

fn escape_xml_char(out: &mut String, ch: char) {
    match ch {
        '&' => out.push_str("&amp;"),
        '<' => out.push_str("&lt;"),
        '>' => out.push_str("&gt;"),
        '"' => out.push_str("&quot;"),
        '\'' => out.push_str("&#39;"),
        _ => out.push(ch),
    }
}

fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        escape_xml_char(&mut out, ch);
    }
    out
}

fn encode_mathml_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii() {
            escape_xml_char(&mut out, ch);
        } else {
            use std::fmt::Write as _;
            let _ = write!(out, "&#x{:X};", ch as u32);
        }
    }
    out
}

fn emit_symbol(text: &str, category: SymbolCategory, out: &mut String) {
    match category {
        SymbolCategory::Identifier => {
            out.push_str("<mi>");
            out.push_str(&encode_mathml_text(text));
            out.push_str("</mi>");
        }
        SymbolCategory::UprightFunction => {
            out.push_str("<mi mathvariant=\"normal\">");
            out.push_str(&escape_xml(text));
            out.push_str("</mi>");
        }
        SymbolCategory::Operator
        | SymbolCategory::Delimiter
        | SymbolCategory::Accent
        | SymbolCategory::Spacing => {
            out.push_str("<mo>");
            out.push_str(&encode_mathml_text(text));
            out.push_str("</mo>");
        }
    }
}

fn emit_space(space: MathSpace, out: &mut String) {
    match space {
        MathSpace::AsciiSpace => {}
        MathSpace::Thin => out.push_str("<mspace width=\"0.25em\"/>"),
        MathSpace::Quad => out.push_str("<mspace width=\"1em\"/>"),
        MathSpace::QQuad => out.push_str("<mspace width=\"2em\"/>"),
        MathSpace::LineBreak => out.push_str("<mspace linebreak=\"newline\"/>"),
    }
}

fn emit_script(
    base: Option<&MathNode>,
    sup: Option<&MathNode>,
    sub: Option<&MathNode>,
    depth: usize,
    out: &mut String,
) {
    let mut base_ml = String::new();
    if let Some(b) = base {
        emit_node(b, depth + 1, &mut base_ml);
    }
    if base_ml.is_empty() {
        base_ml.push_str("<mrow></mrow>");
    }
    match (sub, sup) {
        (Some(b), Some(p)) => {
            out.push_str("<msubsup>");
            out.push_str(&base_ml);
            emit_node(b, depth + 1, out);
            emit_node(p, depth + 1, out);
            out.push_str("</msubsup>");
        }
        (Some(b), None) => {
            out.push_str("<msub>");
            out.push_str(&base_ml);
            emit_node(b, depth + 1, out);
            out.push_str("</msub>");
        }
        (None, Some(p)) => {
            out.push_str("<msup>");
            out.push_str(&base_ml);
            emit_node(p, depth + 1, out);
            out.push_str("</msup>");
        }
        (None, None) => out.push_str(&base_ml),
    }
}

fn emit_environment(kind: MathEnvKind, rows: &[Vec<MathNode>], depth: usize, out: &mut String) {
    let (open, close) = kind.delimiters();
    let fenced = open != MathDelimiter::None || close != MathDelimiter::None;
    if fenced {
        out.push_str("<mrow><mo stretchy=\"true\">");
        out.push_str(&encode_mathml_text(open.glyph()));
        out.push_str("</mo>");
    }
    out.push_str("<mtable>");
    for row in rows {
        out.push_str("<mtr>");
        for cell in row {
            out.push_str("<mtd>");
            emit_node(cell, depth + 1, out);
            out.push_str("</mtd>");
        }
        out.push_str("</mtr>");
    }
    out.push_str("</mtable>");
    if fenced {
        out.push_str("<mo stretchy=\"true\">");
        out.push_str(&encode_mathml_text(close.glyph()));
        out.push_str("</mo></mrow>");
    }
}

fn emit_delimited(
    open: MathDelimiter,
    body: &MathNode,
    close: MathDelimiter,
    depth: usize,
    out: &mut String,
) {
    out.push_str("<mrow>");
    if open != MathDelimiter::None {
        out.push_str("<mo stretchy=\"true\">");
        out.push_str(&encode_mathml_text(open.glyph()));
        out.push_str("</mo>");
    }
    emit_node(body, depth + 1, out);
    if close != MathDelimiter::None {
        out.push_str("<mo stretchy=\"true\">");
        out.push_str(&encode_mathml_text(close.glyph()));
        out.push_str("</mo>");
    }
    out.push_str("</mrow>");
}

fn emit_node(node: &MathNode, depth: usize, out: &mut String) {
    if depth > ParseBudget::PAPER.max_depth + 4 {
        return;
    }
    match node {
        MathNode::Text { text, .. } => {
            out.push_str("<mtext>");
            out.push_str(&encode_mathml_text(text));
            out.push_str("</mtext>");
        }
        MathNode::Ident(word) => {
            if word.chars().count() == 1 {
                out.push_str("<mi>");
                out.push_str(&escape_xml(word));
                out.push_str("</mi>");
            } else {
                out.push_str("<mrow>");
                for ch in word.chars() {
                    out.push_str("<mi>");
                    escape_xml_char(out, ch);
                    out.push_str("</mi>");
                }
                out.push_str("</mrow>");
            }
        }
        MathNode::Number(n) => {
            out.push_str("<mn>");
            out.push_str(&escape_xml(n));
            out.push_str("</mn>");
        }
        MathNode::Operator(op) => {
            out.push_str("<mo>");
            out.push_str(&encode_mathml_text(op));
            out.push_str("</mo>");
        }
        MathNode::Symbol { text, category } => emit_symbol(text, *category, out),
        MathNode::UnknownCommand(cmd) => {
            out.push_str("<mtext>\\");
            out.push_str(&escape_xml(cmd));
            out.push_str("</mtext>");
        }
        MathNode::Space(space) => emit_space(*space, out),
        MathNode::Row(children) => {
            out.push_str("<mrow>");
            for child in children {
                emit_node(child, depth + 1, out);
            }
            out.push_str("</mrow>");
        }
        _ => emit_compound_node(node, depth, out),
    }
}

fn emit_overset(over: &MathNode, base: &MathNode, depth: usize, out: &mut String) {
    out.push_str("<mover>");
    emit_node(base, depth + 1, out);
    emit_node(over, depth + 1, out);
    out.push_str("</mover>");
}

fn emit_binom(top: &MathNode, bottom: &MathNode, depth: usize, out: &mut String) {
    out.push_str("<mrow><mo stretchy=\"true\">(</mo><mfrac linethickness=\"0\">");
    emit_node(top, depth + 1, out);
    emit_node(bottom, depth + 1, out);
    out.push_str("</mfrac><mo stretchy=\"true\">)</mo></mrow>");
}

fn emit_compound_node(node: &MathNode, depth: usize, out: &mut String) {
    match node {
        MathNode::Fraction {
            numerator,
            denominator,
        } => {
            out.push_str("<mfrac>");
            emit_node(numerator, depth + 1, out);
            emit_node(denominator, depth + 1, out);
            out.push_str("</mfrac>");
        }
        MathNode::Overset { over, base } => emit_overset(over, base, depth, out),
        MathNode::Binom { top, bottom } => emit_binom(top, bottom, depth, out),
        MathNode::Root { index, radicand } => match index {
            Some(idx) => {
                out.push_str("<mroot>");
                emit_node(radicand, depth + 1, out);
                emit_node(idx, depth + 1, out);
                out.push_str("</mroot>");
            }
            None => {
                out.push_str("<msqrt>");
                emit_node(radicand, depth + 1, out);
                out.push_str("</msqrt>");
            }
        },
        MathNode::Script { base, sup, sub } => {
            emit_script(base.as_deref(), sup.as_deref(), sub.as_deref(), depth, out);
        }
        MathNode::Delimited { open, body, close } => {
            emit_delimited(*open, body, *close, depth, out);
        }
        MathNode::Accent { base, kind } => {
            out.push_str("<mover accent=\"true\">");
            emit_node(base, depth + 1, out);
            out.push_str("<mo>");
            out.push_str(kind.mathml_accent());
            out.push_str("</mo></mover>");
        }
        MathNode::Styled { style, body } => {
            out.push_str("<mstyle mathvariant=\"");
            out.push_str(style.mathml_variant());
            out.push_str("\">");
            emit_node(body, depth + 1, out);
            out.push_str("</mstyle>");
        }
        MathNode::Pmod(inner) => {
            out.push_str(
                "<mrow><mspace width=\"0.5em\"/><mo>(</mo><mi mathvariant=\"normal\">mod</mi><mspace width=\"0.25em\"/>",
            );
            emit_node(inner, depth + 1, out);
            out.push_str("<mo>)</mo></mrow>");
        }
        MathNode::Environment { kind, rows } => emit_environment(*kind, rows, depth, out),
        _ => {}
    }
}

/// Compiles a bounded LaTeX math expression into Presentation MathML (`<math ...>`).
pub(super) fn render_mathml(latex: &str, display_block: bool) -> String {
    let trimmed = latex.trim();
    let display_attr = if display_block { "block" } else { "inline" };
    match parse_latex_with_budget(trimmed, ParseBudget::PAPER) {
        Ok(ast) => {
            let mut inner = String::new();
            emit_node(&ast, 0, &mut inner);
            format!(
                "<math xmlns=\"http://www.w3.org/1998/Math/MathML\" display=\"{display_attr}\"><mrow>{inner}</mrow></math>"
            )
        }
        Err(_) => {
            let limit = ParseBudget::PAPER.max_bytes.min(trimmed.len());
            let mut safe_end = limit;
            while safe_end > 0 && !trimmed.is_char_boundary(safe_end) {
                safe_end -= 1;
            }
            format!(
                "<math xmlns=\"http://www.w3.org/1998/Math/MathML\" display=\"{display_attr}\"><mtext>{}</mtext></math>",
                escape_xml(&trimmed[..safe_end])
            )
        }
    }
}
