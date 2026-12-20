//! Delimiter parsing, balanced `\left...\right` matching, and tall plain-delimiter upgrades.

use crate::ast::{LatexParseError, MathDelimiter, MathNode};
use crate::scanner::{read_command, skip_whitespace};

/// Reads a single delimiter token following `\left` or `\right`.
pub(crate) fn read_delimiter(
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
            Ok(delimiter_from_cmd(&cmd))
        }
        _ => Err(LatexParseError::SyntaxError),
    }
}

fn delimiter_from_cmd(cmd: &str) -> MathDelimiter {
    match cmd {
        "{" | "lbrace" => MathDelimiter::BraceOpen,
        "}" | "rbrace" => MathDelimiter::BraceClose,
        "|" | "lVert" | "rVert" | "Vert" => MathDelimiter::DoublePipe,
        "lvert" | "rvert" | "mid" | "vert" => MathDelimiter::Pipe,
        "langle" => MathDelimiter::AngleOpen,
        "rangle" => MathDelimiter::AngleClose,
        "lfloor" => MathDelimiter::FloorOpen,
        "rfloor" => MathDelimiter::FloorClose,
        "lceil" => MathDelimiter::CeilOpen,
        "rceil" => MathDelimiter::CeilClose,
        _ => MathDelimiter::None,
    }
}

/// Finds the matching `\right` for a `\left` starting at `start`, returning `(inner_str, after_right)`.
pub(crate) fn find_matching_right(chars: &[char], start: usize) -> Option<(String, usize)> {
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

/// Returns `true` when a `MathNode` subtree contains vertically tall constructs
/// (fractions, radicals, or multi-row environments).
#[must_use]
pub fn contains_tall_math(node: &MathNode, depth: usize, max_depth: usize) -> bool {
    if depth > max_depth {
        return false;
    }
    match node {
        MathNode::Fraction { .. } | MathNode::Binom { .. } | MathNode::Root { .. } => true,
        MathNode::Overset { over, base } => {
            contains_tall_math(over, depth + 1, max_depth)
                || contains_tall_math(base, depth + 1, max_depth)
        }
        MathNode::Row(children) => children
            .iter()
            .any(|c| contains_tall_math(c, depth + 1, max_depth)),
        MathNode::Delimited { body, .. } | MathNode::Styled { body, .. } | MathNode::Pmod(body) => {
            contains_tall_math(body, depth + 1, max_depth)
        }
        MathNode::Accent { base, .. } => contains_tall_math(base, depth + 1, max_depth),
        MathNode::Script { base, sup, sub } => {
            base.as_deref()
                .is_some_and(|c| contains_tall_math(c, depth + 1, max_depth))
                || sup
                    .as_deref()
                    .is_some_and(|c| contains_tall_math(c, depth + 1, max_depth))
                || sub
                    .as_deref()
                    .is_some_and(|c| contains_tall_math(c, depth + 1, max_depth))
        }
        MathNode::Environment { rows, .. } => {
            rows.len() > 1
                || rows
                    .iter()
                    .flat_map(|r| r.iter())
                    .any(|c| contains_tall_math(c, depth + 1, max_depth))
        }
        MathNode::Text { .. }
        | MathNode::Ident(_)
        | MathNode::Number(_)
        | MathNode::Operator(_)
        | MathNode::Symbol { .. }
        | MathNode::UnknownCommand(_)
        | MathNode::Space(_) => false,
    }
}

fn plain_delim_token(node: &MathNode) -> Option<MathDelimiter> {
    if let MathNode::Operator(text) = node {
        match text.as_str() {
            "(" => Some(MathDelimiter::ParenOpen),
            ")" => Some(MathDelimiter::ParenClose),
            "[" => Some(MathDelimiter::BracketOpen),
            "]" => Some(MathDelimiter::BracketClose),
            _ => None,
        }
    } else {
        None
    }
}

fn find_matching_plain_close(
    nodes: &[MathNode],
    start: usize,
    open: MathDelimiter,
) -> Option<usize> {
    let target_close = match open {
        MathDelimiter::ParenOpen => MathDelimiter::ParenClose,
        MathDelimiter::BracketOpen => MathDelimiter::BracketClose,
        _ => return None,
    };
    let mut depth = 1usize;
    for (offset, item) in nodes[start..].iter().enumerate() {
        if let Some(d) = plain_delim_token(item) {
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

/// Upgrades matched plain `(...)` or `[...]` sequences into `MathNode::Delimited`
/// whenever their interior contains a stacked fraction, radical, or multi-row environment.
pub(crate) fn upgrade_tall_plain_delimiters(
    nodes: Vec<MathNode>,
    max_depth: usize,
) -> Vec<MathNode> {
    if nodes.len() < 3 {
        return nodes;
    }
    let mut out = Vec::with_capacity(nodes.len());
    let mut idx = 0;
    while idx < nodes.len() {
        if let Some(open) = plain_delim_token(&nodes[idx])
            && matches!(open, MathDelimiter::ParenOpen | MathDelimiter::BracketOpen)
            && let Some(close_idx) = find_matching_plain_close(&nodes, idx + 1, open)
            && nodes[idx + 1..close_idx]
                .iter()
                .any(|n| contains_tall_math(n, 0, max_depth))
        {
            let close = plain_delim_token(&nodes[close_idx]).unwrap_or(MathDelimiter::ParenClose);
            let inner_vec =
                upgrade_tall_plain_delimiters(nodes[idx + 1..close_idx].to_vec(), max_depth);
            let body = if inner_vec.len() == 1 {
                inner_vec.into_iter().next().unwrap()
            } else {
                MathNode::Row(inner_vec)
            };
            out.push(MathNode::Delimited {
                open,
                body: Box::new(body),
                close,
            });
            idx = close_idx + 1;
            continue;
        }
        out.push(nodes[idx].clone());
        idx += 1;
    }
    out
}
