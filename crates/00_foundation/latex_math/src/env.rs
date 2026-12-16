//! Iterative multi-row LaTeX environment parsing (`aligned`, `align`, `cases`, matrices).

use crate::ast::{LatexParseError, MathEnvKind, MathNode};
use crate::parser::Parser;
use crate::scanner::{read_command, read_group_arg, skip_whitespace};

/// Parses `\begin{env}...\end{env}` into either `MathNode::Environment` or its inner body.
pub(crate) fn process_begin_command(
    parser: &mut Parser,
    chars: &[char],
    i: &mut usize,
    depth: usize,
    nodes: &mut Vec<MathNode>,
) -> Result<(), LatexParseError> {
    if depth >= parser.budget.max_depth {
        return Err(LatexParseError::DepthLimitExceeded);
    }
    skip_whitespace(chars, i);
    if *i >= chars.len() || chars[*i] != '{' {
        return Err(LatexParseError::SyntaxError);
    }
    let (env_name, body_start) = read_group_arg(chars, *i + 1)?;
    let (body_end, after_end) =
        find_matching_end(chars, body_start, &env_name, parser.budget.max_depth)?;
    *i = after_end;

    let body_slice = &chars[body_start..body_end];
    let Some(kind) = MathEnvKind::from_name(&env_name) else {
        let body_str: String = body_slice.iter().collect();
        let inner = parser.parse_bounded(body_str.trim(), depth + 1)?;
        nodes.push(inner);
        return Ok(());
    };

    let raw_rows = split_aligned_rows(body_slice);
    let mut parsed_rows: Vec<Vec<MathNode>> = Vec::with_capacity(raw_rows.len());
    for raw_row in raw_rows {
        let raw_cells = split_aligned_cells(&raw_row);
        if raw_cells.iter().all(|c| c.trim().is_empty()) {
            continue;
        }
        let mut row_nodes = Vec::with_capacity(raw_cells.len());
        for cell in raw_cells {
            let cell_node = parser.parse_bounded(cell.trim(), depth + 1)?;
            row_nodes.push(cell_node);
        }
        parsed_rows.push(row_nodes);
    }

    parser.consume_node()?;
    nodes.push(MathNode::Environment {
        kind,
        rows: parsed_rows,
    });
    Ok(())
}

/// Consumes a stray `\end{...}` command cleanly if encountered outside `\begin`.
pub(crate) fn process_stray_end_command(
    chars: &[char],
    i: &mut usize,
) -> Result<(), LatexParseError> {
    skip_whitespace(chars, i);
    if *i < chars.len() && chars[*i] == '{' {
        let (_, next_i) = read_group_arg(chars, *i + 1)?;
        *i = next_i;
    }
    Ok(())
}

/// Finds the matching `\end{target_env}` starting at `start`, tracking nested pairs iteratively.
fn find_matching_end(
    chars: &[char],
    start: usize,
    target_env: &str,
    max_depth: usize,
) -> Result<(usize, usize), LatexParseError> {
    let mut i = start;
    let mut nesting = 1_usize;
    while i < chars.len() {
        if chars[i] != '\\' {
            i += 1;
            continue;
        }
        let cmd_start = i;
        let Ok((cmd, mut next_i)) = read_command(chars, i + 1) else {
            i += 1;
            continue;
        };
        if cmd == "begin" || cmd == "end" {
            skip_whitespace(chars, &mut next_i);
            if next_i < chars.len() && chars[next_i] == '{' {
                let (env, after_arg) = read_group_arg(chars, next_i + 1)?;
                if cmd == "begin" {
                    nesting += 1;
                    if nesting > max_depth {
                        return Err(LatexParseError::DepthLimitExceeded);
                    }
                } else {
                    nesting -= 1;
                    if nesting == 0 {
                        return if env == target_env {
                            Ok((cmd_start, after_arg))
                        } else {
                            Err(LatexParseError::SyntaxError)
                        };
                    }
                }
                i = after_arg;
                continue;
            }
        }
        i = next_i;
    }
    Err(LatexParseError::SyntaxError)
}

fn skip_optional_row_spacing(chars: &[char], i: &mut usize) {
    let mut probe = *i;
    skip_whitespace(chars, &mut probe);
    if probe < chars.len() && chars[probe] == '[' {
        while probe < chars.len() && chars[probe] != ']' {
            probe += 1;
        }
        if probe < chars.len() {
            *i = probe + 1;
        }
    }
}

/// Splits an environment body into top-level rows separated by `\\` or `\newline`.
fn split_aligned_rows(chars: &[char]) -> Vec<Vec<char>> {
    let mut rows = Vec::new();
    let mut current = Vec::new();
    let (mut i, mut brace_depth, mut env_depth) = (0_usize, 0_usize, 0_usize);

    while i < chars.len() {
        let c = chars[i];
        if c == '{' {
            brace_depth += 1;
            current.push(c);
            i += 1;
        } else if c == '}' {
            brace_depth = brace_depth.saturating_sub(1);
            current.push(c);
            i += 1;
        } else if c == '\\' && i + 1 < chars.len() {
            if chars[i + 1] == '\\' && brace_depth == 0 && env_depth == 0 {
                rows.push(std::mem::take(&mut current));
                i += 2;
                skip_optional_row_spacing(chars, &mut i);
                continue;
            }
            if let Ok((cmd, next_i)) = read_command(chars, i + 1) {
                if cmd == "begin" {
                    env_depth += 1;
                } else if cmd == "end" {
                    env_depth = env_depth.saturating_sub(1);
                } else if cmd == "newline" && brace_depth == 0 && env_depth == 0 {
                    rows.push(std::mem::take(&mut current));
                    i = next_i;
                    continue;
                }
                current.extend_from_slice(&chars[i..next_i]);
                i = next_i;
            } else {
                current.push(c);
                i += 1;
            }
        } else {
            current.push(c);
            i += 1;
        }
    }
    rows.push(current);
    rows
}

/// Splits a single environment row into top-level cells separated by unescaped `&`.
fn split_aligned_cells(row: &[char]) -> Vec<String> {
    let mut cells = Vec::new();
    let mut current = String::new();
    let (mut i, mut brace_depth, mut env_depth) = (0_usize, 0_usize, 0_usize);

    while i < row.len() {
        let c = row[i];
        if c == '{' {
            brace_depth += 1;
            current.push(c);
            i += 1;
        } else if c == '}' {
            brace_depth = brace_depth.saturating_sub(1);
            current.push(c);
            i += 1;
        } else if c == '\\' && i + 1 < row.len() {
            if let Ok((cmd, next_i)) = read_command(row, i + 1) {
                if cmd == "begin" {
                    env_depth += 1;
                } else if cmd == "end" {
                    env_depth = env_depth.saturating_sub(1);
                }
                current.extend(&row[i..next_i]);
                i = next_i;
            } else {
                current.push(c);
                i += 1;
            }
        } else if c == '&' && brace_depth == 0 && env_depth == 0 {
            cells.push(std::mem::take(&mut current));
            i += 1;
        } else {
            current.push(c);
            i += 1;
        }
    }
    cells.push(current);
    cells
}
