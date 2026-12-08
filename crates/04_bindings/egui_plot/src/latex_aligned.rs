use super::{
    BoxGeom, LatexParseError, MAX_LATEX_DEPTH, MathBox, append_bounded, consume_node, get_color,
    math_box_to_layout_job_mode, measure_math_box_bounded, paint_math_box_bounded,
    parse_latex_to_box_bounded, read_command, read_group_arg, skip_whitespace,
};
use egui::{
    Align, Color32, FontId, Pos2, Ui, Vec2,
    text::{LayoutJob, TextFormat},
};

const ALIGNED_COL_GAP: f32 = 6.0;
const ALIGNED_PAIR_GAP: f32 = 16.0;
const ALIGNED_ROW_GAP: f32 = 6.0;

pub(super) fn is_aligned_env(env: &str) -> bool {
    matches!(env, "aligned" | "align" | "align*" | "gathered" | "cases")
}

/// Parses `\begin{aligned}...\end{aligned}` (and similar multi-row environments)
/// into a `MathBox::Aligned` 2D grid without unbounded call-stack recursion.
#[allow(clippy::too_many_arguments)]
pub(super) fn process_begin_command(
    chars: &[char],
    i: &mut usize,
    base_font_id: &FontId,
    color: Color32,
    depth: usize,
    remaining_nodes: &mut usize,
    boxes: &mut Vec<MathBox>,
) -> Result<(), LatexParseError> {
    if depth >= MAX_LATEX_DEPTH {
        return Err(LatexParseError::DepthLimitExceeded);
    }
    skip_whitespace(chars, i);
    if *i >= chars.len() || chars[*i] != '{' {
        return Err(LatexParseError::SyntaxError);
    }
    let (env_name, body_start) = read_group_arg(chars, *i + 1)?;
    let (body_end, after_end) = find_matching_end(chars, body_start, &env_name)?;
    *i = after_end;

    let body_slice = &chars[body_start..body_end];
    if !is_aligned_env(&env_name) {
        let body_str: String = body_slice.iter().collect();
        let inner = parse_latex_to_box_bounded(
            body_str.trim(),
            base_font_id,
            color,
            depth + 1,
            remaining_nodes,
        )?;
        boxes.push(inner);
        return Ok(());
    }

    let raw_rows = split_aligned_rows(body_slice);
    let mut parsed_rows: Vec<Vec<MathBox>> = Vec::with_capacity(raw_rows.len());
    for raw_row in raw_rows {
        let raw_cells = split_aligned_cells(&raw_row);
        if raw_cells.iter().all(|c| c.trim().is_empty()) {
            continue;
        }
        let mut row_boxes = Vec::with_capacity(raw_cells.len());
        for cell in raw_cells {
            let trimmed = cell.trim();
            let cell_box = parse_latex_to_box_bounded(
                trimmed,
                base_font_id,
                color,
                depth + 1,
                remaining_nodes,
            )?;
            row_boxes.push(cell_box);
        }
        parsed_rows.push(row_boxes);
    }

    consume_node(remaining_nodes)?;
    boxes.push(MathBox::Aligned(parsed_rows));
    Ok(())
}

/// Consumes a stray `\end{...}` command cleanly if encountered outside `\begin`.
pub(super) fn process_stray_end_command(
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

/// Finds the matching `\end{env_name}` for a `\begin{env_name}` starting at `start`,
/// tracking nested `\begin`/`\end` pairs iteratively within `MAX_LATEX_DEPTH`.
fn find_matching_end(
    chars: &[char],
    start: usize,
    target_env: &str,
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
                    if nesting > MAX_LATEX_DEPTH {
                        return Err(LatexParseError::DepthLimitExceeded);
                    }
                } else {
                    nesting -= 1;
                    if nesting == 0 {
                        if env == target_env {
                            return Ok((cmd_start, after_arg));
                        }
                        return Err(LatexParseError::SyntaxError);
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

/// Splits an aligned environment body into top-level rows separated by `\\` (or `\newline`).
fn split_aligned_rows(chars: &[char]) -> Vec<Vec<char>> {
    let mut rows = Vec::new();
    let mut current = Vec::new();
    let mut i = 0;
    let mut brace_depth = 0_usize;
    let mut env_depth = 0_usize;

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
                // Skip optional vertical spacing argument like `\\[4pt]`
                let mut probe = i;
                skip_whitespace(chars, &mut probe);
                if probe < chars.len() && chars[probe] == '[' {
                    while probe < chars.len() && chars[probe] != ']' {
                        probe += 1;
                    }
                    if probe < chars.len() {
                        i = probe + 1;
                    }
                }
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

/// Splits a single aligned row into top-level cells separated by unescaped `&`.
fn split_aligned_cells(row: &[char]) -> Vec<String> {
    let mut cells = Vec::new();
    let mut current = String::new();
    let mut i = 0;
    let mut brace_depth = 0_usize;
    let mut env_depth = 0_usize;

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
                for &ch in &row[i..next_i] {
                    current.push(ch);
                }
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

fn column_gap_after(col_idx: usize) -> f32 {
    if col_idx.is_multiple_of(2) {
        ALIGNED_COL_GAP
    } else {
        ALIGNED_PAIR_GAP
    }
}

fn compute_column_widths(row_geoms: &[BoxGeom]) -> Vec<f32> {
    let max_cols = row_geoms
        .iter()
        .map(|rg| rg.children.len())
        .max()
        .unwrap_or(0);
    let mut col_widths = vec![0.0_f32; max_cols];
    for rg in row_geoms {
        for (c, cg) in rg.children.iter().enumerate() {
            col_widths[c] = col_widths[c].max(cg.size.x);
        }
    }
    col_widths
}

pub(super) fn measure_aligned_box(ui: &Ui, rows: &[Vec<MathBox>], depth: usize) -> BoxGeom {
    let mut row_geoms = Vec::with_capacity(rows.len());
    for row in rows {
        let mut cell_geoms = Vec::with_capacity(row.len());
        let mut row_h = 12.0_f32;
        for cell in row {
            let cg = measure_math_box_bounded(ui, cell, depth + 1);
            row_h = row_h.max(cg.size.y);
            cell_geoms.push(cg);
        }
        row_geoms.push(BoxGeom {
            size: Vec2::new(0.0, row_h),
            children: cell_geoms,
        });
    }

    let col_widths = compute_column_widths(&row_geoms);
    let mut total_w = 0.0_f32;
    for (c, &w) in col_widths.iter().enumerate() {
        total_w += w;
        if c + 1 < col_widths.len() {
            total_w += column_gap_after(c);
        }
    }
    let mut total_h = 0.0_f32;
    for (r, rg) in row_geoms.iter_mut().enumerate() {
        rg.size.x = total_w;
        total_h += rg.size.y;
        if r + 1 < rows.len() {
            total_h += ALIGNED_ROW_GAP;
        }
    }

    BoxGeom {
        size: Vec2::new(total_w, total_h.max(12.0)),
        children: row_geoms,
    }
}

pub(super) fn paint_aligned_box(
    painter: &egui::Painter,
    origin: Pos2,
    rows: &[Vec<MathBox>],
    row_geoms: &[BoxGeom],
    depth: usize,
) {
    let col_widths = compute_column_widths(row_geoms);
    let multi_col = col_widths.len() > 1;
    let mut y = origin.y;

    for (row, rg) in rows.iter().zip(row_geoms) {
        let row_h = rg.size.y;
        let mut x = origin.x;
        for (c, (cell, cg)) in row.iter().zip(&rg.children).enumerate() {
            let col_w = col_widths.get(c).copied().unwrap_or(cg.size.x);
            let cell_x = if multi_col && c.is_multiple_of(2) {
                x + (col_w - cg.size.x)
            } else {
                x
            };
            let cell_y = y + (row_h - cg.size.y) * 0.5;
            paint_math_box_bounded(painter, Pos2::new(cell_x, cell_y), cell, cg, depth + 1);
            x += col_w;
            if c + 1 < col_widths.len() {
                x += column_gap_after(c);
            }
        }
        y += row_h + ALIGNED_ROW_GAP;
    }
}

pub(super) fn aligned_to_layout_job(
    rows: &[Vec<MathBox>],
    job: &mut LayoutJob,
    depth: usize,
    remaining_chars: &mut usize,
    inline_fractions: bool,
) {
    let sep_fmt = TextFormat {
        color: rows
            .first()
            .and_then(|r| r.first())
            .and_then(|b| get_color(b, depth + 1))
            .unwrap_or(Color32::WHITE),
        valign: Align::Center,
        ..Default::default()
    };
    let row_sep = if inline_fractions { "; " } else { "\n" };

    for (r_idx, row) in rows.iter().enumerate() {
        if *remaining_chars == 0 {
            break;
        }
        if r_idx > 0 {
            append_bounded(job, row_sep, 0.0, sep_fmt.clone(), remaining_chars);
        }
        for (c_idx, cell) in row.iter().enumerate() {
            if *remaining_chars == 0 {
                break;
            }
            if c_idx > 0 {
                append_bounded(job, " ", 0.0, sep_fmt.clone(), remaining_chars);
            }
            math_box_to_layout_job_mode(cell, job, depth + 1, remaining_chars, inline_fractions);
        }
    }
}
