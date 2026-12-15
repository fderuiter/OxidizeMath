use std::path::Path;
use syn::spanned::Spanned;

use crate::whitelist::{
    IndexGuardExemption, WORKSPACE_WHITELIST_CANDIDATES, find_whitelist_path, load_whitelist_strict,
};

pub(super) fn load_index_guard_exemptions() -> Result<Vec<IndexGuardExemption>, String> {
    let explicit = find_whitelist_path();
    let parsed = load_whitelist_strict(explicit.as_deref(), WORKSPACE_WHITELIST_CANDIDATES)?;
    Ok(parsed
        .index_guard
        .map_or_else(Vec::new, |cfg| cfg.exemptions))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IndexHelper {
    Flatten2dIndex,
    MatIdx,
}

impl IndexHelper {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Flatten2dIndex => "flatten_2d_index",
            Self::MatIdx => "mat_idx",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoordRole {
    Row,
    Col,
    X,
    Y,
}

/// Represents a detected inverted-argument call to `flatten_2d_index` or `mat_idx`.
pub(super) struct SwappedIndexCall {
    pub(super) helper: IndexHelper,
    pub(super) fn_name: Option<String>,
    pub(super) line: usize,
    pub(super) first_arg: String,
    pub(super) second_arg: String,
}

fn format_field_base(expr: &syn::Expr) -> Option<String> {
    match expr {
        syn::Expr::Path(p) => p.path.get_ident().map(ToString::to_string),
        syn::Expr::Field(f) => {
            let syn::Member::Named(member) = &f.member else {
                return None;
            };
            format_field_base(&f.base).map(|base| format!("{base}.{member}"))
        }
        syn::Expr::Paren(p) => format_field_base(&p.expr),
        _ => None,
    }
}

fn extract_coord_arg(expr: &syn::Expr) -> Option<(String, String)> {
    match expr {
        syn::Expr::Path(p) => {
            let ident = p.path.get_ident()?.to_string();
            Some((ident.clone(), ident))
        }
        syn::Expr::Field(f) => {
            let syn::Member::Named(member) = &f.member else {
                return None;
            };
            let token = member.to_string();
            let display = format_field_base(&f.base)
                .map_or_else(|| token.clone(), |base| format!("{base}.{token}"));
            Some((token, display))
        }
        syn::Expr::Paren(p) => extract_coord_arg(&p.expr),
        syn::Expr::Cast(c) => extract_coord_arg(&c.expr),
        _ => None,
    }
}

fn classify_coord_token(token: &str) -> Option<CoordRole> {
    let stripped = token.strip_prefix("r#").unwrap_or(token);
    let lower = stripped.to_ascii_lowercase();
    let s = lower.as_str();
    let is_row =
        matches!(s, "row" | "r" | "row_idx") || s.starts_with("row_") || s.ends_with("_row");
    let is_col =
        matches!(s, "col" | "c" | "col_idx") || s.starts_with("col_") || s.ends_with("_col");
    let is_y = matches!(s, "y" | "iy" | "py") || s.starts_with("y_") || s.ends_with("_y");
    let is_x = matches!(s, "x" | "ix" | "px") || s.starts_with("x_") || s.ends_with("_x");

    match (is_row, is_col, is_x, is_y) {
        (true, false, false, false) => Some(CoordRole::Row),
        (false, true, false, false) => Some(CoordRole::Col),
        (false, false, true, false) => Some(CoordRole::X),
        (false, false, false, true) => Some(CoordRole::Y),
        _ => None,
    }
}

fn match_index_helper(call: &syn::ExprCall) -> Option<IndexHelper> {
    let syn::Expr::Path(p) = &*call.func else {
        return None;
    };
    let last = p.path.segments.last()?;
    if last.ident == "flatten_2d_index" {
        Some(IndexHelper::Flatten2dIndex)
    } else if last.ident == "mat_idx" {
        Some(IndexHelper::MatIdx)
    } else {
        None
    }
}

fn is_swapped_pair(helper: IndexHelper, first: CoordRole, second: CoordRole) -> bool {
    match helper {
        IndexHelper::Flatten2dIndex => {
            matches!(
                (first, second),
                (CoordRole::Y, CoordRole::X) | (CoordRole::Row, CoordRole::Col)
            )
        }
        IndexHelper::MatIdx => {
            matches!(
                (first, second),
                (CoordRole::Col, CoordRole::Row) | (CoordRole::X, CoordRole::Y)
            )
        }
    }
}

/// Checks if `call` invokes `flatten_2d_index` or `mat_idx` with unambiguously inverted
/// coordinate pairs, honoring explicit scoped exemptions from `verification_whitelist.toml`.
pub(super) fn check_swapped_2d_index_call(
    call: &syn::ExprCall,
    path: &Path,
    current_fn: Option<&str>,
    exemptions: &[IndexGuardExemption],
) -> Option<SwappedIndexCall> {
    let helper = match_index_helper(call)?;
    if call.args.len() != 3 {
        return None;
    }
    if exemptions
        .iter()
        .any(|entry| entry.matches(path, current_fn))
    {
        return None;
    }
    let (first_token, first_display) = extract_coord_arg(&call.args[0])?;
    let (second_token, second_display) = extract_coord_arg(&call.args[1])?;
    let first_role = classify_coord_token(&first_token)?;
    let second_role = classify_coord_token(&second_token)?;
    is_swapped_pair(helper, first_role, second_role).then(|| SwappedIndexCall {
        helper,
        fn_name: current_fn.map(ToString::to_string),
        line: call.span().start().line,
        first_arg: first_display,
        second_arg: second_display,
    })
}

pub(crate) fn format_clone_findings(
    path_str: &str,
    index_clones: &[(Option<String>, usize)],
    color_clones: &[(String, usize)],
) -> Vec<String> {
    let mut findings = Vec::new();
    for (fn_name, line) in index_clones {
        let loc = crate::ast_helpers::format_file_line(path_str, *line);
        let scope = fn_name
            .as_deref()
            .map_or_else(|| "<module-scope>".to_string(), |f| format!("fn `{f}`"));
        findings.push(format!(
            "[!] Code Clone Detected: 2D Grid Indexing pattern at {loc} ({scope})\n  Hint: Prefer typed zero-copy views `math_scalars::MatrixView`/`MatrixViewMut` (indexed by `RowCol`) or `math_scalars::Grid2DView`/`Grid2DViewMut` (indexed by `GridXY`) for new code, or use `math_scalars::flatten_2d_index(x, y, width)` / `math_scalars::mat_idx(row, col, ncols)`."
        ));
    }
    for (fn_name, line) in color_clones {
        let loc = crate::ast_helpers::format_file_line(path_str, *line);
        findings.push(format!(
            "[!] Code Clone Detected: Scalar-to-Color RGB conversion pattern at {loc} (fn `{fn_name}`)\n  Hint: Delegate RGB channel conversion to `math_commons::math_kernel::colormap` helpers instead of duplicating `* 255` and `as u8` casts."
        ));
    }
    findings
}

pub(super) fn format_swapped_index_findings(
    path_str: &str,
    swapped_calls: &[SwappedIndexCall],
) -> Vec<String> {
    swapped_calls
        .iter()
        .map(|call| {
            let loc = crate::ast_helpers::format_file_line(path_str, call.line);
            let scope = call
                .fn_name
                .as_deref()
                .map_or_else(|| "<module-scope>".to_string(), |f| format!("fn `{f}`"));
            let hint = match call.helper {
                IndexHelper::Flatten2dIndex => {
                    "`math_scalars::flatten_2d_index(x, y, width)` expects `(x, y)` (column first); prefer typed `math_scalars::Grid2DView`/`Grid2DViewMut` (with `GridXY`) or `math_scalars::MatrixView`/`MatrixViewMut` (with `RowCol`) for new code, or use `math_scalars::mat_idx(row, col, ncols)` for `(row, col)` matrices."
                }
                IndexHelper::MatIdx => {
                    "`math_scalars::mat_idx(row, col, ncols)` expects `(row, col)` (row first); prefer typed `math_scalars::MatrixView`/`MatrixViewMut` (with `RowCol`) or `math_scalars::Grid2DView`/`Grid2DViewMut` (with `GridXY`) for new code, or use `math_scalars::flatten_2d_index(x, y, width)` for `(x, y)` grids."
                }
            };
            format!(
                "[!] Swapped 2D Index Arguments: `{}({}, {}, ...)` at {loc} ({scope})\n  Hint: {hint}",
                call.helper.as_str(),
                call.first_arg,
                call.second_arg
            )
        })
        .collect()
}
