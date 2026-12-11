use syn::spanned::Spanned;

/// Represents a detected inverted-argument call to `flatten_2d_index`.
pub(super) struct SwappedIndexCall {
    pub(super) fn_name: Option<String>,
    pub(super) line: usize,
    pub(super) first_arg: String,
    pub(super) second_arg: String,
}

fn unwrap_ident(expr: &syn::Expr) -> Option<String> {
    match expr {
        syn::Expr::Path(p) => p.path.get_ident().map(ToString::to_string),
        syn::Expr::Paren(p) => unwrap_ident(&p.expr),
        syn::Expr::Cast(c) => unwrap_ident(&c.expr),
        _ => None,
    }
}

fn is_flatten_2d_index_call(call: &syn::ExprCall) -> bool {
    let syn::Expr::Path(p) = &*call.func else {
        return false;
    };
    p.path
        .segments
        .last()
        .is_some_and(|seg| seg.ident == "flatten_2d_index")
}

/// Checks if `call` invokes `flatten_2d_index` with unambiguously inverted coordinate pairs
/// `(y, x)` or `(row, col)`, skipping intentional matrix/grid transpose functions.
pub(super) fn check_swapped_flatten_2d_index(
    call: &syn::ExprCall,
    current_fn: Option<&str>,
) -> Option<SwappedIndexCall> {
    if current_fn.is_some_and(|name| name.contains("transpose")) {
        return None;
    }
    if !is_flatten_2d_index_call(call) || call.args.len() != 3 {
        return None;
    }
    let first = unwrap_ident(&call.args[0])?;
    let second = unwrap_ident(&call.args[1])?;
    let is_swapped = matches!(
        (first.as_str(), second.as_str()),
        ("y", "x") | ("row", "col")
    );
    is_swapped.then(|| SwappedIndexCall {
        fn_name: current_fn.map(ToString::to_string),
        line: call.span().start().line,
        first_arg: first,
        second_arg: second,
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
            "[!] Code Clone Detected: 2D Grid Indexing pattern at {loc} ({scope})\n  Hint: Replace manual `row * width + col` indexing with `math_scalars::flatten_2d_index(x, y, width)` for `(x, y)` grids or `math_scalars::mat_idx(row, col, ncols)` for `(row, col)` matrices."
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
            format!(
                "[!] Swapped 2D Index Arguments: `flatten_2d_index({}, {}, ...)` at {loc} ({scope})\n  Hint: `math_scalars::flatten_2d_index(x, y, width)` expects `(x, y)` (column first); use `flatten_2d_index(x, y, width)` for `(x, y)` grids or `math_scalars::mat_idx(row, col, ncols)` for `(row, col)` matrices.",
                call.first_arg, call.second_arg
            )
        })
        .collect()
}
