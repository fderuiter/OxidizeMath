use proc_macro2::Span;
use std::fs;
use std::path::Path;
use syn::spanned::Spanned;
use syn::visit::Visit;

pub(crate) fn extract_type_ident(ty: &syn::Type) -> Option<String> {
    match ty {
        syn::Type::Path(tp) if tp.qself.is_none() => {
            tp.path.segments.last().map(|s| s.ident.to_string())
        }
        syn::Type::Paren(p) => extract_type_ident(&p.elem),
        syn::Type::Group(g) => extract_type_ident(&g.elem),
        syn::Type::Reference(r) => extract_type_ident(&r.elem),
        _ => None,
    }
}

fn unwrap_expr(mut expr: &syn::Expr) -> &syn::Expr {
    loop {
        match expr {
            syn::Expr::Paren(p) => expr = &p.expr,
            syn::Expr::Group(g) => expr = &g.expr,
            other => return other,
        }
    }
}

fn read_source_file(path: &Path) -> Option<String> {
    if let Ok(src) = fs::read_to_string(path) {
        return Some(src);
    }
    let manifest_dir = std::env::var_os("CARGO_MANIFEST_DIR")?;
    let mut dir = Path::new(&manifest_dir);
    loop {
        if let Ok(src) = fs::read_to_string(dir.join(path)) {
            return Some(src);
        }
        dir = dir.parent()?;
    }
}

fn byte_cutoff_at_line_col(src: &str, target_line: usize, target_col: usize) -> usize {
    if target_line == 0 {
        return src.len();
    }
    let mut line_start = 0usize;
    for _ in 1..target_line {
        let Some(rel_nl) = src[line_start..].find('\n') else {
            return src.len();
        };
        line_start += rel_nl + 1;
    }
    let line_end = src[line_start..]
        .find('\n')
        .map_or(src.len(), |rel| line_start + rel);
    if target_col <= 1 {
        return line_start;
    }
    src[line_start..line_end]
        .char_indices()
        .nth(target_col - 1)
        .map_or(line_end, |(off, _)| line_start + off)
}

fn skip_comment(s: &str, pos: usize) -> Option<usize> {
    if s[pos..].starts_with("//") {
        return Some(s[pos..].find('\n').map_or(s.len(), |rel| pos + rel + 1));
    }
    if s[pos..].starts_with("/*") {
        let mut cur = pos + 2;
        let mut depth = 1usize;
        while cur < s.len() && depth > 0 {
            if s[cur..].starts_with("/*") {
                depth += 1;
                cur += 2;
            } else if s[cur..].starts_with("*/") {
                depth -= 1;
                cur += 2;
            } else {
                cur += s[cur..].chars().next().map_or(1, char::len_utf8);
            }
        }
        return Some(cur);
    }
    None
}

fn skip_raw_string(s: &str, pos: usize) -> Option<usize> {
    let rest = &s[pos..];
    let after_prefix = if let Some(r) = rest.strip_prefix("br").or_else(|| rest.strip_prefix("cr"))
    {
        r
    } else {
        rest.strip_prefix('r')?
    };
    let hashes = after_prefix.bytes().take_while(|&b| b == b'#').count();
    let after_hashes = &after_prefix[hashes..];
    if !after_hashes.starts_with('"') {
        return None;
    }
    let body_start = s.len() - after_hashes.len() + 1;
    let closing = format!("\"{}", "#".repeat(hashes));
    let end = s[body_start..]
        .find(&closing)
        .map_or(s.len(), |rel| body_start + rel + closing.len());
    Some(end)
}

fn skip_quoted_string(s: &str, quote_pos: usize) -> usize {
    let mut cur = quote_pos + 1;
    while cur < s.len() {
        let ch = s[cur..].chars().next().unwrap_or('"');
        cur += ch.len_utf8();
        if ch == '\\' && cur < s.len() {
            cur += s[cur..].chars().next().map_or(1, char::len_utf8);
        } else if ch == '"' {
            break;
        }
    }
    cur
}

fn skip_char_or_lifetime(s: &str, quote_pos: usize) -> usize {
    let after = &s[quote_pos + 1..];
    if after.starts_with('\\') {
        let mut cur = quote_pos + 2;
        if cur < s.len() {
            cur += s[cur..].chars().next().map_or(1, char::len_utf8);
        }
        while cur < s.len() {
            let ch = s[cur..].chars().next().unwrap_or('\'');
            cur += ch.len_utf8();
            if ch == '\'' {
                break;
            }
        }
        return cur;
    }
    if let Some(first) = after.chars().next()
        && after[first.len_utf8()..].starts_with('\'')
    {
        return quote_pos + 1 + first.len_utf8() + 1;
    }
    quote_pos + 1
}

fn skip_literal(s: &str, pos: usize) -> Option<(usize, bool)> {
    if let Some(end) = skip_raw_string(s, pos) {
        return Some((end, true));
    }
    let rest = &s[pos..];
    if rest.starts_with('"') {
        return Some((skip_quoted_string(s, pos), true));
    }
    if (rest.starts_with("b\"") || rest.starts_with("c\"")) && pos + 1 < s.len() {
        return Some((skip_quoted_string(s, pos + 1), true));
    }
    if rest.starts_with("b'") && pos + 1 < s.len() {
        return Some((skip_char_or_lifetime(s, pos + 1), true));
    }
    if rest.starts_with('\'') {
        let end = skip_char_or_lifetime(s, pos);
        return Some((end, end > pos + 1));
    }
    None
}

fn handle_open_brace(
    prefix: &str,
    brace_pos: usize,
    brace_stack: &mut Vec<Option<String>>,
    impl_starts: &mut Vec<Option<usize>>,
) {
    let depth = brace_stack.len();
    let mut pushed = None;
    if let Some(start) = impl_starts[depth] {
        let candidate = format!("{} {{}}", &prefix[start..brace_pos]);
        if let Ok(item_impl) = syn::parse_str::<syn::ItemImpl>(&candidate) {
            impl_starts[depth] = None;
            pushed = extract_type_ident(&item_impl.self_ty);
        }
    }
    brace_stack.push(pushed);
    impl_starts.push(None);
}

fn handle_punct_token(
    prefix: &str,
    pos: usize,
    ch: char,
    brace_stack: &mut Vec<Option<String>>,
    impl_starts: &mut Vec<Option<usize>>,
) -> bool {
    match ch {
        '{' => {
            handle_open_brace(prefix, pos, brace_stack, impl_starts);
            true
        }
        '}' => {
            if brace_stack.pop().is_some() {
                impl_starts.pop();
            } else if let Some(slot) = impl_starts.last_mut() {
                *slot = None;
            }
            true
        }
        ';' => {
            if let Some(slot) = impl_starts.last_mut() {
                *slot = None;
            }
            true
        }
        ']' => true,
        _ => false,
    }
}

pub(crate) fn find_enclosing_impls_in_source(
    src: &str,
    target_line: usize,
    target_col: usize,
) -> Vec<String> {
    let prefix = &src[..byte_cutoff_at_line_col(src, target_line, target_col)];
    let mut brace_stack: Vec<Option<String>> = Vec::new();
    let mut impl_starts: Vec<Option<usize>> = vec![None];
    let mut can_start_impl = true;
    let mut pos = 0usize;

    while pos < prefix.len() {
        let ch = prefix[pos..].chars().next().unwrap_or(' ');
        if ch.is_whitespace() {
            pos += ch.len_utf8();
        } else if let Some(next) = skip_comment(prefix, pos) {
            pos = next;
        } else if let Some((next, was_lit)) = skip_literal(prefix, pos) {
            if was_lit {
                can_start_impl = false;
            }
            pos = next;
        } else if ch.is_ascii_alphabetic() || ch == '_' {
            let start = pos;
            while let Some(c) = prefix[pos..].chars().next() {
                if c.is_ascii_alphanumeric() || c == '_' {
                    pos += c.len_utf8();
                } else {
                    break;
                }
            }
            let ident = &prefix[start..pos];
            if ident == "impl" && can_start_impl {
                impl_starts[brace_stack.len()].get_or_insert(start);
                can_start_impl = false;
            } else if ident != "unsafe" && ident != "default" {
                can_start_impl = false;
            }
        } else {
            can_start_impl =
                handle_punct_token(prefix, pos, ch, &mut brace_stack, &mut impl_starts);
            pos += ch.len_utf8();
        }
    }

    let mut out = Vec::new();
    for ty in brace_stack.into_iter().flatten() {
        if !out.contains(&ty) {
            out.push(ty);
        }
    }
    out
}

pub(crate) fn resolve_enclosing_impl_self_types(
    file_loc: Option<(&Path, usize, usize)>,
) -> Vec<String> {
    let Some((path, target_line, target_col)) = file_loc else {
        return Vec::new();
    };
    let Some(src) = read_source_file(path) else {
        return Vec::new();
    };
    find_enclosing_impls_in_source(&src, target_line, target_col)
}

pub(crate) struct DeepAstVisitor {
    pub(crate) statements: usize,
    pub(crate) direct_recursion: Option<Span>,
    pub(crate) function_name: String,
    pub(crate) self_types: Vec<String>,
}

impl DeepAstVisitor {
    fn matches_self_type(&self, ident: &syn::Ident) -> bool {
        ident == "Self" || self.self_types.iter().any(|name| ident == name)
    }

    fn matches_qself_target(&self, qself: &syn::QSelf, expr_path: &syn::ExprPath) -> bool {
        let Some(ty_name) = extract_type_ident(&qself.ty) else {
            return false;
        };
        let is_self_ty = ty_name == "Self" || self.self_types.iter().any(|t| t == &ty_name);
        if !is_self_ty {
            return false;
        }
        let segs = &expr_path.path.segments;
        if qself.as_token.is_none() {
            qself.position == 0 && segs.len() == 1 && segs[0].ident == self.function_name
        } else {
            segs.len() == qself.position + 1 && segs[qself.position].ident == self.function_name
        }
    }

    fn is_direct_call_path(&self, expr_path: &syn::ExprPath) -> bool {
        if let Some(ref qself) = expr_path.qself {
            return self.matches_qself_target(qself, expr_path);
        }
        let segs = &expr_path.path.segments;
        if expr_path.path.leading_colon.is_none() && segs.len() == 1 {
            return segs[0].ident == self.function_name;
        }
        if expr_path.path.leading_colon.is_none() && segs.len() == 2 && segs[0].ident == "self" {
            return segs[1].ident == self.function_name;
        }
        if segs.len() >= 2 && segs.last().is_some_and(|s| s.ident == self.function_name) {
            let prefix_ok = segs
                .iter()
                .take(segs.len() - 2)
                .all(|s| s.ident == "self" || s.ident == "super" || s.ident == "crate");
            let owner = &segs[segs.len() - 2].ident;
            return prefix_ok && self.matches_self_type(owner);
        }
        false
    }
}

impl<'ast> Visit<'ast> for DeepAstVisitor {
    fn visit_stmt(&mut self, node: &'ast syn::Stmt) {
        let is_unnamed_const =
            matches!(node, syn::Stmt::Item(syn::Item::Const(c)) if c.ident == "_");
        if !is_unnamed_const {
            self.statements += 1;
        }
        syn::visit::visit_stmt(self, node);
    }

    fn visit_item_impl(&mut self, node: &'ast syn::ItemImpl) {
        let added = extract_type_ident(&node.self_ty).filter(|n| !self.self_types.contains(n));
        if let Some(ref name) = added {
            self.self_types.push(name.clone());
        }
        syn::visit::visit_item_impl(self, node);
        if added.is_some() {
            self.self_types.pop();
        }
    }

    fn visit_expr_call(&mut self, node: &'ast syn::ExprCall) {
        if self.direct_recursion.is_none()
            && let syn::Expr::Path(expr_path) = unwrap_expr(&node.func)
            && self.is_direct_call_path(expr_path)
        {
            self.direct_recursion = Some(node.span());
        }
        syn::visit::visit_expr_call(self, node);
    }

    fn visit_expr_method_call(&mut self, node: &'ast syn::ExprMethodCall) {
        if self.direct_recursion.is_none()
            && node.method == self.function_name
            && let syn::Expr::Path(expr_path) = unwrap_expr(&node.receiver)
            && expr_path.qself.is_none()
            && expr_path.path.is_ident("self")
        {
            self.direct_recursion = Some(node.span());
        }
        syn::visit::visit_expr_method_call(self, node);
    }
}
