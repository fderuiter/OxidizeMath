pub(crate) fn strip_tex_comments(tex: &str) -> String {
    let mut out = String::with_capacity(tex.len());
    for chunk in tex.split_inclusive('\n') {
        let (line, newline) = match chunk.strip_suffix('\n') {
            Some(stripped) => (stripped, "\n"),
            None => (chunk, ""),
        };
        let mut backslashes = 0usize;
        for ch in line.chars() {
            if ch == '\\' {
                backslashes += 1;
                out.push(ch);
            } else if ch == '%' && backslashes.is_multiple_of(2) {
                break;
            } else {
                backslashes = 0;
                out.push(ch);
            }
        }
        out.push_str(newline);
    }
    out
}

pub(crate) fn strip_labels(text: &str) -> String {
    let mut result = String::new();
    let mut i = 0;
    let chars: Vec<char> = text.chars().collect();
    while i < chars.len() {
        let byte_offset: usize = chars[..i].iter().map(|c| c.len_utf8()).sum();
        if text[byte_offset..].starts_with("\\label{") {
            i += 7;
            let mut depth = 1;
            while i < chars.len() && depth > 0 {
                if chars[i] == '{' {
                    depth += 1;
                } else if chars[i] == '}' {
                    depth -= 1;
                }
                i += 1;
            }
            continue;
        }
        result.push(chars[i]);
        i += 1;
    }
    result
}

pub(crate) fn convert_environment(env_name: &str, inner_content: &str) -> String {
    let inner = strip_labels(inner_content).trim().to_string();
    match env_name {
        "equation" | "equation*" | "align" | "align*" | "eqnarray" | "eqnarray*"
        | "displaymath" | "gather" | "gather*" | "multline" | "multline*" | "subequations" => {
            format!("$$\n{inner}\n$$")
        }
        "lemma" | "theorem" | "proof" | "definition" | "corollary" | "proposition" => {
            let title = env_name[0..1].to_uppercase() + &env_name[1..];
            format!("**{title}**\n\n{inner}")
        }
        _ => format!("{inner}\n"),
    }
}

struct EnvSpan<'a> {
    name: &'a str,
    outer_start: usize,
    inner_start: usize,
    inner_end: usize,
}

fn collect_balanced_environments(tex: &str) -> Vec<EnvSpan<'_>> {
    let mut stack: Vec<(&str, usize, usize)> = Vec::new();
    let mut spans = Vec::new();
    let bytes = tex.as_bytes();
    let mut pos = 0usize;

    while pos < bytes.len() {
        if tex[pos..].starts_with("\\begin{") {
            let arg_start = pos + 7;
            if let Some(rel_end) = tex[arg_start..].find('}') {
                let name = &tex[arg_start..arg_start + rel_end];
                let inner_start = arg_start + rel_end + 1;
                stack.push((name, pos, inner_start));
                pos = inner_start;
                continue;
            }
        } else if tex[pos..].starts_with("\\end{") {
            let arg_start = pos + 5;
            if let Some(rel_end) = tex[arg_start..].find('}') {
                let name = &tex[arg_start..arg_start + rel_end];
                if let Some(idx) = stack.iter().rposition(|(open, _, _)| *open == name) {
                    let (env_name, outer_start, inner_start) = stack.remove(idx);
                    stack.truncate(idx);
                    spans.push(EnvSpan {
                        name: env_name,
                        outer_start,
                        inner_start,
                        inner_end: pos,
                    });
                }
                pos = arg_start + rel_end + 1;
                continue;
            }
        }
        let step = tex[pos..].chars().next().map_or(1, char::len_utf8);
        pos += step;
    }
    spans
}

pub(crate) fn extract_label(tex_content: &str, target_label: &str) -> Option<String> {
    let cleaned = strip_tex_comments(tex_content);
    let label_str = format!("\\label{{{target_label}}}");
    let label_pos = cleaned.find(&label_str)?;

    let spans = collect_balanced_environments(&cleaned);
    let enclosing = spans
        .into_iter()
        .filter(|sp| {
            sp.name != "document" && sp.inner_start <= label_pos && label_pos < sp.inner_end
        })
        .max_by_key(|sp| sp.outer_start)?;

    Some(convert_environment(
        enclosing.name,
        &cleaned[enclosing.inner_start..enclosing.inner_end],
    ))
}
