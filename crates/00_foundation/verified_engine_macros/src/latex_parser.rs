#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MathOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

fn is_math_env(name: &str) -> bool {
    matches!(
        name,
        "equation"
            | "equation*"
            | "align"
            | "align*"
            | "gather"
            | "gather*"
            | "multline"
            | "multline*"
            | "eqnarray"
            | "eqnarray*"
            | "displaymath"
            | "math"
            | "subequations"
    )
}

fn is_bound_operator(cmd: &str) -> bool {
    matches!(
        cmd,
        "sum"
            | "prod"
            | "coprod"
            | "int"
            | "iint"
            | "iiint"
            | "iiiint"
            | "oint"
            | "lim"
            | "limsup"
            | "liminf"
            | "bigcup"
            | "bigcap"
            | "bigoplus"
            | "bigotimes"
            | "sup"
            | "inf"
            | "max"
            | "min"
    )
}

fn is_text_group_cmd(cmd: &str) -> bool {
    matches!(
        cmd,
        "begin"
            | "end"
            | "text"
            | "textrm"
            | "textbf"
            | "textit"
            | "texttt"
            | "mathrm"
            | "mathbf"
            | "mathsf"
            | "mathtt"
            | "mbox"
            | "hbox"
            | "label"
            | "ref"
            | "eqref"
            | "cite"
    )
}

fn skip_whitespace(s: &str, pos: &mut usize) {
    while let Some(ch) = s[*pos..].chars().next() {
        if ch.is_whitespace() {
            *pos += ch.len_utf8();
        } else {
            break;
        }
    }
}

fn skip_braced_group(s: &str, pos: &mut usize) {
    if !s[*pos..].starts_with('{') {
        return;
    }
    *pos += 1;
    let mut depth = 1usize;
    while *pos < s.len() && depth > 0 {
        let ch = s[*pos..].chars().next().unwrap_or('}');
        *pos += ch.len_utf8();
        if ch == '\\' && *pos < s.len() {
            let escaped = s[*pos..].chars().next().unwrap_or(' ');
            *pos += escaped.len_utf8();
        } else if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
        }
    }
}

fn read_command<'a>(s: &'a str, pos: &mut usize) -> &'a str {
    let start = *pos;
    while let Some(ch) = s[*pos..].chars().next() {
        if ch.is_ascii_alphabetic() {
            *pos += ch.len_utf8();
        } else {
            break;
        }
    }
    &s[start..*pos]
}

fn skip_operator_bounds(s: &str, pos: &mut usize) {
    loop {
        let saved = *pos;
        skip_whitespace(s, pos);
        if s[*pos..].starts_with("\\limits") || s[*pos..].starts_with("\\nolimits") {
            *pos += 1;
            let _ = read_command(s, pos);
            continue;
        }
        let Some(marker) = s[*pos..].chars().next() else {
            break;
        };
        if marker != '_' && marker != '^' {
            *pos = saved;
            break;
        }
        *pos += 1;
        skip_whitespace(s, pos);
        if s[*pos..].starts_with('{') {
            skip_braced_group(s, pos);
        } else if s[*pos..].starts_with('\\') {
            *pos += 1;
            let cmd = read_command(s, pos);
            if cmd.is_empty() && *pos < s.len() {
                *pos += s[*pos..].chars().next().map_or(1, char::len_utf8);
            }
        } else if let Some(ch) = s[*pos..].chars().next() {
            *pos += ch.len_utf8();
        }
    }
}

fn skip_script_modifier(s: &str, pos: &mut usize) -> bool {
    let mut peek = *pos;
    skip_whitespace(s, &mut peek);
    for prefix in [
        "{*}",
        "{\\ast}",
        "*",
        "\\ast",
        "{\\prime}",
        "\\prime",
        "{\\dagger}",
        "\\dagger",
        "{\\top}",
        "\\top",
    ] {
        if s[peek..].starts_with(prefix) {
            *pos = peek + prefix.len();
            return true;
        }
    }
    false
}

fn scan_math_segment(segment: &str, ops: &mut Vec<MathOp>) {
    let mut pos = 0usize;
    while pos < segment.len() {
        let ch = segment[pos..].chars().next().unwrap_or(' ');
        pos += ch.len_utf8();
        match ch {
            '+' => ops.push(MathOp::Add),
            '-' => ops.push(MathOp::Sub),
            '*' => ops.push(MathOp::Mul),
            '/' => ops.push(MathOp::Div),
            '^' => {
                if !skip_script_modifier(segment, &mut pos) {
                    ops.push(MathOp::Pow);
                }
            }
            '_' => {
                let _ = skip_script_modifier(segment, &mut pos);
            }
            '\\' => {
                let cmd = read_command(segment, &mut pos);
                if cmd.is_empty() {
                    if pos < segment.len() {
                        pos += segment[pos..].chars().next().map_or(1, char::len_utf8);
                    }
                    continue;
                }
                match cmd {
                    "frac" | "dfrac" | "tfrac" => ops.push(MathOp::Div),
                    "times" | "cdot" => ops.push(MathOp::Mul),
                    "sqrt" | "exp" => ops.push(MathOp::Pow),
                    _ if is_bound_operator(cmd) => skip_operator_bounds(segment, &mut pos),
                    _ if is_text_group_cmd(cmd) => {
                        skip_whitespace(segment, &mut pos);
                        skip_braced_group(segment, &mut pos);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
}

fn take_single_dollar_segment(latex: &str, start: usize) -> (&str, usize) {
    let mut cursor = start;
    while cursor < latex.len() {
        if latex[cursor..].starts_with('\\') {
            cursor += 1;
            cursor += latex[cursor..].chars().next().map_or(1, char::len_utf8);
        } else if latex[cursor..].starts_with('$') {
            break;
        } else {
            cursor += latex[cursor..].chars().next().map_or(1, char::len_utf8);
        }
    }
    (&latex[start..cursor], (cursor + 1).min(latex.len()))
}

fn extract_math_segments(latex: &str) -> Vec<&str> {
    let mut segments = Vec::new();
    let mut pos = 0usize;

    while pos < latex.len() {
        if latex[pos..].starts_with("$$") {
            let start = pos + 2;
            let end = latex[start..]
                .find("$$")
                .map_or(latex.len(), |rel| start + rel);
            segments.push(&latex[start..end]);
            pos = (end + 2).min(latex.len());
        } else if latex[pos..].starts_with('$') {
            let (seg, next_pos) = take_single_dollar_segment(latex, pos + 1);
            segments.push(seg);
            pos = next_pos;
        } else if latex[pos..].starts_with("\\[") {
            let start = pos + 2;
            let end = latex[start..]
                .find("\\]")
                .map_or(latex.len(), |rel| start + rel);
            segments.push(&latex[start..end]);
            pos = (end + 2).min(latex.len());
        } else if latex[pos..].starts_with("\\(") {
            let start = pos + 2;
            let end = latex[start..]
                .find("\\)")
                .map_or(latex.len(), |rel| start + rel);
            segments.push(&latex[start..end]);
            pos = (end + 2).min(latex.len());
        } else if latex[pos..].starts_with("\\begin{") {
            let name_start = pos + 7;
            if let Some(rel_brace) = latex[name_start..].find('}') {
                let env_name = &latex[name_start..name_start + rel_brace];
                let inner_start = name_start + rel_brace + 1;
                if is_math_env(env_name) {
                    let end_tag = format!("\\end{{{env_name}}}");
                    let inner_end = latex[inner_start..]
                        .find(&end_tag)
                        .map_or(latex.len(), |rel| inner_start + rel);
                    segments.push(&latex[inner_start..inner_end]);
                    pos = (inner_end + end_tag.len()).min(latex.len());
                    continue;
                }
            }
            pos += 7;
        } else if latex[pos..].starts_with('\\') {
            pos += 1;
            pos += latex[pos..].chars().next().map_or(1, char::len_utf8);
        } else {
            pos += latex[pos..].chars().next().map_or(1, char::len_utf8);
        }
    }
    segments
}

pub fn parse_latex_math(latex: &str) -> Vec<MathOp> {
    let mut ops = Vec::new();
    for segment in extract_math_segments(latex) {
        scan_math_segment(segment, &mut ops);
    }
    ops
}

#[cfg(test)]
mod tests {
    use super::{MathOp, parse_latex_math};

    #[test]
    fn test_parse_ascii_operators_in_math_delimiters() {
        let ops = parse_latex_math("$a + b - c * d / e ^ 2$");
        assert_eq!(
            ops,
            vec![
                MathOp::Add,
                MathOp::Sub,
                MathOp::Mul,
                MathOp::Div,
                MathOp::Pow,
            ]
        );
    }

    #[test]
    fn test_parse_latex_commands_before_alphabetic_fallback() {
        let ops = parse_latex_math(r"$$\frac{\hat{f}_{FFT} \cdot c \times T_c}{2 B}$$");
        assert_eq!(ops, vec![MathOp::Div, MathOp::Mul, MathOp::Mul]);
    }

    #[test]
    fn test_ignores_prose_hyphens_and_operator_bounds() {
        let ops = parse_latex_math(
            r"**Theorem** For every non-negative step-by-step sequence $\sum_{n=0}^{N-1} \int_{0}^{\infty} \lim_{k \to \infty} \prod_{j=1}^{m} \left( \alpha x_n \right)$",
        );
        assert!(ops.is_empty());
        assert!(parse_latex_math("non-negative prose without math delimiters").is_empty());
        assert!(parse_latex_math("$2 B R = 42$").is_empty());
        assert!(parse_latex_math("").is_empty());
    }
}
