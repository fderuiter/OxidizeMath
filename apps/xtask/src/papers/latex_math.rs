//! Bounded pure-Rust LaTeX math to Presentation MathML compiler (zero external dependencies).
//!
//! Modeled on the bounded recursive-descent parser precedent in `egui_plot/src/latex.rs`
//! with explicit byte, recursion-depth, and node budgets.

const MAX_MATH_BYTES: usize = 8_192;
const MAX_MATH_DEPTH: usize = 24;
const MAX_MATH_NODES: usize = 1_024;

struct MathParser<'a> {
    src: &'a str,
    pos: usize,
    nodes_left: usize,
}

impl<'a> MathParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            pos: 0,
            nodes_left: MAX_MATH_NODES,
        }
    }

    fn take_node(&mut self) -> bool {
        if self.nodes_left == 0 {
            return false;
        }
        self.nodes_left -= 1;
        true
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.peek() {
            if ch.is_whitespace() {
                self.bump();
            } else {
                break;
            }
        }
    }

    fn parse_seq(&mut self, depth: usize, stop_brace: bool) -> String {
        if depth > MAX_MATH_DEPTH {
            return String::new();
        }
        let mut out = String::new();
        while self.pos < self.src.len() && self.nodes_left > 0 {
            self.skip_ws();
            let Some(ch) = self.peek() else { break };
            if stop_brace && ch == '}' {
                self.bump();
                break;
            }
            if ch == '&' {
                self.bump();
                out.push_str("<mo>&amp;</mo>");
                continue;
            }
            let atom = self.parse_atom(depth);
            let with_scripts = self.parse_scripts(atom, depth);
            out.push_str(&with_scripts);
        }
        out
    }

    fn parse_scripts(&mut self, base: String, depth: usize) -> String {
        let mut sub: Option<String> = None;
        let mut sup: Option<String> = None;
        for _ in 0..2 {
            self.skip_ws();
            match self.peek() {
                Some('_') if sub.is_none() => {
                    self.bump();
                    sub = Some(self.parse_group_or_atom(depth + 1));
                }
                Some('^') if sup.is_none() => {
                    self.bump();
                    sup = Some(self.parse_group_or_atom(depth + 1));
                }
                _ => break,
            }
        }
        let base_node = if base.is_empty() {
            "<mrow></mrow>".to_string()
        } else {
            base
        };
        match (sub, sup) {
            (Some(b), Some(p)) => format!("<msubsup>{base_node}{b}{p}</msubsup>"),
            (Some(b), None) => format!("<msub>{base_node}{b}</msub>"),
            (None, Some(p)) => format!("<msup>{base_node}{p}</msup>"),
            (None, None) => base_node,
        }
    }

    fn parse_group_or_atom(&mut self, depth: usize) -> String {
        self.skip_ws();
        if self.peek() == Some('{') {
            self.bump();
            let inner = self.parse_seq(depth + 1, true);
            format!("<mrow>{inner}</mrow>")
        } else {
            self.parse_atom(depth + 1)
        }
    }

    fn parse_opt_bracket(&mut self, depth: usize) -> Option<String> {
        self.skip_ws();
        if self.peek() != Some('[') {
            return None;
        }
        self.bump();
        let start = self.pos;
        let mut bracket_depth = 1usize;
        while let Some(ch) = self.bump() {
            if ch == '[' {
                bracket_depth += 1;
            } else if ch == ']' {
                bracket_depth -= 1;
                if bracket_depth == 0 {
                    let slice = &self.src[start..self.pos - 1];
                    let mut sub = MathParser::new(slice);
                    return Some(format!("<mrow>{}</mrow>", sub.parse_seq(depth + 1, false)));
                }
            }
        }
        None
    }

    fn parse_atom(&mut self, depth: usize) -> String {
        if !self.take_node() || depth > MAX_MATH_DEPTH {
            self.bump();
            return String::new();
        }
        let Some(ch) = self.peek() else {
            return String::new();
        };
        match ch {
            '{' => {
                self.bump();
                format!("<mrow>{}</mrow>", self.parse_seq(depth + 1, true))
            }
            '\\' => self.parse_command(depth),
            '0'..='9' => self.parse_number(),
            c if c.is_ascii_alphabetic() => {
                self.bump();
                format!("<mi>{c}</mi>")
            }
            _ => {
                self.bump();
                format!("<mo>{}</mo>", escape_xml_char(ch))
            }
        }
    }

    fn parse_number(&mut self) -> String {
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if ch.is_ascii_digit() || ch == '.' {
                self.bump();
            } else {
                break;
            }
        }
        format!("<mn>{}</mn>", &self.src[start..self.pos])
    }

    fn read_cmd_name(&mut self) -> &'a str {
        let start = self.pos;
        if let Some(ch) = self.peek() {
            if ch.is_ascii_alphabetic() {
                while let Some(c) = self.peek() {
                    if c.is_ascii_alphabetic() {
                        self.bump();
                    } else {
                        break;
                    }
                }
            } else {
                self.bump();
            }
        }
        &self.src[start..self.pos]
    }

    fn parse_command(&mut self, depth: usize) -> String {
        self.bump(); // consume '\'
        let cmd = self.read_cmd_name();
        match cmd {
            "frac" | "dfrac" | "tfrac" => {
                let num = self.parse_group_or_atom(depth + 1);
                let den = self.parse_group_or_atom(depth + 1);
                format!("<mfrac>{num}{den}</mfrac>")
            }
            "sqrt" => {
                let idx = self.parse_opt_bracket(depth + 1);
                let body = self.parse_group_or_atom(depth + 1);
                match idx {
                    Some(n) => format!("<mroot>{body}{n}</mroot>"),
                    None => format!("<msqrt>{body}</msqrt>"),
                }
            }
            "text" | "textrm" | "mbox" | "operatorname" => {
                let raw = self.read_raw_brace_text();
                format!("<mtext>{}</mtext>", escape_xml(&raw))
            }
            "mathrm" | "mathbf" | "boldsymbol" | "mathcal" | "mathbb" | "mathsf" | "mathit" => {
                let variant = match cmd {
                    "mathrm" => "normal",
                    "mathbf" | "boldsymbol" => "bold",
                    "mathcal" => "script",
                    "mathbb" => "double-struck",
                    "mathsf" => "sans-serif",
                    _ => "italic",
                };
                let inner = self.parse_group_or_atom(depth + 1);
                format!("<mstyle mathvariant=\"{variant}\">{inner}</mstyle>")
            }
            "hat" | "bar" | "overline" | "tilde" | "vec" | "dot" | "ddot" => {
                let base = self.parse_group_or_atom(depth + 1);
                let accent = match cmd {
                    "hat" => "^",
                    "bar" | "overline" => "&#xAF;",
                    "tilde" => "~",
                    "vec" => "&#x2192;",
                    "dot" => "&#x2D9;",
                    _ => "&#xA8;",
                };
                format!("<mover accent=\"true\">{base}<mo>{accent}</mo></mover>")
            }
            "left" | "right" | "big" | "Big" | "bigg" | "Bigg" => self.parse_delimiter(),
            "begin" => self.parse_math_env(depth),
            "\\" => "<mspace linebreak=\"newline\"/>".to_string(),
            "," | ";" | ":" | "!" | " " | "quad" | "qquad" => {
                "<mspace width=\"0.25em\"/>".to_string()
            }
            "{" | "}" | "%" | "_" | "$" | "#" | "&" => format!("<mo>{}</mo>", escape_xml(cmd)),
            _ => map_latex_symbol(cmd),
        }
    }

    fn parse_delimiter(&mut self) -> String {
        self.skip_ws();
        match self.peek() {
            Some('.') => {
                self.bump();
                String::new()
            }
            Some('\\') => {
                self.bump();
                let name = self.read_cmd_name();
                map_latex_symbol(name)
            }
            Some(ch) => {
                self.bump();
                format!("<mo stretchy=\"true\">{}</mo>", escape_xml_char(ch))
            }
            None => String::new(),
        }
    }

    fn read_raw_brace_text(&mut self) -> String {
        self.skip_ws();
        if self.peek() != Some('{') {
            return String::new();
        }
        self.bump();
        let start = self.pos;
        let mut depth = 1usize;
        while let Some(ch) = self.bump() {
            if ch == '{' {
                depth += 1;
            } else if ch == '}' {
                depth -= 1;
                if depth == 0 {
                    return self.src[start..self.pos - 1].to_string();
                }
            }
        }
        self.src[start..].to_string()
    }

    fn parse_math_env(&mut self, depth: usize) -> String {
        let env = self.read_raw_brace_text();
        let end_tag = format!("\\end{{{env}}}");
        let body_start = self.pos;
        let body = if let Some(rel_end) = self.rest().find(&end_tag) {
            let slice = &self.src[body_start..body_start + rel_end];
            self.pos = body_start + rel_end + end_tag.len();
            slice
        } else {
            self.pos = self.src.len();
            &self.src[body_start..]
        };
        let (open, close) = match env.as_str() {
            "pmatrix" => ("(", ")"),
            "bmatrix" => ("[", "]"),
            "vmatrix" => ("|", "|"),
            "Bmatrix" => ("{", "}"),
            "cases" => ("{", ""),
            _ => ("", ""),
        };
        let mut table = String::from("<mtable>");
        for row in body.split("\\\\") {
            let trimmed = row.trim();
            if trimmed.is_empty() {
                continue;
            }
            table.push_str("<mtr>");
            for cell in trimmed.split('&') {
                let mut sub = MathParser::new(cell.trim());
                let cell_ml = sub.parse_seq(depth + 1, false);
                table.push_str("<mtd>");
                table.push_str(&cell_ml);
                table.push_str("</mtd>");
            }
            table.push_str("</mtr>");
        }
        table.push_str("</mtable>");
        if open.is_empty() && close.is_empty() {
            table
        } else {
            format!(
                "<mrow><mo stretchy=\"true\">{}</mo>{table}<mo stretchy=\"true\">{}</mo></mrow>",
                escape_xml(open),
                escape_xml(close)
            )
        }
    }
}

fn map_latex_symbol(cmd: &str) -> String {
    if let Some(ident) = lookup_greek_or_ident(cmd) {
        return format!("<mi>{ident}</mi>");
    }
    if let Some(op) = lookup_operator(cmd) {
        return format!("<mo>{op}</mo>");
    }
    if matches!(
        cmd,
        "sin"
            | "cos"
            | "tan"
            | "exp"
            | "log"
            | "ln"
            | "lim"
            | "sup"
            | "inf"
            | "min"
            | "max"
            | "det"
            | "tr"
            | "arg"
            | "dim"
            | "ker"
            | "mod"
            | "gcd"
            | "Pr"
            | "Var"
            | "Cov"
    ) {
        return format!("<mi mathvariant=\"normal\">{cmd}</mi>");
    }
    format!("<mtext>\\{}</mtext>", escape_xml(cmd))
}

#[path = "latex_math_symbols.rs"]
mod symbols;
use symbols::{lookup_greek_or_ident, lookup_operator};

fn escape_xml_char(ch: char) -> String {
    match ch {
        '&' => "&amp;".to_string(),
        '<' => "&lt;".to_string(),
        '>' => "&gt;".to_string(),
        '"' => "&quot;".to_string(),
        '\'' => "&#39;".to_string(),
        _ => ch.to_string(),
    }
}

fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

/// Compiles a bounded LaTeX math expression into Presentation MathML (`<math ...>`).
pub(super) fn render_mathml(latex: &str, display_block: bool) -> String {
    let trimmed = latex.trim();
    let display_attr = if display_block { "block" } else { "inline" };
    if trimmed.len() > MAX_MATH_BYTES {
        return format!(
            "<math xmlns=\"http://www.w3.org/1998/Math/MathML\" display=\"{display_attr}\"><mtext>{}</mtext></math>",
            escape_xml(&trimmed[..MAX_MATH_BYTES.min(trimmed.len())])
        );
    }
    let mut parser = MathParser::new(trimmed);
    let inner = parser.parse_seq(0, false);
    format!(
        "<math xmlns=\"http://www.w3.org/1998/Math/MathML\" display=\"{display_attr}\"><mrow>{inner}</mrow></math>"
    )
}
