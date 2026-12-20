//! Bounded recursive-descent LaTeX math parser parameterized by [`ParseBudget`].

use crate::ast::{
    LatexParseError, MathAccent, MathDelimiter, MathNode, MathSpace, MathStyle, ParseBudget,
    SymbolCategory,
};
use crate::delims::{find_matching_right, read_delimiter, upgrade_tall_plain_delimiters};
use crate::env::{process_begin_command, process_stray_end_command};
use crate::scanner::{
    read_command, read_group_arg, read_opt_bracket_arg, read_required_group_or_atom,
    read_script_arg, skip_whitespace,
};
use crate::symbols::{
    accent_kind_from_cmd, is_delimiter_size_prefix, is_upright_function, lookup_symbol,
    resolve_text_escapes, style_from_cmd,
};

/// Parses a LaTeX math expression into a GUI-free [`MathNode`] using [`ParseBudget::UI`].
///
/// # Errors
///
/// Returns [`LatexParseError`] when byte, recursion-depth, or node budgets are exceeded
/// or when syntax is malformed.
pub fn parse_latex(input: &str) -> Result<MathNode, LatexParseError> {
    parse_latex_with_budget(input, ParseBudget::UI)
}

/// Parses a LaTeX math expression into a GUI-free [`MathNode`] with explicit [`ParseBudget`].
///
/// # Examples
///
/// ```
/// use latex_math::{MathNode, ParseBudget, parse_latex_with_budget};
///
/// let node = parse_latex_with_budget(r"\sqrt[3]{x + 1}", ParseBudget::PAPER)
///     .expect("valid nth root");
/// assert!(matches!(node, MathNode::Root { index: Some(_), .. }));
/// ```
///
/// # Errors
///
/// Returns [`LatexParseError`] when byte, recursion-depth, or node budgets are exceeded
/// or when syntax is malformed.
pub fn parse_latex_with_budget(
    input: &str,
    budget: ParseBudget,
) -> Result<MathNode, LatexParseError> {
    if input.len() > budget.max_bytes {
        return Err(LatexParseError::InputTooLong);
    }
    let mut parser = Parser {
        budget,
        remaining_nodes: budget.max_nodes,
    };
    parser.parse_bounded(input, 0)
}

pub(crate) struct Parser {
    pub budget: ParseBudget,
    pub remaining_nodes: usize,
}

impl Parser {
    pub(crate) fn consume_node(&mut self) -> Result<(), LatexParseError> {
        if self.remaining_nodes == 0 {
            return Err(LatexParseError::NodeBudgetExceeded);
        }
        self.remaining_nodes -= 1;
        Ok(())
    }

    pub(crate) fn parse_bounded(
        &mut self,
        text: &str,
        depth: usize,
    ) -> Result<MathNode, LatexParseError> {
        if text.len() > self.budget.max_bytes {
            return Err(LatexParseError::InputTooLong);
        }
        if depth > self.budget.max_depth {
            return Err(LatexParseError::DepthLimitExceeded);
        }
        if text.is_empty() {
            self.consume_node()?;
            return Ok(MathNode::Row(Vec::new()));
        }
        let nodes = self.parse_expr_nodes(text, depth)?;
        self.simplify_nodes(nodes)
    }

    fn simplify_nodes(&mut self, nodes: Vec<MathNode>) -> Result<MathNode, LatexParseError> {
        if nodes.len() == 1 {
            Ok(nodes.into_iter().next().unwrap())
        } else {
            self.consume_node()?;
            Ok(MathNode::Row(nodes))
        }
    }

    fn parse_expr_nodes(
        &mut self,
        expr: &str,
        depth: usize,
    ) -> Result<Vec<MathNode>, LatexParseError> {
        if depth > self.budget.max_depth {
            return Err(LatexParseError::DepthLimitExceeded);
        }
        let chars: Vec<char> = expr.chars().collect();
        let (mut i, len) = (0, chars.len());
        let mut nodes = Vec::new();

        while i < len {
            let c = chars[i];
            if c == '^' || c == '_' {
                let is_sup = c == '^';
                let (script_str, next_i) = read_script_arg(&chars, i + 1)?;
                i = next_i;
                let snode = self.parse_bounded(&script_str, depth + 1)?;
                self.attach_script(&mut nodes, snode, is_sup)?;
            } else if c == '\\' {
                let (cmd, next_i) = read_command(&chars, i + 1)?;
                i = next_i;
                self.process_command(&cmd, &chars, &mut i, depth, &mut nodes)?;
            } else if c == '{' {
                let (group_str, next_i) = read_group_arg(&chars, i + 1)?;
                i = next_i;
                let gnode = self.parse_bounded(&group_str, depth + 1)?;
                nodes.push(gnode);
            } else if c == '}' {
                return Err(LatexParseError::SyntaxError);
            } else if c == '&' {
                i += 1;
            } else if c.is_whitespace() {
                self.consume_node()?;
                nodes.push(MathNode::Space(MathSpace::AsciiSpace));
                i += 1;
            } else {
                self.consume_atom_token(&chars, &mut i, &mut nodes)?;
            }
        }
        Ok(upgrade_tall_plain_delimiters(nodes, self.budget.max_depth))
    }

    fn consume_atom_token(
        &mut self,
        chars: &[char],
        i: &mut usize,
        nodes: &mut Vec<MathNode>,
    ) -> Result<(), LatexParseError> {
        let c = chars[*i];
        if c.is_ascii_alphabetic() {
            let start = *i;
            while *i < chars.len() && chars[*i].is_ascii_alphabetic() {
                *i += 1;
            }
            let word: String = chars[start..*i].iter().collect();
            self.consume_node()?;
            nodes.push(MathNode::Ident(word));
        } else if c.is_ascii_digit() {
            let start = *i;
            while *i < chars.len() && (chars[*i].is_ascii_digit() || chars[*i] == '.') {
                *i += 1;
            }
            let num: String = chars[start..*i].iter().collect();
            self.consume_node()?;
            nodes.push(MathNode::Number(num));
        } else {
            self.consume_node()?;
            nodes.push(MathNode::Operator(c.to_string()));
            *i += 1;
        }
        Ok(())
    }

    fn attach_script(
        &mut self,
        nodes: &mut Vec<MathNode>,
        script_node: MathNode,
        is_sup: bool,
    ) -> Result<(), LatexParseError> {
        let prev = nodes.pop();
        let (sup_val, sub_val) = if is_sup {
            (Some(Box::new(script_node)), None)
        } else {
            (None, Some(Box::new(script_node)))
        };
        match prev {
            Some(MathNode::Script { base, sup, sub }) => {
                nodes.push(MathNode::Script {
                    base,
                    sup: if is_sup { sup_val } else { sup },
                    sub: if !is_sup { sub_val } else { sub },
                });
            }
            Some(b) => {
                self.consume_node()?;
                nodes.push(MathNode::Script {
                    base: Some(Box::new(b)),
                    sup: sup_val,
                    sub: sub_val,
                });
            }
            None => {
                self.consume_node()?;
                nodes.push(MathNode::Script {
                    base: None,
                    sup: sup_val,
                    sub: sub_val,
                });
            }
        }
        Ok(())
    }

    fn process_command(
        &mut self,
        cmd: &str,
        chars: &[char],
        i: &mut usize,
        depth: usize,
        nodes: &mut Vec<MathNode>,
    ) -> Result<(), LatexParseError> {
        if cmd == "sqrt" {
            return self.process_sqrt(chars, i, depth, nodes);
        }
        if let Some(entry) = lookup_symbol(cmd) {
            self.consume_node()?;
            nodes.push(MathNode::Symbol {
                text: entry.unicode.to_string(),
                category: entry.category,
            });
            return Ok(());
        }
        if let Some(kind) = accent_kind_from_cmd(cmd) {
            return self.process_accent(kind, chars, i, depth, nodes);
        }
        if is_upright_function(cmd) {
            self.consume_node()?;
            nodes.push(MathNode::Symbol {
                text: cmd.to_string(),
                category: SymbolCategory::UprightFunction,
            });
            return Ok(());
        }
        if let Some(style) = style_from_cmd(cmd) {
            return self.process_style(style, chars, i, depth, nodes);
        }
        self.process_structural_command(cmd, chars, i, depth, nodes)
    }

    fn process_structural_command(
        &mut self,
        cmd: &str,
        chars: &[char],
        i: &mut usize,
        depth: usize,
        nodes: &mut Vec<MathNode>,
    ) -> Result<(), LatexParseError> {
        match cmd {
            "begin" => process_begin_command(self, chars, i, depth, nodes),
            "end" => process_stray_end_command(chars, i),
            "text" | "textrm" | "mbox" | "operatorname" => self.process_text(chars, i, nodes),
            "left" => self.process_left(chars, i, depth, nodes),
            "right" => self.process_stray_right(chars, i, nodes),
            "frac" | "dfrac" | "tfrac" => self.process_frac(chars, i, depth, nodes),
            "overset" => self.process_overset(chars, i, depth, nodes),
            "binom" | "dbinom" | "tbinom" => self.process_binom(chars, i, depth, nodes),
            "label" => self.process_label(chars, i),
            "displaystyle" => Ok(()),
            "pmod" => self.process_pmod(chars, i, depth, nodes),
            "not" => self.process_not(chars, i, nodes),
            "quad" => self.push_space(MathSpace::Quad, nodes),
            "qquad" => self.push_space(MathSpace::QQuad, nodes),
            "," | ":" | ";" | " " => self.push_space(MathSpace::Thin, nodes),
            "\\" | "newline" => self.push_space(MathSpace::LineBreak, nodes),
            "!" => Ok(()),
            _ if is_delimiter_size_prefix(cmd) => Ok(()),
            _ => {
                self.consume_node()?;
                nodes.push(MathNode::UnknownCommand(cmd.to_string()));
                Ok(())
            }
        }
    }

    fn push_space(
        &mut self,
        space: MathSpace,
        nodes: &mut Vec<MathNode>,
    ) -> Result<(), LatexParseError> {
        self.consume_node()?;
        nodes.push(MathNode::Space(space));
        Ok(())
    }

    fn process_sqrt(
        &mut self,
        chars: &[char],
        i: &mut usize,
        depth: usize,
        nodes: &mut Vec<MathNode>,
    ) -> Result<(), LatexParseError> {
        skip_whitespace(chars, i);
        let index_str = read_opt_bracket_arg(chars, i);
        skip_whitespace(chars, i);
        if *i < chars.len() && chars[*i] == '{' {
            let (arg, next_i) = read_group_arg(chars, *i + 1)?;
            *i = next_i;
            let index = match index_str {
                Some(idx) => Some(Box::new(self.parse_bounded(&idx, depth + 1)?)),
                None => None,
            };
            let radicand = Box::new(self.parse_bounded(&arg, depth + 1)?);
            self.consume_node()?;
            nodes.push(MathNode::Root { index, radicand });
            return Ok(());
        }
        self.consume_node()?;
        nodes.push(MathNode::Symbol {
            text: "√".to_string(),
            category: SymbolCategory::Operator,
        });
        Ok(())
    }

    fn process_frac(
        &mut self,
        chars: &[char],
        i: &mut usize,
        depth: usize,
        nodes: &mut Vec<MathNode>,
    ) -> Result<(), LatexParseError> {
        let num = read_required_group_or_atom(chars, i)?;
        let den = read_required_group_or_atom(chars, i)?;
        let numerator = Box::new(self.parse_bounded(&num, depth + 1)?);
        let denominator = Box::new(self.parse_bounded(&den, depth + 1)?);
        self.consume_node()?;
        nodes.push(MathNode::Fraction {
            numerator,
            denominator,
        });
        Ok(())
    }

    fn process_overset(
        &mut self,
        chars: &[char],
        i: &mut usize,
        depth: usize,
        nodes: &mut Vec<MathNode>,
    ) -> Result<(), LatexParseError> {
        let over_str = read_required_group_or_atom(chars, i)?;
        let base_str = read_required_group_or_atom(chars, i)?;
        let over = Box::new(self.parse_bounded(&over_str, depth + 1)?);
        let base = Box::new(self.parse_bounded(&base_str, depth + 1)?);
        self.consume_node()?;
        nodes.push(MathNode::Overset { over, base });
        Ok(())
    }

    fn process_binom(
        &mut self,
        chars: &[char],
        i: &mut usize,
        depth: usize,
        nodes: &mut Vec<MathNode>,
    ) -> Result<(), LatexParseError> {
        let top_str = read_required_group_or_atom(chars, i)?;
        let bottom_str = read_required_group_or_atom(chars, i)?;
        let top = Box::new(self.parse_bounded(&top_str, depth + 1)?);
        let bottom = Box::new(self.parse_bounded(&bottom_str, depth + 1)?);
        self.consume_node()?;
        nodes.push(MathNode::Binom { top, bottom });
        Ok(())
    }

    fn process_label(&mut self, chars: &[char], i: &mut usize) -> Result<(), LatexParseError> {
        let _ = read_required_group_or_atom(chars, i)?;
        Ok(())
    }

    fn process_text(
        &mut self,
        chars: &[char],
        i: &mut usize,
        nodes: &mut Vec<MathNode>,
    ) -> Result<(), LatexParseError> {
        skip_whitespace(chars, i);
        if *i < chars.len() && chars[*i] == '{' {
            let (arg, next_i) = read_group_arg(chars, *i + 1)?;
            *i = next_i;
            self.consume_node()?;
            nodes.push(MathNode::Text {
                text: resolve_text_escapes(&arg),
                italic: false,
            });
            Ok(())
        } else {
            Err(LatexParseError::SyntaxError)
        }
    }

    fn process_style(
        &mut self,
        style: MathStyle,
        chars: &[char],
        i: &mut usize,
        depth: usize,
        nodes: &mut Vec<MathNode>,
    ) -> Result<(), LatexParseError> {
        let arg = read_required_group_or_atom(chars, i)?;
        let body = Box::new(self.parse_bounded(&arg, depth + 1)?);
        self.consume_node()?;
        nodes.push(MathNode::Styled { style, body });
        Ok(())
    }

    fn process_accent(
        &mut self,
        kind: MathAccent,
        chars: &[char],
        i: &mut usize,
        depth: usize,
        nodes: &mut Vec<MathNode>,
    ) -> Result<(), LatexParseError> {
        let arg = read_required_group_or_atom(chars, i)?;
        let base = Box::new(self.parse_bounded(&arg, depth + 1)?);
        self.consume_node()?;
        nodes.push(MathNode::Accent { base, kind });
        Ok(())
    }

    fn process_left(
        &mut self,
        chars: &[char],
        i: &mut usize,
        depth: usize,
        nodes: &mut Vec<MathNode>,
    ) -> Result<(), LatexParseError> {
        let open = read_delimiter(chars, i)?;
        if let Some((body_str, after_right)) = find_matching_right(chars, *i) {
            let mut next_pos = after_right;
            let close = read_delimiter(chars, &mut next_pos).unwrap_or(MathDelimiter::None);
            *i = next_pos;
            let body = Box::new(self.parse_bounded(&body_str, depth + 1)?);
            self.consume_node()?;
            nodes.push(MathNode::Delimited { open, body, close });
        } else if !open.glyph().is_empty() {
            self.consume_node()?;
            nodes.push(MathNode::Symbol {
                text: open.glyph().to_string(),
                category: SymbolCategory::Delimiter,
            });
        }
        Ok(())
    }

    fn process_stray_right(
        &mut self,
        chars: &[char],
        i: &mut usize,
        nodes: &mut Vec<MathNode>,
    ) -> Result<(), LatexParseError> {
        if let Ok(close) = read_delimiter(chars, i)
            && !close.glyph().is_empty()
        {
            self.consume_node()?;
            nodes.push(MathNode::Symbol {
                text: close.glyph().to_string(),
                category: SymbolCategory::Delimiter,
            });
        }
        Ok(())
    }

    fn process_pmod(
        &mut self,
        chars: &[char],
        i: &mut usize,
        depth: usize,
        nodes: &mut Vec<MathNode>,
    ) -> Result<(), LatexParseError> {
        let arg = read_required_group_or_atom(chars, i)?;
        let inner = Box::new(self.parse_bounded(&arg, depth + 1)?);
        self.consume_node()?;
        nodes.push(MathNode::Pmod(inner));
        Ok(())
    }

    fn process_not(
        &mut self,
        chars: &[char],
        i: &mut usize,
        nodes: &mut Vec<MathNode>,
    ) -> Result<(), LatexParseError> {
        skip_whitespace(chars, i);
        let sym = if *i < chars.len() && chars[*i] == '\\' {
            let (next_cmd, next_i) = read_command(chars, *i + 1)?;
            let negated = match next_cmd.as_str() {
                "equiv" => Some("≢"),
                "in" => Some("∉"),
                "approx" => Some("≉"),
                _ => None,
            };
            if let Some(s) = negated {
                *i = next_i;
                s
            } else {
                "¬"
            }
        } else if *i < chars.len() && chars[*i] == '=' {
            *i += 1;
            "≠"
        } else {
            "¬"
        };
        self.consume_node()?;
        nodes.push(MathNode::Symbol {
            text: sym.to_string(),
            category: SymbolCategory::Operator,
        });
        Ok(())
    }
}
