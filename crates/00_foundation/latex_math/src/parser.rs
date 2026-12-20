//! Bounded recursive-descent LaTeX math parser parameterized by [`ParseBudget`].

use crate::ast::{LatexParseError, MathNode, MathSpace, ParseBudget, SymbolCategory};
use crate::delims::upgrade_tall_plain_delimiters;
use crate::scanner::{read_command, read_group_arg, read_script_arg};
use crate::symbols::{accent_kind_from_cmd, is_upright_function, lookup_symbol, style_from_cmd};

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
}
