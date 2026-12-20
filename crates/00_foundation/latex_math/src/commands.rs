//! Structural and command-specific parsing handlers for [`Parser`].

use crate::ast::{
    LatexParseError, MathAccent, MathDelimiter, MathNode, MathSpace, MathStyle, SymbolCategory,
};
use crate::delims::{find_matching_right, read_delimiter};
use crate::env::{process_begin_command, process_stray_end_command};
use crate::parser::Parser;
use crate::scanner::{
    read_command, read_group_arg, read_opt_bracket_arg, read_required_group_or_atom,
    skip_whitespace,
};
use crate::symbols::{is_delimiter_size_prefix, resolve_text_escapes};

impl Parser {
    pub(crate) fn process_structural_command(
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

    pub(crate) fn process_sqrt(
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

    pub(crate) fn process_style(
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

    pub(crate) fn process_accent(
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
