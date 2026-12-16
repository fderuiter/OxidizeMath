//! Low-level character scanning helpers for bounded LaTeX math parsing.

use crate::ast::LatexParseError;

pub(crate) fn read_script_arg(
    chars: &[char],
    i: usize,
) -> Result<(String, usize), LatexParseError> {
    if i >= chars.len() {
        return Err(LatexParseError::SyntaxError);
    }
    if chars[i] == '{' {
        read_group_arg(chars, i + 1)
    } else if chars[i] == '\\' {
        let (cmd, next_i) = read_command(chars, i + 1)?;
        Ok((format!("\\{cmd}"), next_i))
    } else {
        Ok((chars[i].to_string(), i + 1))
    }
}

pub(crate) fn read_required_group_or_atom(
    chars: &[char],
    i: &mut usize,
) -> Result<String, LatexParseError> {
    skip_whitespace(chars, i);
    if *i >= chars.len() {
        return Err(LatexParseError::SyntaxError);
    }
    if chars[*i] == '{' {
        let (group, next_i) = read_group_arg(chars, *i + 1)?;
        *i = next_i;
        Ok(group)
    } else if chars[*i] == '\\' {
        let (cmd, next_i) = read_command(chars, *i + 1)?;
        *i = next_i;
        Ok(format!("\\{cmd}"))
    } else {
        let ch = chars[*i];
        *i += 1;
        Ok(ch.to_string())
    }
}

pub(crate) fn read_opt_bracket_arg(chars: &[char], i: &mut usize) -> Option<String> {
    if *i >= chars.len() || chars[*i] != '[' {
        return None;
    }
    let start = *i + 1;
    let mut pos = start;
    let mut depth = 1_usize;
    while pos < chars.len() {
        if chars[pos] == '[' {
            depth += 1;
        } else if chars[pos] == ']' {
            depth -= 1;
            if depth == 0 {
                let inner: String = chars[start..pos].iter().collect();
                *i = pos + 1;
                return Some(inner);
            }
        }
        pos += 1;
    }
    None
}

/// Reads a balanced `{...}` group starting immediately after the opening `{`.
///
/// # Errors
///
/// Returns [`LatexParseError::SyntaxError`] if no matching closing `}` is found.
pub fn read_group_arg(chars: &[char], mut i: usize) -> Result<(String, usize), LatexParseError> {
    let mut depth = 1_usize;
    let start = i;
    while i < chars.len() {
        if chars[i] == '{' {
            depth += 1;
        } else if chars[i] == '}' {
            depth -= 1;
            if depth == 0 {
                let arg: String = chars[start..i].iter().collect();
                return Ok((arg, i + 1));
            }
        }
        i += 1;
    }
    Err(LatexParseError::SyntaxError)
}

/// Reads a LaTeX command name starting immediately after `\`.
///
/// # Errors
///
/// Returns [`LatexParseError::SyntaxError`] if `i` is at or past the end of `chars`.
pub fn read_command(chars: &[char], mut i: usize) -> Result<(String, usize), LatexParseError> {
    if i >= chars.len() {
        return Err(LatexParseError::SyntaxError);
    }
    if !chars[i].is_ascii_alphabetic() {
        return Ok((chars[i].to_string(), i + 1));
    }
    let start = i;
    while i < chars.len() && chars[i].is_ascii_alphabetic() {
        i += 1;
    }
    let cmd: String = chars[start..i].iter().collect();
    Ok((cmd, i))
}

/// Advances `i` past any Unicode whitespace characters in `chars`.
pub fn skip_whitespace(chars: &[char], i: &mut usize) {
    while *i < chars.len() && chars[*i].is_whitespace() {
        *i += 1;
    }
}
