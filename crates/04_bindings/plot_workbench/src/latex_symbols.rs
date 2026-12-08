//! LaTeX symbol tables, Greek/operator maps, and token readers for [`crate::latex`].

use super::LatexParseError;

pub(super) fn is_upright_operator_name(cmd: &str) -> bool {
    matches!(
        cmd,
        "sin"
            | "cos"
            | "tan"
            | "sec"
            | "csc"
            | "cot"
            | "exp"
            | "ln"
            | "log"
            | "lim"
            | "max"
            | "min"
            | "sup"
            | "inf"
            | "det"
            | "gcd"
            | "lcm"
            | "mod"
            | "bmod"
            | "arg"
            | "dim"
            | "ker"
            | "erf"
            | "erfc"
            | "arcsin"
            | "arccos"
            | "arctan"
            | "atan2"
            | "sgn"
            | "sign"
            | "Pr"
            | "sinh"
            | "cosh"
            | "tanh"
    )
}

pub(super) fn read_script_arg(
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
        Ok((format!("\\{}", cmd), next_i))
    } else {
        let s: String = std::iter::once(chars[i]).collect();
        Ok((s, i + 1))
    }
}

pub(super) fn read_group_arg(
    chars: &[char],
    mut i: usize,
) -> Result<(String, usize), LatexParseError> {
    let mut depth = 1;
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

pub(super) fn read_command(
    chars: &[char],
    mut i: usize,
) -> Result<(String, usize), LatexParseError> {
    if i >= chars.len() {
        return Err(LatexParseError::SyntaxError);
    }
    if !chars[i].is_ascii_alphabetic() {
        let s: String = std::iter::once(chars[i]).collect();
        return Ok((s, i + 1));
    }
    let start = i;
    while i < chars.len() && chars[i].is_ascii_alphabetic() {
        i += 1;
    }
    let cmd: String = chars[start..i].iter().collect();
    Ok((cmd, i))
}

pub(super) fn skip_whitespace(chars: &[char], i: &mut usize) {
    while *i < chars.len() && chars[*i].is_whitespace() {
        *i += 1;
    }
}

fn map_greek_symbol(cmd: &str) -> Option<&'static str> {
    match cmd {
        "alpha" => Some("α"),
        "beta" => Some("β"),
        "gamma" => Some("γ"),
        "delta" => Some("δ"),
        "epsilon" | "varepsilon" => Some("ε"),
        "zeta" => Some("ζ"),
        "eta" => Some("η"),
        "theta" | "vartheta" => Some("θ"),
        "iota" => Some("ι"),
        "kappa" => Some("κ"),
        "lambda" => Some("λ"),
        "mu" => Some("μ"),
        "nu" => Some("ν"),
        "xi" => Some("ξ"),
        "pi" | "varpi" => Some("π"),
        "rho" | "varrho" => Some("ρ"),
        "sigma" | "varsigma" => Some("σ"),
        "tau" => Some("τ"),
        "upsilon" => Some("υ"),
        "phi" | "varphi" => Some("φ"),
        "chi" => Some("χ"),
        "psi" => Some("ψ"),
        "omega" => Some("ω"),
        "Gamma" => Some("Γ"),
        "Delta" => Some("Δ"),
        "Theta" => Some("Θ"),
        "Lambda" => Some("Λ"),
        "Xi" => Some("Ξ"),
        "Pi" => Some("Π"),
        "Sigma" => Some("Σ"),
        "Upsilon" => Some("Υ"),
        "Phi" => Some("Φ"),
        "Psi" => Some("Ψ"),
        "Omega" => Some("Ω"),
        _ => None,
    }
}

fn map_escaped_or_set_symbol(cmd: &str) -> Option<&'static str> {
    match cmd {
        "in" => Some("∈"),
        "notin" => Some("∉"),
        "subset" => Some("⊂"),
        "subseteq" => Some("⊆"),
        "supseteq" => Some("⊇"),
        "cup" => Some("∪"),
        "cap" => Some("∩"),
        "forall" => Some("∀"),
        "exists" => Some("∃"),
        "neg" => Some("¬"),
        "odot" => Some("⊙"),
        "oplus" => Some("⊕"),
        "otimes" => Some("⊗"),
        "|" => Some("‖"),
        "{" => Some("{"),
        "}" => Some("}"),
        "#" => Some("#"),
        "%" => Some("%"),
        "_" => Some("_"),
        "&" => Some("&"),
        _ => None,
    }
}

pub(super) fn map_latex_symbol(cmd: &str) -> Option<&'static str> {
    if let Some(greek) = map_greek_symbol(cmd) {
        return Some(greek);
    }
    if let Some(sym) = map_escaped_or_set_symbol(cmd) {
        return Some(sym);
    }
    match cmd {
        "hbar" => Some("ℏ"),
        "ell" => Some("ℓ"),
        "AA" => Some("Å"),
        "deg" => Some("°"),
        "langle" => Some("⟨"),
        "rangle" => Some("⟩"),
        "lfloor" => Some("⌊"),
        "rfloor" => Some("⌋"),
        "lceil" => Some("⌈"),
        "rceil" => Some("⌉"),
        "dots" | "ldots" => Some("…"),
        "cdots" => Some("⋯"),
        "cdot" => Some("·"),
        "odot" => Some("⊙"),
        "times" => Some("×"),
        "div" => Some("÷"),
        "pm" => Some("±"),
        "mp" => Some("∓"),
        "infty" => Some("∞"),
        "partial" => Some("∂"),
        "nabla" => Some("∇"),
        "sum" => Some("∑"),
        "prod" => Some("∏"),
        "int" => Some("∫"),
        "iint" => Some("∬"),
        "sqrt" => Some("√"),
        "leq" | "le" => Some("≤"),
        "geq" | "ge" => Some("≥"),
        "neq" | "ne" => Some("≠"),
        "approx" => Some("≈"),
        "equiv" => Some("≡"),
        "sim" => Some("~"),
        "propto" => Some("∝"),
        "perp" | "bot" => Some("⊥"),
        "top" => Some("⊤"),
        "to" | "rightarrow" => Some("→"),
        "mapsto" => Some("↦"),
        "leftarrow" => Some("←"),
        "Rightarrow" | "implies" => Some("⇒"),
        "Leftarrow" => Some("⇐"),
        "leftrightarrow" => Some("↔"),
        "vdots" => Some("⋮"),
        "ddots" => Some("⋱"),
        "lvert" | "rvert" | "mid" => Some("|"),
        "circ" => Some("∘"),
        "vee" => Some("∨"),
        "wedge" => Some("∧"),
        _ => None,
    }
}
