//! Unified 213-command LaTeX symbol tables and semantic classification.

use crate::ast::{MathAccent, MathStyle, SymbolCategory};
use crate::scanner::read_command;

/// A resolved LaTeX symbol entry with its canonical Unicode text and semantic category.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SymbolEntry {
    /// Canonical Unicode glyph or function name.
    pub unicode: &'static str,
    /// Semantic category for MathML and UI lowering.
    pub category: SymbolCategory,
}

/// Looks up a Greek letter or mathematical identifier command (without leading backslash).
#[must_use]
pub fn lookup_greek_or_ident(cmd: &str) -> Option<&'static str> {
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
        "infty" => Some("∞"),
        "hbar" => Some("ℏ"),
        "ell" => Some("ℓ"),
        "AA" => Some("Å"),
        "deg" => Some("°"),
        "emptyset" => Some("∅"),
        _ => None,
    }
}

/// Looks up a mathematical delimiter symbol command (without leading backslash).
#[must_use]
pub fn lookup_delimiter_symbol(cmd: &str) -> Option<&'static str> {
    match cmd {
        "{" | "lbrace" => Some("{"),
        "}" | "rbrace" => Some("}"),
        "|" | "Vert" | "lVert" | "rVert" => Some("‖"),
        "lvert" | "rvert" | "mid" | "vert" => Some("|"),
        "langle" => Some("⟨"),
        "rangle" => Some("⟩"),
        "lfloor" => Some("⌊"),
        "rfloor" => Some("⌋"),
        "lceil" => Some("⌈"),
        "rceil" => Some("⌉"),
        _ => None,
    }
}

fn lookup_set_or_logic_operator(cmd: &str) -> Option<&'static str> {
    match cmd {
        "in" => Some("∈"),
        "notin" => Some("∉"),
        "subset" => Some("⊂"),
        "subseteq" => Some("⊆"),
        "supseteq" => Some("⊇"),
        "cup" => Some("∪"),
        "cap" => Some("∩"),
        "setminus" => Some("∖"),
        "forall" => Some("∀"),
        "exists" => Some("∃"),
        "neg" => Some("¬"),
        "perp" | "bot" => Some("⊥"),
        "parallel" => Some("∥"),
        "nmid" => Some("∤"),
        "top" => Some("⊤"),
        "vee" => Some("∨"),
        "wedge" => Some("∧"),
        "le" | "leq" => Some("≤"),
        "ge" | "geq" => Some("≥"),
        "gg" => Some("≫"),
        "neq" | "ne" => Some("≠"),
        "approx" => Some("≈"),
        "doteq" => Some("≐"),
        "equiv" => Some("≡"),
        "sim" => Some("~"),
        "propto" => Some("∝"),
        _ => None,
    }
}

fn lookup_arrow_or_escaped_operator(cmd: &str) -> Option<&'static str> {
    match cmd {
        "to" | "rightarrow" => Some("→"),
        "leftarrow" => Some("←"),
        "mapsto" => Some("↦"),
        "Rightarrow" | "implies" => Some("⇒"),
        "Leftarrow" => Some("⇐"),
        "leftrightarrow" => Some("↔"),
        "rightleftharpoons" => Some("⇌"),
        "Leftrightarrow" | "iff" => Some("⇔"),
        "#" => Some("#"),
        "%" => Some("%"),
        "_" => Some("_"),
        "$" => Some("$"),
        "&" => Some("&"),
        _ => None,
    }
}

/// Looks up a binary, relation, calculus, arrow, or escaped-punctuation operator command.
#[must_use]
pub fn lookup_operator(cmd: &str) -> Option<&'static str> {
    if let Some(op) = lookup_set_or_logic_operator(cmd) {
        return Some(op);
    }
    if let Some(op) = lookup_arrow_or_escaped_operator(cmd) {
        return Some(op);
    }
    match cmd {
        "sum" => Some("∑"),
        "prod" => Some("∏"),
        "int" => Some("∫"),
        "iint" => Some("∬"),
        "oint" => Some("∮"),
        "partial" => Some("∂"),
        "nabla" => Some("∇"),
        "pm" => Some("±"),
        "mp" => Some("∓"),
        "times" => Some("×"),
        "div" => Some("÷"),
        "cdot" => Some("·"),
        "cdots" => Some("⋯"),
        "dots" | "ldots" => Some("…"),
        "vdots" => Some("⋮"),
        "ddots" => Some("⋱"),
        "odot" => Some("⊙"),
        "oplus" => Some("⊕"),
        "otimes" => Some("⊗"),
        "circ" => Some("∘"),
        "dagger" => Some("†"),
        "angle" => Some("∠"),
        _ => None,
    }
}

/// Returns `true` when `cmd` is a recognized upright named mathematical function.
#[must_use]
pub fn is_upright_function(cmd: &str) -> bool {
    matches!(
        cmd,
        "sin"
            | "cos"
            | "tan"
            | "sec"
            | "csc"
            | "cot"
            | "sinh"
            | "cosh"
            | "tanh"
            | "arcsin"
            | "arccos"
            | "arctan"
            | "atan2"
            | "exp"
            | "ln"
            | "log"
            | "lim"
            | "max"
            | "min"
            | "sup"
            | "inf"
            | "det"
            | "tr"
            | "gcd"
            | "lcm"
            | "mod"
            | "bmod"
            | "arg"
            | "dim"
            | "ker"
            | "erf"
            | "erfc"
            | "sgn"
            | "sign"
            | "Pr"
            | "Var"
            | "Cov"
    )
}

/// Maps an over-symbol accent command name to its [`MathAccent`] kind.
#[must_use]
pub fn accent_kind_from_cmd(cmd: &str) -> Option<MathAccent> {
    match cmd {
        "dot" => Some(MathAccent::Dot),
        "ddot" => Some(MathAccent::Ddot),
        "hat" | "widehat" => Some(MathAccent::Hat),
        "bar" | "overline" => Some(MathAccent::Bar),
        "vec" => Some(MathAccent::VecArrow),
        "tilde" | "widetilde" => Some(MathAccent::Tilde),
        _ => None,
    }
}

/// Maps a LaTeX math font-style command name to its [`MathStyle`] variant.
#[must_use]
pub fn style_from_cmd(cmd: &str) -> Option<MathStyle> {
    match cmd {
        "mathrm" => Some(MathStyle::Normal),
        "mathbf" | "boldsymbol" => Some(MathStyle::Bold),
        "mathbb" => Some(MathStyle::Blackboard),
        "mathcal" => Some(MathStyle::Calligraphic),
        "mathsf" => Some(MathStyle::SansSerif),
        "mathit" => Some(MathStyle::Italic),
        _ => None,
    }
}

/// Looks up any static symbol or upright function command, returning its Unicode glyph and category.
///
/// # Examples
///
/// ```
/// use latex_math::{SymbolCategory, lookup_symbol};
///
/// let alpha = lookup_symbol("alpha").expect("Greek alpha");
/// assert_eq!(alpha.unicode, "α");
/// assert_eq!(alpha.category, SymbolCategory::Identifier);
///
/// let odot = lookup_symbol("odot").expect("circled dot");
/// assert_eq!(odot.unicode, "⊙");
/// assert_eq!(odot.category, SymbolCategory::Operator);
/// ```
#[must_use]
pub fn lookup_symbol(cmd: &str) -> Option<SymbolEntry> {
    if let Some(unicode) = lookup_greek_or_ident(cmd) {
        return Some(SymbolEntry {
            unicode,
            category: SymbolCategory::Identifier,
        });
    }
    if let Some(unicode) = lookup_delimiter_symbol(cmd) {
        return Some(SymbolEntry {
            unicode,
            category: SymbolCategory::Delimiter,
        });
    }
    if let Some(unicode) = lookup_operator(cmd) {
        return Some(SymbolEntry {
            unicode,
            category: SymbolCategory::Operator,
        });
    }
    if cmd == "sqrt" {
        return Some(SymbolEntry {
            unicode: "√",
            category: SymbolCategory::Operator,
        });
    }
    None
}

/// Returns `true` if `cmd` is a delimiter sizing prefix (`\big`, `\bigl`, `\bigr`, `\Big`, etc.).
#[must_use]
pub fn is_delimiter_size_prefix(cmd: &str) -> bool {
    matches!(
        cmd,
        "big"
            | "Big"
            | "bigg"
            | "Bigg"
            | "bigl"
            | "bigr"
            | "Bigl"
            | "Bigr"
            | "biggl"
            | "biggr"
            | "Biggl"
            | "Biggr"
    )
}

/// Maps ASCII characters inside `\mathbb{...}` to Unicode blackboard-bold glyphs.
#[must_use]
pub fn map_blackboard_bold(input: &str) -> String {
    input
        .chars()
        .map(|c| match c {
            'R' => 'ℝ',
            'Z' => 'ℤ',
            'N' => 'ℕ',
            'Q' => 'ℚ',
            'C' => 'ℂ',
            'E' => '𝔼',
            'P' => 'ℙ',
            'F' => '𝔽',
            'H' => 'ℍ',
            '1' => '𝟙',
            other => other,
        })
        .collect()
}

/// Resolves common LaTeX escapes inside `\text{...}` arguments (such as `\AA`, `\deg`, `\%`).
#[must_use]
pub fn resolve_text_escapes(raw: &str) -> String {
    let chars: Vec<char> = raw.chars().collect();
    let mut out = String::with_capacity(raw.len());
    let mut idx = 0;
    while idx < chars.len() {
        if chars[idx] != '\\' || idx + 1 >= chars.len() {
            out.push(chars[idx]);
            idx += 1;
            continue;
        }
        if let Ok((cmd, next_i)) = read_command(&chars, idx + 1) {
            idx = next_i;
            match cmd.as_str() {
                "AA" => out.push('Å'),
                "deg" => out.push('°'),
                "dots" | "ldots" => out.push('…'),
                "," | ":" | ";" | " " => out.push(' '),
                "%" | "_" | "#" | "&" | "{" | "}" | "$" => out.push_str(&cmd),
                other => {
                    if let Some(entry) = lookup_symbol(other) {
                        out.push_str(entry.unicode);
                    } else {
                        out.push_str(other);
                    }
                }
            }
        } else {
            out.push(chars[idx]);
            idx += 1;
        }
    }
    out
}
