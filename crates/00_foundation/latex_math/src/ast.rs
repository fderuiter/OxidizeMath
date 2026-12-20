//! GUI-free LaTeX math Abstract Syntax Tree, budget configuration, and error types.

use std::fmt;

/// Explicit resource bounds for recursive-descent LaTeX math parsing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParseBudget {
    /// Maximum accepted input length in UTF-8 bytes.
    pub max_bytes: usize,
    /// Maximum allowed expression nesting depth.
    pub max_depth: usize,
    /// Maximum number of AST nodes allocated during a single parse.
    pub max_nodes: usize,
}

impl ParseBudget {
    /// Default budget for interactive UI formula rendering (`egui_plot`).
    pub const UI: Self = Self {
        max_bytes: 2_048,
        max_depth: 16,
        max_nodes: 256,
    };

    /// Expanded budget for academic manuscript Presentation MathML compilation (`xtask`).
    pub const PAPER: Self = Self {
        max_bytes: 8_192,
        max_depth: 24,
        max_nodes: 1_024,
    };
}

impl Default for ParseBudget {
    fn default() -> Self {
        Self::UI
    }
}

/// Error returned when bounded LaTeX math parsing fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatexParseError {
    /// Input string exceeded maximum byte budget.
    InputTooLong,
    /// Expression nesting exceeded maximum recursion depth.
    DepthLimitExceeded,
    /// Parsed AST exceeded maximum node budget.
    NodeBudgetExceeded,
    /// Malformed LaTeX syntax (unbalanced braces or missing command argument).
    SyntaxError,
}

impl fmt::Display for LatexParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputTooLong => f.write_str("LaTeX input exceeds maximum length"),
            Self::DepthLimitExceeded => f.write_str("LaTeX nesting exceeds maximum depth"),
            Self::NodeBudgetExceeded => f.write_str("LaTeX AST exceeds maximum node budget"),
            Self::SyntaxError => f.write_str("Malformed LaTeX math expression"),
        }
    }
}

impl std::error::Error for LatexParseError {}

/// Paired or single mathematical delimiter rendered by `MathNode::Delimited`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathDelimiter {
    /// Opening parenthesis `(`.
    ParenOpen,
    /// Closing parenthesis `)`.
    ParenClose,
    /// Opening square bracket `[`.
    BracketOpen,
    /// Closing square bracket `]`.
    BracketClose,
    /// Vertical bar `|`.
    Pipe,
    /// Double vertical norm bar `‖` (`\|`).
    DoublePipe,
    /// Opening curly brace `{`.
    BraceOpen,
    /// Closing curly brace `}`.
    BraceClose,
    /// Opening angle bracket `⟨`.
    AngleOpen,
    /// Closing angle bracket `⟩`.
    AngleClose,
    /// Opening floor bracket `⌊` (`\lfloor`).
    FloorOpen,
    /// Closing floor bracket `⌋` (`\rfloor`).
    FloorClose,
    /// Opening ceiling bracket `⌈` (`\lceil`).
    CeilOpen,
    /// Closing ceiling bracket `⌉` (`\rceil`).
    CeilClose,
    /// Null delimiter `.` (invisible boundary in `\left.` / `\right.`).
    None,
}

impl MathDelimiter {
    /// Textual Unicode glyph representation for single-line, `LayoutJob`, and MathML rendering.
    #[must_use]
    pub const fn glyph(self) -> &'static str {
        match self {
            Self::ParenOpen => "(",
            Self::ParenClose => ")",
            Self::BracketOpen => "[",
            Self::BracketClose => "]",
            Self::Pipe => "|",
            Self::DoublePipe => "‖",
            Self::BraceOpen => "{",
            Self::BraceClose => "}",
            Self::AngleOpen => "⟨",
            Self::AngleClose => "⟩",
            Self::FloorOpen => "⌊",
            Self::FloorClose => "⌋",
            Self::CeilOpen => "⌈",
            Self::CeilClose => "⌉",
            Self::None => "",
        }
    }
}

/// Over-symbol accent kind rendered by `MathNode::Accent`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathAccent {
    /// Single over-dot time derivative (`\dot{x}`).
    Dot,
    /// Double over-dot second derivative (`\ddot{x}`).
    Ddot,
    /// Circumflex hat (`\hat{x}`, `\widehat{x}`).
    Hat,
    /// Overbar (`\bar{x}`, `\overline{x}`).
    Bar,
    /// Vector arrow (`\vec{x}`).
    VecArrow,
    /// Tilde wave (`\tilde{\psi}`, `\widetilde{\psi}`).
    Tilde,
}

impl MathAccent {
    /// Unicode combining diacritical mark for inline text layout.
    #[must_use]
    pub const fn combining_mark(self) -> char {
        match self {
            Self::Dot => '\u{0307}',
            Self::Ddot => '\u{0308}',
            Self::Hat => '\u{0302}',
            Self::Bar => '\u{0304}',
            Self::VecArrow => '\u{20D7}',
            Self::Tilde => '\u{0303}',
        }
    }

    /// Presentation MathML `<mo>` accent token for `<mover accent="true">`.
    #[must_use]
    pub const fn mathml_accent(self) -> &'static str {
        match self {
            Self::Dot => "&#x2D9;",
            Self::Ddot => "&#xA8;",
            Self::Hat => "^",
            Self::Bar => "&#xAF;",
            Self::VecArrow => "&#x2192;",
            Self::Tilde => "~",
        }
    }
}

/// Mathematical font style variant (`\mathrm`, `\mathbf`, `\mathbb`, `\mathcal`, `\mathsf`, `\mathit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathStyle {
    /// Upright roman (`\mathrm`).
    Normal,
    /// Bold (`\mathbf`, `\boldsymbol`).
    Bold,
    /// Blackboard bold (`\mathbb`).
    Blackboard,
    /// Calligraphic script (`\mathcal`).
    Calligraphic,
    /// Sans-serif (`\mathsf`).
    SansSerif,
    /// Italic (`\mathit`).
    Italic,
}

impl MathStyle {
    /// Returns the Presentation MathML `mathvariant` attribute value for this style.
    #[must_use]
    pub const fn mathml_variant(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Bold => "bold",
            Self::Blackboard => "double-struck",
            Self::Calligraphic => "script",
            Self::SansSerif => "sans-serif",
            Self::Italic => "italic",
        }
    }
}

/// Explicit spacing or line break command inside a math expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathSpace {
    /// Source ASCII whitespace preserved for UI layout and skipped in MathML.
    AsciiSpace,
    /// Thin/medium space (`\,`, `\:`, `\;`, `\ `).
    Thin,
    /// Quad space (`\quad`).
    Quad,
    /// Double quad space (`\qquad`).
    QQuad,
    /// Explicit line break (`\\` or `\newline`).
    LineBreak,
}

/// Supported multi-row LaTeX math environment kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathEnvKind {
    /// `\begin{aligned}...\end{aligned}`.
    Aligned,
    /// `\begin{align}...\end{align}`.
    Align,
    /// `\begin{align*}...\end{align*}`.
    AlignStar,
    /// `\begin{gathered}...\end{gathered}`.
    Gathered,
    /// `\begin{cases}...\end{cases}`.
    Cases,
    /// `\begin{pmatrix}...\end{pmatrix}`.
    PMatrix,
    /// `\begin{bmatrix}...\end{bmatrix}`.
    BMatrix,
    /// `\begin{vmatrix}...\end{vmatrix}`.
    VMatrix,
    /// `\begin{Bmatrix}...\end{Bmatrix}`.
    CurlyBMatrix,
}

impl MathEnvKind {
    /// Maps a LaTeX environment name to its [`MathEnvKind`], if recognized.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "aligned" => Some(Self::Aligned),
            "align" => Some(Self::Align),
            "align*" => Some(Self::AlignStar),
            "gathered" => Some(Self::Gathered),
            "cases" => Some(Self::Cases),
            "pmatrix" => Some(Self::PMatrix),
            "bmatrix" => Some(Self::BMatrix),
            "vmatrix" => Some(Self::VMatrix),
            "Bmatrix" => Some(Self::CurlyBMatrix),
            _ => None,
        }
    }

    /// Returns the enclosing `(open, close)` delimiters for matrix or cases environments.
    #[must_use]
    pub const fn delimiters(self) -> (MathDelimiter, MathDelimiter) {
        match self {
            Self::PMatrix => (MathDelimiter::ParenOpen, MathDelimiter::ParenClose),
            Self::BMatrix => (MathDelimiter::BracketOpen, MathDelimiter::BracketClose),
            Self::VMatrix => (MathDelimiter::Pipe, MathDelimiter::Pipe),
            Self::CurlyBMatrix => (MathDelimiter::BraceOpen, MathDelimiter::BraceClose),
            Self::Cases => (MathDelimiter::BraceOpen, MathDelimiter::None),
            Self::Aligned | Self::Align | Self::AlignStar | Self::Gathered => {
                (MathDelimiter::None, MathDelimiter::None)
            }
        }
    }

    /// Returns `true` when this environment is a fenced matrix (`pmatrix`, `bmatrix`, `vmatrix`, `Bmatrix`).
    #[must_use]
    pub const fn is_matrix(self) -> bool {
        matches!(
            self,
            Self::PMatrix | Self::BMatrix | Self::VMatrix | Self::CurlyBMatrix
        )
    }
}

/// Semantic category of a resolved LaTeX command symbol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymbolCategory {
    /// Greek letter or mathematical identifier (`\alpha`, `\infty`, `\hbar`, `\ell`, `\AA`, `\deg`).
    Identifier,
    /// Binary, relation, or big operator (`\sum`, `\int`, `\le`, `\to`, `\odot`, `\wedge`).
    Operator,
    /// Upright named mathematical function (`\sin`, `\cos`, `\exp`, `\log`, `\lim`, `\Var`).
    UprightFunction,
    /// Mathematical delimiter symbol (`\langle`, `\rangle`, `\lfloor`, `\rfloor`, `\|`).
    Delimiter,
    /// Over-symbol accent command (`\dot`, `\hat`, `\bar`, `\vec`, `\tilde`).
    Accent,
    /// Spacing or line-break command (`\,`, `\quad`, `\qquad`, `\\`).
    Spacing,
}

/// GUI-free Abstract Syntax Tree node representing a parsed LaTeX math expression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MathNode {
    /// Plain text run (such as `\text{...}`, `\textrm{...}`, `\mbox{...}`, `\operatorname{...}`).
    Text {
        /// Resolved text contents.
        text: String,
        /// Whether the text should render italicized.
        italic: bool,
    },
    /// ASCII identifier run (`x`, `dy`, `dt`).
    Ident(String),
    /// Numeric literal (`0`, `1.85`, `70`).
    Number(String),
    /// Single punctuation or operator character (`+`, `-`, `=`, `(`, `,`).
    Operator(String),
    /// Resolved LaTeX command symbol with its semantic category.
    Symbol {
        /// Canonical Unicode text for the symbol.
        text: String,
        /// Semantic category used by MathML and UI renderers.
        category: SymbolCategory,
    },
    /// Unrecognized LaTeX command preserved as fallback (stored without leading backslash).
    UnknownCommand(String),
    /// Explicit spacing or line-break token.
    Space(MathSpace),
    /// Horizontal sequence of math nodes.
    Row(Vec<MathNode>),
    /// Stacked fraction (`\frac`, `\dfrac`, `\tfrac`).
    Fraction {
        /// Numerator subtree.
        numerator: Box<MathNode>,
        /// Denominator subtree.
        denominator: Box<MathNode>,
    },
    /// Overset expression (`\overset{over}{base}`).
    Overset {
        /// Expression placed above `base`.
        over: Box<MathNode>,
        /// Base expression.
        base: Box<MathNode>,
    },
    /// Binomial coefficient (`\binom`, `\dbinom`, `\tbinom`).
    Binom {
        /// Upper expression.
        top: Box<MathNode>,
        /// Lower expression.
        bottom: Box<MathNode>,
    },
    /// Radical root (`\sqrt{x}` or `\sqrt[n]{x}`).
    Root {
        /// Optional root index (`Some(n)` for `\sqrt[n]{x}`).
        index: Option<Box<MathNode>>,
        /// Radicand subtree.
        radicand: Box<MathNode>,
    },
    /// Superscript and/or subscript attached to an optional base.
    Script {
        /// Optional base expression.
        base: Option<Box<MathNode>>,
        /// Optional superscript expression.
        sup: Option<Box<MathNode>>,
        /// Optional subscript expression.
        sub: Option<Box<MathNode>>,
    },
    /// Paired delimiters wrapping an inner expression (`\left...\right` or tall `(...)`/`[...]`).
    Delimited {
        /// Opening delimiter.
        open: MathDelimiter,
        /// Inner expression.
        body: Box<MathNode>,
        /// Closing delimiter.
        close: MathDelimiter,
    },
    /// Over-symbol accent (`\dot{x}`, `\widehat{WR}`, `\vec{\mu}`).
    Accent {
        /// Accented base expression.
        base: Box<MathNode>,
        /// Accent kind.
        kind: MathAccent,
    },
    /// Styled group (`\mathrm`, `\mathbf`, `\mathbb`, `\mathcal`, `\mathsf`, `\mathit`).
    Styled {
        /// Requested mathematical font variant.
        style: MathStyle,
        /// Inner expression.
        body: Box<MathNode>,
    },
    /// Parenthesized modulo annotation (`\pmod{n}`).
    Pmod(Box<MathNode>),
    /// Multi-row, multi-column environment (`aligned`, `align`, `align*`, `gathered`, `cases`, matrices).
    Environment {
        /// Environment kind.
        kind: MathEnvKind,
        /// Grid of rows and column cells.
        rows: Vec<Vec<MathNode>>,
    },
}
