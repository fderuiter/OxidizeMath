# `latex_math`

![Maturity: Validated](https://img.shields.io/badge/maturity-Validated-1f6feb.svg)

> **Maturity Tier:** `Validated` — zero-dependency pure-`std` bounded LaTeX math parser, GUI-free `MathNode` AST, and unified 213-command symbol tables shared across `egui_plot` and `xtask`.

## 1. Overview & Architecture

`latex_math` is a Tier 0 (`crates/00_foundation`) pure-`std` crate with zero external dependencies. It provides the single source of truth for mathematical LaTeX parsing across desktop UI, WebAssembly explorer, and HTML5/MathML paper publishing:

- **Headless AST (`ast`)**: GUI-free `MathNode` tree covering text, identifiers, numbers, operators, categorized symbols, fractions, optional-index roots (`\sqrt[n]{x}`), scripts, paired delimiters (`MathDelimiter`), accents (`MathAccent`), style variants (`MathStyle`), modulo annotations (`\pmod`), and 9 multi-row environments (`aligned`, `align`, `align*`, `gathered`, `cases`, `pmatrix`, `bmatrix`, `vmatrix`, `Bmatrix`).
- **Bounded Parser (`parser`)**: Recursive-descent parser parameterized by `ParseBudget` (`max_bytes`, `max_depth`, `max_nodes`) with `ParseBudget::UI` (`2_048`/`16`/`256`) and `ParseBudget::PAPER` (`8_192`/`24`/`1_024`) presets.
- **Unified Symbol Tables (`symbols`)**: Consolidated 213-command static tables with semantic `SymbolCategory` classification (`Identifier`, `Operator`, `UprightFunction`, `Delimiter`, `Accent`, `Spacing`), blackboard-bold mapping, and text-mode escape resolution.
- **Delimiters & Environments (`delims`, `env`)**: Balanced `\left...\right` matching, auto-scaling tall delimiter upgrades, and iterative environment splitting.

```rust
use latex_math::{MathNode, ParseBudget, parse_latex_with_budget};

let ast = parse_latex_with_budget(r"\frac{\alpha^2}{\sqrt[3]{x}}", ParseBudget::UI)
    .expect("valid LaTeX expression");
assert!(matches!(ast, MathNode::Fraction { .. }));
```

## 2. Developer Instructions

Run unit tests, doctests, and WebAssembly compilation checks from the workspace root:

```bash
cargo test -p latex_math --all-features
cargo test --doc -p latex_math --all-features
cargo check -p latex_math --target wasm32-unknown-unknown
```
