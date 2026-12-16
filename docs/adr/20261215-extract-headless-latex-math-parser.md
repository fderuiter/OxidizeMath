# 20261215 Extract Headless LaTeX Math Parser in Tier 0 (`latex_math`)

## Status

Accepted

## Context

`OxidizeMath` previously maintained two separate recursive-descent LaTeX math parsers:

1. `crates/04_bindings/egui_plot/src/latex.rs` coupled its `MathBox` AST directly to `egui::FontId` and `egui::Color32` and supported 200 LaTeX commands.
2. `apps/xtask/src/papers/latex_math.rs` duplicated 141 commands in a standalone Presentation MathML compiler for HTML5 academic papers, leaving 21 `egui_plot`-supported commands (91 occurrences across 20 published HTML papers under `docs/papers/*.html`) leaking as raw `<mtext>\cmd</mtext>` fallback tokens.

## Decision

Extract a zero-dependency, GUI-free Tier 0 crate at `crates/00_foundation/latex_math`:

- **Headless AST (`MathNode`)**: Represents text, identifiers, numbers, operators, categorized symbols (`SymbolCategory`), fractions, optional-index roots (`\sqrt[n]{x}`), scripts, paired delimiters (`MathDelimiter`), accents (`MathAccent`), style variants (`MathStyle`), modulo annotations (`\pmod`), and all 9 multi-row environments (`aligned`, `align`, `align*`, `gathered`, `cases`, `pmatrix`, `bmatrix`, `vmatrix`, `Bmatrix`).
- **Bounded Parser (`ParseBudget`)**: Parameterized by `max_bytes`, `max_depth`, and `max_nodes` with `ParseBudget::UI` (`2_048`/`16`/`256`) for `egui_plot` and `ParseBudget::PAPER` (`8_192`/`24`/`1_024`) for `apps/xtask`.
- **Unified Symbol Tables**: Consolidates all 213+ distinct commands from `egui_plot` and `apps/xtask` into one zero-dependency static table.
- **Thin Backends**:
  - `apps/xtask/src/papers/latex_math.rs` becomes a thin Presentation MathML emitter walking `MathNode` (removing `latex_math_symbols.rs`).
  - `crates/04_bindings/egui_plot/src/latex.rs`, `latex_delims.rs`, and `latex_aligned.rs` lower `MathNode` into `MathBox` while preserving `MathBox`, `LatexParseError`, `MathAccent`, `MathDelimiter`, and `format_math_for_speech` API compatibility.

## Consequences

- Eliminates command drift between desktop UI, WebAssembly explorer, and HTML5/MathML paper publishing.
- Removes all 91 raw `<mtext>\cmd</mtext>` fallback tokens for the 21 commands previously supported only by `egui_plot`.
- Preserves `apps/xtask`'s zero-external-dependency build profile and complies with the five-tier DAG (`Tooling` and `Vendored` roles depending on `00_foundation`).
