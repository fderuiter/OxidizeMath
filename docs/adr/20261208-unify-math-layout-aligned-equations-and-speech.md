# ADR 20261208: Unify Math Layout, Aligned Equations, and Screen-Reader Speech

## Status

Accepted

## Context

Following [ADR 0037](0037-ast-arity-scope-validation-and-scaled-latex.md), mathematical rendering and accessibility across `egui_plot` and `apps/math_explorer_gui` had several remaining gaps:

- Multi-row LaTeX environments (`\begin{aligned}...\end{aligned}`, `&` alignment markers, `\\` row breaks) were not parsed into a 2D aligned box grid, causing raw environment commands and markers to leak into rendered equations.
- `read_plain_label_script` stopped at single tokens and could not parse balanced parenthesized exponents (`D^(3+alpha)`) or comma-separated subscripts (`p_A,0`) without truncating or swallowing sibling tuple elements like `(p_A, ε)`.
- Prose surfaces without `$` delimiters (`StarterGallery`, `ChallengeHud`, `StoryHud`, and audited optimization/medical/AI widgets) rendered raw TeX commands and scripts verbatim because they lacked a shared snake-case-safe prose formatter.
- Plot overlays (`Callout::shapes`), snapped tooltips (`a11y.rs`, `a11y/tooltip.rs`), `DataTable` headers/tabs/virtualized rows (`data_table.rs`, `data_table_format.rs`, `data_table_poi.rs`), and `fit_overlay.rs` painted raw plain text strings instead of formatted `LayoutJob` galleys.
- `AccessKit` labels, `render_math_box_ui`, plot landmarks (`Role::GraphicsDocument`), and `TwinSlotLiveRegion` emitted raw TeX or ASCII syntax (`^`, `_`, `\frac`, `\alpha`) to screen readers instead of deterministic spoken prose.

## Decision

1. **Aligned Multi-Row Equations (`crates/04_bindings/egui_plot/src/latex_aligned.rs`)**:
   - Add `MathBox::Aligned` and an iterative parser for `\begin{aligned}...\end{aligned}` (plus `align`, `align*`, `gathered`, `cases`), `&` alignment markers, and `\\` row breaks, bounded by `MAX_LATEX_INPUT_BYTES`, `MAX_LATEX_DEPTH`, and `MAX_MATH_BOX_NODES`.
   - Measure and paint 2D aligned grids with RLRL column alignment (right-aligned LHS, left-aligned RHS so `=` aligns vertically) and provide `aligned_to_layout_job` fallback formatting.
2. **Balanced Script Parsing & Dollar-Free Prose Formatter (`crates/04_bindings/egui_plot/src/latex_prose.rs`)**:
   - Extend `read_plain_label_script` to parse `{...}`, balanced parenthesized exponents (`D^(3+alpha)`), and comma-separated subscripts (`p_A,0`) without swallowing `, ε` in `(p_A, ε)`.
   - Export `parse_prose_with_font` with an `is_snake_case_underscore` guard that preserves snake-case identifiers (`prime_p`, `g_na_bar`, `expected_growth_rate`, `p_a_base`) upright while formatting inline TeX commands and math scripts.
   - Route `StarterGallery`, `ChallengeHud`, `StoryHud`, and audited GUI panels (`qp_ui.rs`, `lp_ui.rs`, `nonlinear_ui.rs`, `opt_panel.rs`, `box_barrier.rs`) through `parse_prose_with_font` / `parse_plot_label_with_font`.
3. **Formatted Plot Overlays & Data Table (`egui_plot`)**:
   - Paint formatted `LayoutJob` galleys in `Callout::shapes`, snapped tooltip popups, `DataTable` headers/tabs/virtualized combo/POI rows, and `fit_overlay.rs`.
4. **Deterministic Screen-Reader Speech (`crates/04_bindings/egui_plot/src/latex_speech.rs`)**:
   - Export `format_math_for_speech` and `math_box_to_speech` to normalize TeX commands, fractions, powers, subscripts, and aligned equations into deterministic spoken text while preserving snake-case identifiers.
   - Attach spoken `WidgetInfo` / `AccessKit` labels in `render_math_box_ui`, plot `Role::GraphicsDocument` landmarks, `a11y.rs`, `data_table*.rs`, `fit_overlay.rs`, and `apps/math_explorer_gui/src/accessibility.rs` (`TwinSlotLiveRegion` on both native and `wasm32`) and `accessibility/tooltip.rs`.
   - Keep raw LaTeX verbatim in `.tex` clipboard copy and export payloads (`code_export_modal.rs`).

## Consequences

- **Positive**: Multi-row aligned equations, plot callouts, data tables, tooltips, and prose HUDs render consistent mathematical typography without adding any Cargo dependencies (preserving the 5 MB WASM budget), and screen readers receive clean spoken math across both native and web targets.
- **Neutral**: Existing `.tex` export payloads, solver APIs, and `api_baseline/` remain unchanged.
