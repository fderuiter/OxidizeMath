# ADR 20261208: Curated WCAG 2.2 AA Palettes and High Contrast Light Mode

## Status
Accepted (extends [ADR 0032](0032-high-contrast-focus-selection-and-raster-tokens.md); supersedes its neutral clause for unmodified Dark and Light `egui::Visuals`)

## Context
Although [ADR 0032](0032-high-contrast-focus-selection-and-raster-tokens.md) hardened `ThemeMode::HighContrast` focus rings, selection fills, and dark-canvas rasters, `ThemeMode::Dark` and `ThemeMode::Light` returned unmodified `egui::Visuals::dark()` and `egui::Visuals::light()`, leaving weak text, hyperlinks, warnings, errors, borderless `TextEdit` controls, and sensitivity progress bars below WCAG 2.2 SC 1.4.3 (`4.5:1`) and SC 1.4.11 (`3.0:1`). In addition:
1. `resolve_startup_theme` in [`apps/math_explorer_gui/src/app/theme.rs`](../../apps/math_explorer_gui/src/app/theme.rs) routed all `(forced-colors: active)` and `(prefers-contrast: more)` sessions to dark `ThemeMode::HighContrast` (`#000000`), even when `(prefers-color-scheme: light)` or `egui::Theme::Light` was active.
2. `egui_plot` gated `status_message_label` at `3.0:1` instead of `4.5:1`, generated theme-blind HSVA `PlotUi::auto_color` series below `3.0:1`, shipped low-contrast orange/pink `EXPORT_PALETTE` entries on white backgrounds, and used hardcoded `Color32::DARK_BLUE` and `Color32::from_gray` constants.
3. Fluid dynamics (LBM), morphogenesis mask overlays, and attention map gaps used low-contrast `Color32::from_gray` constants.

## Decision
1. **Add `ThemeMode::HighContrastLight` and Polarity-Preserving Startup Routing**:
   - Introduce `ThemeMode::HighContrastLight` (`"high-contrast-light"`, `#ffffff`) with stack-allocated `HIGH_CONTRAST_LIGHT_PALETTE` in [`apps/math_explorer_gui/src/app/palette.rs`](../../apps/math_explorer_gui/src/app/palette.rs), exposed in the Appearance menu, macOS menu, command palette, and web shell (`web_shell_contract.json`, `index.html`, `shell_themes.css`, `shell_a11y.css`, `shell_storage.js`).
   - Route light forced-colors and `prefers-contrast: more` + light preference states to `ThemeMode::HighContrastLight` while preserving `ThemeMode::from_visuals` roundtrips across all four modes.
2. **Curated `egui::Visuals` Across All Four Modes**:
   - Override `weak_text_color`, `fg_stroke`, `hyperlink_color`, `warn_fg_color`, `error_fg_color`, `code_bg_color`, `widgets.inactive.bg_stroke`, `widgets.noninteractive.bg_stroke`, and `selection` in [`apps/math_explorer_gui/src/app/palette.rs`](../../apps/math_explorer_gui/src/app/palette.rs) so every audited text token achieves `>= 4.5:1` and every control border achieves `>= 3.0:1`, while keeping ADR 0032's `HighContrast` selection tokens (`extreme_bg_color = BLACK`, `selection.bg_fill = rgb(0, 90, 158)`, `selection.stroke = 2px WHITE`) intact.
   - Recalibrate `SemanticPalette::progress_bar_fill` to hit `>= 3.0:1` against `panel_fill` and `extreme_bg_color` and `>= 4.5:1` against `selection.stroke.color` across all four modes.
3. **`egui_plot` Static Series Tables, 4.5:1 Status Gate, and Raster Token Hygiene**:
   - Gate `status_message_label` in [`crates/04_bindings/egui_plot/src/a11y.rs`](../../crates/04_bindings/egui_plot/src/a11y.rs) via `accessible_text_color` (`>= 4.5:1`).
   - Replace `PlotUi::auto_color` HSVA math in [`crates/04_bindings/egui_plot/src/plot_ui.rs`](../../crates/04_bindings/egui_plot/src/plot_ui.rs) and `EXPORT_PALETTE` in [`crates/04_bindings/egui_plot/src/export.rs`](../../crates/04_bindings/egui_plot/src/export.rs) with static zero-allocation WCAG-compliant tables.
   - Replace `Color32::DARK_BLUE`, `POI_DOT_GRAY`, and unguarded `Color32::from_gray` literals across `egui_plot` and GUI rasters, and enforce the ban in [`apps/math_explorer_gui/src/app/theme_palette_tests.rs`](../../apps/math_explorer_gui/src/app/theme_palette_tests.rs).

## Consequences
- **Positive**: All four `ThemeMode` variants satisfy WCAG 2.2 SC 1.4.3 (`4.5:1`) and SC 1.4.11 (`3.0:1`) with zero runtime heap allocations, and light forced-colors users receive a bright high-contrast canvas.
- **Neutral**: `ThemeMode::Dark` and `ThemeMode::Light` now return curated `egui::Visuals` instead of unmodified `egui::Visuals::dark()` / `egui::Visuals::light()`, superseding that specific neutral clause of [ADR 0032](0032-high-contrast-focus-selection-and-raster-tokens.md).
