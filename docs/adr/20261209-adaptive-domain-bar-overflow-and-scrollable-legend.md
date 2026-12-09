# ADR 20261209: Adaptive Overflow Domain Bar and Scrollable Plot Legend

## Status

Accepted (2026-12-09)

## Context

At narrow viewports (`320x480`) and 400% browser zoom, the persistent `domain_switcher_bar` (`apps/math_explorer_gui/src/app/domain_bar.rs`) rendered all academic domain menus, `Explore Catalog`, and the `Accessibility` button in a single non-wrapping horizontal row inside a fixed `34px` panel (`apps/math_explorer_gui/src/app/mod.rs`), causing horizontal clipping of controls and failing WCAG 2.2 SC 1.4.10 (Reflow) and SC 2.4.11 (Focus Not Obscured). Additionally, `Explore Catalog` and `Accessibility` did not enforce a `24x24px` minimum target floor, and `egui_plot`'s `LegendWidget::ui` (`crates/04_bindings/egui_plot/src/legend.rs`) dropped `min_row_h` from `24.0` to `0.0` on constrained-height plots instead of scrolling, failing WCAG 2.2 SC 2.5.8 (Target Size Minimum).

## Decision

1. **Adaptive Domain Bar Overflow (`apps/math_explorer_gui/src/app/domain_bar_overflow.rs` & `domain_bar.rs`)**:
   - Extracted layout width measurement, overflow partitioning, right-bar control rendering, and the `More Domains` menu into `domain_bar_overflow.rs` to keep `domain_bar.rs` under the 500-line ceiling.
   - `render_domain_switcher_bar` measures available width before rendering, preserves full inline layout on wide viewports, and on narrow viewports pins the active `AcademicDomain` button and right-aligned `Accessibility` button while routing overflow domains and `Explore Catalog` into a keyboard-accessible `More Domains` popup reusing `render_single_domain_submenu`.
   - Enforced `min_size(egui::vec2(24.0, 24.0))` on `Explore Catalog`, `More Domains`, and `render_domain_bar_accessibility_button` (`apps/math_explorer_gui/src/accessibility/popover.rs`).
2. **Scrollable 24px Plot Legend (`crates/04_bindings/egui_plot/src/legend.rs`)**:
   - Removed the `min_row_h = 0.0` fallback in `LegendWidget::ui` so every `LegendEntry` checkbox retains a `24.0px` minimum height on all plot heights.
   - Wrapped overflowing legend entries in `egui::ScrollArea::vertical().max_height(...).auto_shrink([true, true])` when `!full_targets_fit`, preserving `rendered_rect` reporting and calling `response.scroll_to_me(Some(Align::Center))` when a legend entry gains keyboard focus.

## Consequences

- The `domain_switcher_bar` remains a single `34px` row across `1920x1080`, `1280x720`, and `320x480` with zero horizontal clipping and full access to all domains, `Explore Catalog`, and `Accessibility`.
- Every `domain_switcher_bar` button and every `LegendEntry` checkbox meets the `24x24px` WCAG 2.2 SC 2.5.8 target size floor even on `320x160` constrained-height plots with six series.
- Headless AccessKit tests in `tests_domain_bar.rs` and `docked_header_and_fit_tests.rs` verify 320px reflow, overflow menu activation + live announcements, and constrained-height legend target sizing with zero overlap.
