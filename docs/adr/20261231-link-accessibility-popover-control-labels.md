# ADR: Link Accessible Labels to Accessibility Popover Controls

## Status

Accepted (2026-12-31)

## Context

Four focusable controls in `apps/gui_framework/src/accessibility/popover.rs` (`render_voice_toggle_row`, `render_speech_volume_row`, `render_speech_rate_row`, and `render_ducking_toggle_row`) rendered separate `ui.label(...)` widgets without linking programmatic AccessKit names to their checkboxes or sliders. Both checkboxes passed empty strings to `ui.checkbox`, and both sliders omitted `.text(...)`. Because `accessible_name` in `apps/gui_framework/src/accessibility/tree_adapter.rs` resolves names only from `node.label()`, `node.labelled_by()`, or `node.value()`, and `accessible_hover_text` only renders tooltips and polite live announcements, screen readers and AccessKit consumers saw empty names for all four controls across both the floating `Accessibility & Speech` popover and the top menu bar `Accessibility` menu, violating WCAG 2.2 SC 4.1.2 (Name, Role, Value, Level A).

## Decision

1. **Link sibling labels via `.labelled_by(label_resp.id)` in `apps/gui_framework/src/accessibility/popover.rs`**:
   - Capture the `egui::Response` from `ui.label("Voice Readout")` in `render_voice_toggle_row` and chain `.labelled_by(label_resp.id)` onto the checkbox response while preserving the empty string and `.accessible_hover_text(...)`.
   - Capture the `egui::Response` from `ui.label("Speech Volume (Linked to Gain)")` in `render_speech_volume_row` and chain `.labelled_by(label_resp.id)` onto the `egui::Slider` response inside `ui.add_enabled_ui(...)` while preserving `.show_value(false)`.
   - Capture the `egui::Response` from `ui.label("Speech Rate")` in `render_speech_rate_row` and chain `.labelled_by(label_resp.id)` onto the `egui::Slider` response while preserving `.show_value(false)`.
   - Capture the `egui::Response` from `ui.label("Duck Speech During Live Alerts")` in `render_ducking_toggle_row` and chain `.labelled_by(label_resp.id)` onto the checkbox response while preserving the empty string and `.accessible_hover_text(...)`.
2. **Add headless AccessKit regression tests in `apps/gui_framework/src/accessibility/adapter_tests.rs`**:
   - Verify non-empty exact `accessible_name` values and roles (`Role::CheckBox` / `Role::Slider`) for all four controls across both `render_accessibility_popover_contents` and two-frame `egui::Area` rendering via `render_accessibility_popover`, covering both disabled and enabled states for the `Speech Volume (Linked to Gain)` slider.
   - Move two unmodified non-popover unit tests out of `adapter_tests.rs` into sibling test modules (`apps/gui_framework/src/accessibility/speech_tests.rs` and `apps/gui_framework/src/accessibility_tests.rs`) to remain within the 500-line file-length ceiling.

## Consequences

- Every focusable control in both the floating `Accessibility & Speech` popover and the top menu bar `Accessibility` menu exposes a clear programmatic name in AccessKit without altering visual layout, slider widths, tooltips, or live announcements.
- Regression coverage guards both enabled and disabled control states and two-frame `egui::Area` AccessKit emission.
