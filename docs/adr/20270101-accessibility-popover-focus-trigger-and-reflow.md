# ADR: Accessibility Popover Focus Transfer, Menu Trigger Capture, and 320x256 Reflow

## Status

Accepted (2027-01-01)

## Context

The floating `Accessibility & Speech` popover in `apps/gui_framework/src/accessibility/popover.rs` had three WCAG 2.2 AA defects:
1. Opening the floating popover exposed `Role::Dialog` without moving initial keyboard focus into the popover after its `egui::Area` sizing pass.
2. Pinning the floating popover from `render_menu_bar_accessibility_button` toggled `*show_popover` and closed the menu without recording `pending_trigger` in `PopoverFocusState` or announcing live status, so dismissing via `Escape` or `Close` failed to restore focus to the top menu bar `Accessibility` button.
3. The floating `egui::Area` hardcoded a 320px outer width anchored at `x >= 12.0` with no vertical `egui::ScrollArea`, and hardcoded slider/menu minimum widths, causing horizontal overflow and vertical control clipping on `320x256` CSS viewports (400% zoom at 1280x1024).

## Decision

1. **Apply one-shot initial focus on the first non-sizing pass in `apps/gui_framework/src/accessibility/popover.rs`**:
   - Extend `PopoverFocusState` with `initial_focus_applied: bool`, resetting it whenever the popover opens (`record_open_popover_focus`) or closes (`dismiss_accessibility_popover`, `restore_closed_popover_focus`).
   - On the first non-sizing pass (`!ui.is_sizing_pass() && !initial_focus_applied`), surrender prior focus, request focus on the popover `Close` button (`ctx.memory_mut(|m| m.request_focus(close_id))`), and set `initial_focus_applied = true` so subsequent frames preserve user tab navigation.
2. **Capture the menu bar trigger and announce live status**:
   - Extract `record_pending_trigger_and_announce` shared by `render_domain_bar_accessibility_button` and `render_menu_bar_accessibility_button`.
   - Capture the `InnerResponse` of `ui.menu_button("Accessibility", ...)` in `render_menu_bar_accessibility_button`; when pinning toggles `*show_popover`, record `menu_resp.response.id` in `PopoverFocusState.pending_trigger` (when opening) and announce open/closed status.
3. **Clamp layout widths and add bounded vertical scrolling**:
   - Clamp popover outer width to `<= 320.0` and `<= (screen.width() - 16.0).max(0.0)`, clamp anchor X within `[screen.min.x + 8.0, (screen.max.x - outer_w - 8.0).max(screen.min.x + 8.0)]`, and set inner width from `outer_w - frame_margin.sum().x`.
   - Wrap popover controls in `egui::ScrollArea::vertical()` bounded by `(screen.max.y - anchor.y - frame_margin.sum().y - 12.0).max(96.0)`.
   - Clamp menu min-width and slider widths in `render_speech_volume_row` and `render_speech_rate_row` so narrow viewports never overflow horizontally.
   - Keep the popover non-modal (`Role::Dialog` without `set_modal()`), preserve `Key::Escape` stacking priority, and keep `plot_workbench::ModalLifecycle` unchanged.
4. **Add headless regression tests**:
   - Extend `apps/math_explorer_gui/src/shell_tests/accessibility_modal_tests.rs` and its sibling submodule `apps/math_explorer_gui/src/shell_tests/accessibility_modal_tests/popover_reflow_tests.rs` (keeping every Rust source file at or below 500 lines) to verify initial focus transfer to `Close` after the sizing pass, focus restoration to the menu bar `Accessibility` button on `Escape` and `Close`, and `320x256` viewport reflow with vertical scrolling and zero horizontal overflow.

## Consequences

- Keyboard and screen-reader users receive immediate focus on the popover `Close` button upon opening without losing tab navigation on subsequent frames.
- Dismissing a menu-pinned popover restores focus reliably to the top menu bar `Accessibility` trigger.
- Low-vision users at 400% zoom (`320x256`) can reach all popover controls via vertical scrolling with zero horizontal overflow, while canvas interaction and modal `Escape` stacking priority remain unchanged.
