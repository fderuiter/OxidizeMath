//! Viewport visibility synchronization keeping only active visible panes unsuspended.

use super::pane_slots::MAX_SECONDARY_PANES;
use super::{MathExplorerApp, SplitLayoutMode, ViewportLayout};

/// Resolves the effective [`ViewportLayout`], honoring legacy `split_layout_mode` overrides.
#[must_use]
#[oxidizemath::verified_engine::verified]
pub(super) fn effective_viewport_layout(app: &MathExplorerApp) -> ViewportLayout {
    if app.viewport_layout != ViewportLayout::Single {
        app.viewport_layout
    } else {
        match app.layout.split_layout_mode {
            SplitLayoutMode::Horizontal => ViewportLayout::SplitHorizontal,
            SplitLayoutMode::Vertical => ViewportLayout::SplitVertical,
            SplitLayoutMode::Single => ViewportLayout::Single,
        }
    }
}

/// Synchronizes background worker suspension across `app.tabs` and `SecondaryPaneSlots` so
/// only `active_primary_tab_index` in Pane 0 and instantiated `1..pane_count` secondary slots
/// remain unsuspended.
pub(super) fn sync_viewport_visibility(app: &mut MathExplorerApp) {
    let pane_count = effective_viewport_layout(app).pane_count();
    let active_primary = app.active_primary_tab_index();
    for (idx, tab) in app.tabs.iter_mut().enumerate() {
        tab.set_suspended(idx != active_primary);
    }
    for pane_idx in 1..=MAX_SECONDARY_PANES {
        let is_visible_pane = pane_idx < pane_count;
        if let Some(slot) = app.layout.pane_slots.slot_mut(pane_idx) {
            if let Some((_, ref mut active_tab)) = slot.active {
                active_tab.set_suspended(!is_visible_pane);
            }
        }
    }
}

#[cfg(test)]
#[path = "tests_visibility_suspension.rs"]
mod tests;
