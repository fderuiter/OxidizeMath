#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
/// AccessKit-to-DOM overlay projection and action-request bridge.
pub mod dom_overlay;
#[cfg(target_arch = "wasm32")]
pub(crate) mod dom_overlay_wasm;
/// Shared typed labeled control builders and panel/scrollbar AccessKit helpers.
pub mod labeled_controls;
/// `Accessibility & Speech` popover UI and top-bar trigger controls.
pub mod popover;
/// Opt-in, gain-linked speech synthesis controller with live-alert ducking.
pub mod speech;
/// WCAG 2.2 SC 1.4.13 & SC 4.1.3 widget tooltip traits and state helpers.
pub mod tooltip;
/// Incremental `accesskit_consumer` tree diffing and Shadow DOM patch/action translation.
pub mod tree_adapter;

#[cfg(test)]
use eframe::egui::WidgetText;

pub use self::labeled_controls::{
    attach_accessible_label, labeled_bounded_drag_value, labeled_combo_box, labeled_drag_angle,
    labeled_drag_value, labeled_text_edit, register_panel_resize_splitter,
    register_scroll_area_a11y,
};
pub use self::tooltip::{
    dismiss_widget_tooltip, is_action_announcement_active, is_tooltip_dismissed,
    layer_may_handle_escape, mark_tooltip_announced, set_action_announcement_active,
    show_accessible_widget_tooltip, AccessibleHoverText, AccessibleTheoryHover,
    ACTION_ANNOUNCED_KEY, TOOLTIP_ANNOUNCED_KEY, TOOLTIP_DISMISSED_KEY, TOOLTIP_HOVER_MARGIN,
};

/// State container modeling WAI-ARIA twin-slot ping-pong live-region alternation
/// with dedicated polite (`Role::Status`) and assertive (`Role::Alert`) channels.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TwinSlotLiveRegion {
    /// Active combined slot index (`0` or `1`) preserved for backwards-compatible inspection.
    pub active_slot: usize,
    /// Text contents of combined slot `0` and slot `1`.
    pub slots: [String; 2],
    /// Active polite channel slot index (`0` or `1`).
    pub polite_active_slot: usize,
    /// Dedicated polite twin-slot buffers (`Role::Status`, `Live::Polite`).
    pub polite_slots: [String; 2],
    /// Monotonic counter incremented on every polite announcement.
    pub polite_seq: u64,
    /// Active assertive channel slot index (`0` or `1`).
    pub assertive_active_slot: usize,
    /// Dedicated assertive twin-slot buffers (`Role::Alert`, `Live::Assertive`).
    pub assertive_slots: [String; 2],
    /// Monotonic counter incremented on every assertive announcement.
    pub assertive_seq: u64,
}

impl TwinSlotLiveRegion {
    /// Creates a new empty twin-slot live region.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Alternates to the sibling slot, clears the previous slot, and populates the new active slot.
    pub fn dispatch(&mut self, message: &str) -> usize {
        self.dispatch_with_priority(message, false)
    }

    /// Dispatches `message` to either the polite or assertive twin-slot channel while updating
    /// the unified `active_slot`/`slots` view for callers inspecting the latest announcement.
    pub fn dispatch_with_priority(&mut self, message: &str, is_assertive: bool) -> usize {
        let next_slot = 1 - self.active_slot;
        self.slots[self.active_slot].clear();
        self.slots[next_slot] = message.to_string();
        self.active_slot = next_slot;

        if is_assertive {
            let next_a = 1 - self.assertive_active_slot;
            self.assertive_slots[self.assertive_active_slot].clear();
            self.assertive_slots[next_a] = message.to_string();
            self.assertive_active_slot = next_a;
            self.assertive_seq = self.assertive_seq.wrapping_add(1);
        } else {
            let next_p = 1 - self.polite_active_slot;
            self.polite_slots[self.polite_active_slot].clear();
            self.polite_slots[next_p] = message.to_string();
            self.polite_active_slot = next_p;
            self.polite_seq = self.polite_seq.wrapping_add(1);
        }
        next_slot
    }

    /// Returns the active polite channel message (empty if none dispatched).
    #[must_use]
    pub fn active_polite_message(&self) -> &str {
        &self.polite_slots[self.polite_active_slot]
    }

    /// Returns the active assertive channel message (empty if none dispatched).
    #[must_use]
    pub fn active_assertive_message(&self) -> &str {
        &self.assertive_slots[self.assertive_active_slot]
    }
}

#[cfg(any(target_arch = "wasm32", test))]
fn next_live_slot(toggle: &std::sync::atomic::AtomicBool) -> usize {
    usize::from(toggle.fetch_xor(true, std::sync::atomic::Ordering::SeqCst))
}

#[cfg(target_arch = "wasm32")]
static POLITE_SLOT_TOGGLE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(target_arch = "wasm32")]
static ASSERTIVE_SLOT_TOGGLE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(target_arch = "wasm32")]
fn ensure_live_region_container(
    document: &web_sys::Document,
    body: &web_sys::HtmlElement,
    container_id: &str,
    role: &str,
    live: &str,
    slot0_id: &str,
    slot1_id: &str,
) {
    if document.get_element_by_id(container_id).is_some() {
        return;
    }
    let Ok(container) = document.create_element("div") else {
        return;
    };
    container.set_id(container_id);
    let _ = container.set_attribute("role", role);
    let _ = container.set_attribute("aria-live", live);
    let _ = container.set_attribute("aria-atomic", "true");
    let _ = container.set_attribute("class", "sr-only");
    let _ = container.set_attribute(
        "style",
        "position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap;",
    );
    for slot_id in [slot0_id, slot1_id] {
        if let Ok(slot) = document.create_element("span") {
            slot.set_id(slot_id);
            let _ = container.append_child(&slot);
        }
    }
    let _ = body.append_child(&container);
}

/// Initializes the WAI-ARIA polite and assertive live-region DOM containers on WebAssembly targets.
#[cfg(target_arch = "wasm32")]
pub fn init_accessibility_bridge() {
    use crate::web_shell_contract as wsc;
    if let Some(document) = web_sys::window().and_then(|w| w.document()) {
        if let Some(body) = document.body() {
            ensure_live_region_container(
                &document,
                &body,
                wsc::DOM_ID_ARIA_LIVE_POLITE,
                "status",
                "polite",
                wsc::DOM_ID_ARIA_LIVE_POLITE_SLOT_0,
                wsc::DOM_ID_ARIA_LIVE_POLITE_SLOT_1,
            );
            ensure_live_region_container(
                &document,
                &body,
                wsc::DOM_ID_ARIA_LIVE_ASSERTIVE,
                "alert",
                "assertive",
                wsc::DOM_ID_ARIA_LIVE_ASSERTIVE_SLOT_0,
                wsc::DOM_ID_ARIA_LIVE_ASSERTIVE_SLOT_1,
            );
        }
    }
    ensure_plot_live_bridge();
}

#[cfg(test)]
thread_local! {
    static TEST_ANNOUNCEMENTS: std::cell::RefCell<Vec<(String, String)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Initializes the `egui_plot` live-region announcer bridge on native targets.
#[cfg(not(target_arch = "wasm32"))]
pub fn init_accessibility_bridge() {
    ensure_plot_live_bridge();
}

/// Ensures `egui_plot` live messages route directly into [`TwinSlotLiveRegion`] and root `ctx` data.
pub fn ensure_plot_live_bridge() {
    egui_plot::set_live_region_announcer(|ctx, message, assertive| {
        if assertive {
            announce_live_assertive_status(ctx, message);
        } else {
            announce_live_status(ctx, message);
        }
    });
}

/// Synchronizes `aria_live_message` and `aria_live_assertive_message` temp keys on `ctx`
/// with [`TwinSlotLiveRegion`], optionally clearing previous-frame keys after dispatch.
pub fn sync_context_live_messages(ctx: &eframe::egui::Context, clear_keys: bool) {
    let should_clear = clear_keys && ctx.current_pass_index() == 0;
    if should_clear {
        set_action_announcement_active(ctx, false);
    }
    for (msg_key, flag_key, priority) in [
        ("aria_live_message", "aria_live_dispatched", "polite"),
        (
            "aria_live_assertive_message",
            "aria_live_assertive_dispatched",
            "assertive",
        ),
    ] {
        let pending = ctx.data_mut(|d| {
            let m_id = eframe::egui::Id::new(msg_key);
            let f_id = eframe::egui::Id::new(flag_key);
            let msg = d.get_temp::<String>(m_id);
            let dispatched = d.get_temp::<bool>(f_id).unwrap_or(false);
            if should_clear {
                d.remove::<String>(m_id);
                d.remove::<bool>(f_id);
            } else if msg.is_some() && !dispatched {
                d.insert_temp(f_id, true);
            }
            msg.filter(|_| !dispatched)
        });
        if let Some(msg) = pending {
            announce_status_with_priority(&msg, priority);
            if !should_clear {
                let slot = with_live_region(|r| r.active_slot);
                ctx.data_mut(|d| d.insert_temp(eframe::egui::Id::new("aria_live_slot"), slot));
            }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    if !clear_keys {
        mount_native_accesskit_live_nodes(ctx);
    }
}

/// Mounts persistent `Role::Status` (`Live::Polite`) and `Role::Alert` (`Live::Assertive`)
/// atomic live nodes in the native `AccessKit` tree backed by [`TwinSlotLiveRegion`].
#[cfg(not(target_arch = "wasm32"))]
pub fn mount_native_accesskit_live_nodes(ctx: &eframe::egui::Context) {
    let (polite_slots, assertive_slots) =
        with_live_region(|r| (r.polite_slots.clone(), r.assertive_slots.clone()));
    for (idx, text) in polite_slots.iter().enumerate() {
        let id = eframe::egui::Id::new(("oxidize_accesskit_live_polite", idx));
        ctx.accesskit_node_builder(id, |builder| {
            builder.set_role(eframe::egui::accesskit::Role::Status);
            builder.set_live(eframe::egui::accesskit::Live::Polite);
            builder.set_live_atomic();
            builder.set_label(text.as_str());
            builder.set_value(text.as_str());
        });
    }
    for (idx, text) in assertive_slots.iter().enumerate() {
        let id = eframe::egui::Id::new(("oxidize_accesskit_live_assertive", idx));
        ctx.accesskit_node_builder(id, |builder| {
            builder.set_role(eframe::egui::accesskit::Role::Alert);
            builder.set_live(eframe::egui::accesskit::Live::Assertive);
            builder.set_live_atomic();
            builder.set_label(text.as_str());
            builder.set_value(text.as_str());
        });
    }
}

thread_local! {
    static LIVE_REGION: std::cell::RefCell<TwinSlotLiveRegion> =
        std::cell::RefCell::new(TwinSlotLiveRegion::new());
}

/// Inspects the thread-local [`TwinSlotLiveRegion`] state backing screen-reader announcements.
pub fn with_live_region<R>(f: impl FnOnce(&TwinSlotLiveRegion) -> R) -> R {
    LIVE_REGION.with(|region| f(&region.borrow()))
}

/// Dispatches a polite status message to the WAI-ARIA twin-slot live region.
#[cfg(target_arch = "wasm32")]
pub fn announce_status(message: &str) {
    announce_status_with_priority(message, "polite");
}

/// Dispatches a `"polite"` or `"assertive"` message to the WAI-ARIA twin-slot live region.
#[cfg(target_arch = "wasm32")]
pub fn announce_status_with_priority(message: &str, priority: &str) {
    #[cfg(test)]
    TEST_ANNOUNCEMENTS.with(|a| {
        a.borrow_mut()
            .push((message.to_string(), priority.to_string()));
    });

    let is_assertive =
        priority.eq_ignore_ascii_case("assertive") || priority.eq_ignore_ascii_case("alert");
    speech::notify_live_announcement(is_assertive);

    LIVE_REGION.with(|region| {
        let mut r = region.borrow_mut();
        let active = r.dispatch_with_priority(message, is_assertive);
        let _ = &r.slots[active];
    });

    if let Some(window) = web_sys::window() {
        if let Some(document) = window.document() {
            let container_id = if is_assertive {
                crate::web_shell_contract::DOM_ID_ARIA_LIVE_ASSERTIVE
            } else {
                crate::web_shell_contract::DOM_ID_ARIA_LIVE_POLITE
            };

            if document.get_element_by_id(container_id).is_none() {
                init_accessibility_bridge();
            }

            let toggle = if is_assertive {
                &ASSERTIVE_SLOT_TOGGLE
            } else {
                &POLITE_SLOT_TOGGLE
            };
            let slot_idx = next_live_slot(toggle);
            let sibling_idx = 1 - slot_idx;

            let active_id = format!("{container_id}-slot-{slot_idx}");
            let sibling_id = format!("{container_id}-slot-{sibling_idx}");

            if let Some(sibling_slot) = document.get_element_by_id(&sibling_id) {
                sibling_slot.set_text_content(Some(""));
            }

            if let Some(active_slot) = document.get_element_by_id(&active_id) {
                active_slot.set_text_content(Some(message));
            }
        }
    }
}

/// Dispatches a polite status message to the thread-local [`TwinSlotLiveRegion`].
#[cfg(not(target_arch = "wasm32"))]
pub fn announce_status(message: &str) {
    announce_status_with_priority(message, "polite");
}

/// Dispatches a `"polite"` or `"assertive"` status message to the thread-local [`TwinSlotLiveRegion`].
#[cfg(not(target_arch = "wasm32"))]
pub fn announce_status_with_priority(message: &str, priority: &str) {
    let is_assertive =
        priority.eq_ignore_ascii_case("assertive") || priority.eq_ignore_ascii_case("alert");
    speech::notify_live_announcement(is_assertive);
    LIVE_REGION.with(|region| {
        let mut r = region.borrow_mut();
        let active = r.dispatch_with_priority(message, is_assertive);
        let _ = &r.slots[active];
    });
    #[cfg(test)]
    TEST_ANNOUNCEMENTS.with(|a| {
        a.borrow_mut()
            .push((message.to_string(), priority.to_string()));
    });
}

pub use popover::emit_live_region_accesskit_nodes;

/// Returns all recorded `(message, priority)` status announcements for the current test thread.
#[cfg(test)]
pub(crate) fn all_announcements() -> Vec<(String, String)> {
    TEST_ANNOUNCEMENTS.with(|a| a.borrow().clone())
}

/// Clears all recorded status announcements and resets the twin-slot live region for the current test thread.
#[cfg(test)]
pub(crate) fn clear_test_announcements() {
    LIVE_REGION.with(|region| {
        *region.borrow_mut() = TwinSlotLiveRegion::new();
    });
    TEST_ANNOUNCEMENTS.with(|a| a.borrow_mut().clear());
}

pub(crate) fn announce_tooltip_status(ctx: &eframe::egui::Context, message: &str) {
    announce_status(message);
    let active_slot = with_live_region(|r| r.active_slot);
    ctx.data_mut(|d| {
        d.insert_temp(
            eframe::egui::Id::new("aria_live_message"),
            message.to_owned(),
        );
        d.insert_temp(eframe::egui::Id::new("aria_live_slot"), active_slot);
        d.insert_temp(eframe::egui::Id::new("aria_live_dispatched"), true);
    });
}

/// Announces a polite status message to the live region, records the action-announcement
/// guard for the current frame, and stores the message in `ctx` temp data.
pub fn announce_live_status(ctx: &eframe::egui::Context, message: impl Into<String>) {
    let message = message.into();
    set_action_announcement_active(ctx, true);
    announce_status(&message);
    let active_slot = with_live_region(|r| r.active_slot);
    ctx.data_mut(|d| {
        d.insert_temp(eframe::egui::Id::new("aria_live_message"), message);
        d.insert_temp(eframe::egui::Id::new("aria_live_slot"), active_slot);
        d.insert_temp(eframe::egui::Id::new("aria_live_dispatched"), true);
    });
}

/// Announces an assertive alert message to the live region, records the action-announcement
/// guard for the current frame, and stores the message in `ctx` temp data.
pub fn announce_live_assertive_status(ctx: &eframe::egui::Context, message: impl Into<String>) {
    let message = message.into();
    set_action_announcement_active(ctx, true);
    announce_status_with_priority(&message, "assertive");
    let active_slot = with_live_region(|r| r.active_slot);
    ctx.data_mut(|d| {
        d.insert_temp(
            eframe::egui::Id::new("aria_live_assertive_message"),
            message,
        );
        d.insert_temp(eframe::egui::Id::new("aria_live_slot"), active_slot);
        d.insert_temp(
            eframe::egui::Id::new("aria_live_assertive_dispatched"),
            true,
        );
    });
}

/// Attaches `WidgetInfo` and `AccessKit` node metadata (`role`, `label`, and optional `value`)
/// to a custom canvas or visualization widget.
pub fn register_canvas_accessibility(
    ui: &eframe::egui::Ui,
    response: &eframe::egui::Response,
    role: eframe::egui::accesskit::Role,
    label: &str,
    value: Option<&str>,
) {
    let mut info =
        eframe::egui::WidgetInfo::labeled(eframe::egui::WidgetType::Other, ui.is_enabled(), label);
    if let Some(val) = value {
        info.current_text_value = Some(val.to_string());
    }
    response.widget_info({
        let info = info.clone();
        move || info.clone()
    });
    ui.ctx().data_mut(|d| {
        d.insert_temp(response.id.with("canvas_widget_info"), info);
    });
    ui.ctx().accesskit_node_builder(response.id, |builder| {
        builder.set_role(role);
        builder.set_label(label);
        if let Some(val) = value {
            builder.set_value(val);
        }
    });
}

/// Paints a high-contrast focus ring inside `response.rect` when the widget holds keyboard focus.
pub fn paint_canvas_focus_ring(ui: &eframe::egui::Ui, response: &eframe::egui::Response) {
    if response.has_focus() {
        let color = crate::app::SemanticPalette::from_visuals(ui.visuals()).accent;
        ui.painter().rect_stroke(
            response.rect,
            2.0_f32,
            eframe::egui::Stroke::new(2.0_f32, color),
            eframe::egui::StrokeKind::Inside,
        );
    }
}

/// Locks horizontal and vertical arrow keys to `response.id` strictly while focused,
/// leaving `Tab` and `Escape` unlocked so keyboard traversal is never trapped.
pub fn lock_canvas_arrow_keys(ui: &eframe::egui::Ui, response: &eframe::egui::Response) {
    if response.has_focus() {
        if response.gained_focus() {
            ui.ctx().request_repaint();
        }
        ui.memory_mut(|m| {
            m.set_focus_lock_filter(
                response.id,
                eframe::egui::EventFilter {
                    tab: false,
                    horizontal_arrows: true,
                    vertical_arrows: true,
                    escape: false,
                },
            );
        });
    }
}

#[cfg(test)]
#[path = "accessibility_tests.rs"]
mod tests;

#[cfg(test)]
mod adapter_tests;
