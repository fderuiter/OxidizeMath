//! Shared WCAG 2.2 SC 1.4.13 & SC 4.1.3 widget tooltip controller.
//!
//! Tracks per-widget `tooltip_dismissed` and `a11y_tooltip_announced` flags in
//! [`egui::Context`] temporary data, renders hover-persistent (`SCR39`) popups
//! on pointer hover or keyboard focus via [`egui::Tooltip::for_widget`], gates
//! `Key::Escape` dismissal against [`crate::modal_lifecycle::active_top_modal_layer`] and open
//! popups, and suppresses tooltip speech during action-announcement frames.

use egui::{
    AreaState, Context, Id, Key, LayerId, Modifiers, Order, Popup, Response, Tooltip, WidgetText,
};

/// Context temporary-data flag set when an action status message is dispatched on the current frame.
pub const ACTION_ANNOUNCED_KEY: &str = "aria_action_announced";

/// Context temporary-data flag set while programmatic region focus (`F6`) parks on a pane's first widget.
pub const SUPPRESS_FOCUS_TOOLTIP_KEY: &str = "a11y_suppress_focus_tooltip";

/// Per-widget temporary-data suffix recording `Key::Escape` dismissal until hover and focus end.
pub const TOOLTIP_DISMISSED_KEY: &str = "tooltip_dismissed";

/// Per-widget temporary-data suffix recording whether entry speech has already fired.
pub const TOOLTIP_ANNOUNCED_KEY: &str = "a11y_tooltip_announced";

/// Pointer hover margin in logical pixels keeping an open tooltip visible (`SCR39`).
pub const TOOLTIP_HOVER_MARGIN: f32 = 8.0;

/// Marks `widget_id`'s tooltip as already announced for the current active hover/focus session.
pub fn mark_tooltip_announced(ctx: &Context, widget_id: Id) {
    ctx.data_mut(|d| d.insert_temp(widget_id.with(TOOLTIP_ANNOUNCED_KEY), true));
}

/// Sets or clears the programmatic pane-focus tooltip suppression guard on `ctx`.
pub fn set_programmatic_focus_tooltip_suppressed(ctx: &Context, suppressed: bool) {
    ctx.data_mut(|d| {
        let key = Id::unique(SUPPRESS_FOCUS_TOOLTIP_KEY);
        if suppressed {
            d.insert_temp(key, true);
        } else {
            d.remove::<bool>(key);
        }
    });
}

fn is_programmatic_focus_tooltip_suppressed(ctx: &Context) -> bool {
    ctx.data(|d| {
        d.get_temp::<bool>(Id::unique(SUPPRESS_FOCUS_TOOLTIP_KEY))
            .unwrap_or(false)
    })
}

/// Marks `widget_id`'s tooltip as dismissed and announced for the current active session.
pub fn dismiss_widget_tooltip(ctx: &Context, widget_id: Id) {
    ctx.data_mut(|d| {
        d.insert_temp(widget_id.with(TOOLTIP_DISMISSED_KEY), true);
        d.insert_temp(widget_id.with(TOOLTIP_ANNOUNCED_KEY), true);
    });
}

/// Returns `true` when `widget_id`'s tooltip is currently dismissed via `Key::Escape`.
#[must_use]
pub fn is_tooltip_dismissed(ctx: &Context, widget_id: Id) -> bool {
    ctx.data(|d| {
        d.get_temp::<bool>(widget_id.with(TOOLTIP_DISMISSED_KEY))
            .unwrap_or(false)
    })
}

/// Returns `true` when a user or system action has emitted a status announcement on this frame.
#[must_use]
pub fn is_action_announcement_active(ctx: &Context) -> bool {
    ctx.data(|d| {
        d.get_temp::<bool>(Id::unique(ACTION_ANNOUNCED_KEY))
            .unwrap_or(false)
    })
}

/// Sets or clears the per-frame action-announcement guard on `ctx`.
pub fn set_action_announcement_active(ctx: &Context, active: bool) {
    ctx.data_mut(|d| {
        let key = Id::unique(ACTION_ANNOUNCED_KEY);
        if active {
            d.insert_temp(key, true);
        } else {
            d.remove::<bool>(key);
        }
    });
}

/// Returns `true` when `layer_id` is permitted to show tooltips or consume `Key::Escape`
/// without stealing input from an active [`crate::modal_lifecycle::ModalLifecycle`] dialog.
#[must_use]
pub fn layer_may_handle_escape(ctx: &Context, layer_id: LayerId) -> bool {
    match crate::modal_lifecycle::active_top_modal_layer(ctx) {
        None => true,
        Some(top_modal) => {
            top_modal == layer_id
                || layer_id.order > top_modal.order
                || (layer_id.order == Order::Foreground && Popup::is_id_open(ctx, layer_id.id))
        }
    }
}

pub(crate) fn is_tooltip_area_hovered(ctx: &Context, parent_id: Id, margin: f32) -> bool {
    if !Tooltip::was_tooltip_open_last_frame(ctx, parent_id) {
        return false;
    }
    let tooltip_id = Tooltip::tooltip_id(parent_id, 0);
    let Some(area) = AreaState::load(ctx, tooltip_id) else {
        return false;
    };
    ctx.input(|i| {
        i.pointer
            .hover_pos()
            .is_some_and(|pos| area.rect().expand(margin).contains(pos))
    })
}

fn clear_inactive_tooltip_flags(
    ctx: &Context,
    dismissed_id: Id,
    announced_id: Id,
    dismissed: bool,
) {
    ctx.data_mut(|d| {
        if dismissed {
            d.insert_temp(dismissed_id, false);
        }
        d.insert_temp(announced_id, false);
    });
}

fn try_dismiss_tooltip(
    response: &Response,
    dismissed_id: Id,
    announced_id: Id,
    can_dismiss: bool,
    dismissed: bool,
) -> bool {
    if !can_dismiss
        || dismissed
        || !response
            .ctx
            .input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape))
    {
        return false;
    }
    if response.lost_focus() {
        response.request_focus();
    }
    response.ctx.data_mut(|d| {
        d.insert_temp(dismissed_id, true);
        d.insert_temp(announced_id, false);
    });
    true
}

fn render_widget_tooltip_popup(
    response: &Response,
    widget_text: WidgetText,
    in_foreground_popup: bool,
) {
    let width = response.ctx.global_style().spacing.tooltip_width;
    let mut tooltip = Tooltip::for_widget(response).gap(6.0);
    if in_foreground_popup {
        tooltip.popup = tooltip.popup.align(egui::RectAlign::RIGHT_START);
    }
    tooltip.show(|ui| {
        ui.set_max_width(width);
        ui.add(egui::Label::new(widget_text));
    });
}

fn is_pointer_clicking(ctx: &Context) -> bool {
    ctx.input(|i| i.pointer.any_down() || i.pointer.any_pressed() || i.pointer.any_released())
}

struct TooltipFrameFlags {
    dismissed_id: Id,
    announced_id: Id,
    dismissed: bool,
    already_announced: bool,
    any_popup_open: bool,
}

fn should_display_widget_tooltip(response: &Response, flags: &TooltipFrameFlags) -> bool {
    let blocked_by_popup = flags.any_popup_open && response.layer_id.order < Order::Foreground;
    if blocked_by_popup || !layer_may_handle_escape(&response.ctx, response.layer_id) {
        clear_inactive_tooltip_flags(
            &response.ctx,
            flags.dismissed_id,
            flags.announced_id,
            flags.dismissed,
        );
        return false;
    }
    let was_open = Tooltip::was_tooltip_open_last_frame(&response.ctx, response.id);
    let trigger_hovered = if response.enabled() {
        response.hovered()
    } else {
        response.contains_pointer()
    };
    let is_focused = response.has_focus() || response.ctx.memory(|m| m.has_focus(response.id));
    let popup_hovered = is_tooltip_area_hovered(&response.ctx, response.id, TOOLTIP_HOVER_MARGIN);
    let active = trigger_hovered || is_focused || popup_hovered;
    let escape_on_loss = (was_open || flags.already_announced)
        && !flags.dismissed
        && response.lost_focus()
        && response.ctx.input(|i| i.key_pressed(Key::Escape));

    if try_dismiss_tooltip(
        response,
        flags.dismissed_id,
        flags.announced_id,
        active || escape_on_loss,
        flags.dismissed,
    ) {
        return false;
    }
    if response.clicked() || response.dragged() {
        dismiss_widget_tooltip(&response.ctx, response.id);
        return false;
    }
    if trigger_hovered && is_pointer_clicking(&response.ctx) {
        mark_tooltip_announced(&response.ctx, response.id);
        return false;
    }
    if is_focused && !trigger_hovered && is_programmatic_focus_tooltip_suppressed(&response.ctx) {
        dismiss_widget_tooltip(&response.ctx, response.id);
        return false;
    }
    if !active {
        clear_inactive_tooltip_flags(
            &response.ctx,
            flags.dismissed_id,
            flags.announced_id,
            flags.dismissed,
        );
        return false;
    }
    !flags.dismissed
}

/// Shared WCAG 1.4.13 / 4.1.3 widget tooltip controller used across `plot_workbench` and GUI apps.
///
/// Evaluates `resolve_payload` only when the tooltip is actively displayed (preserving zero
/// allocations on inactive frames), renders a hover-persistent popup via [`Tooltip::for_widget`],
/// dispatches `announce_fn` at most once per hover/focus entry unless suppressed by an active
/// action announcement, and consumes `Key::Escape` while preserving widget focus.
pub fn show_accessible_widget_tooltip<V, S>(
    response: &Response,
    resolve_payload: impl FnOnce() -> (V, S),
    announce_fn: impl FnOnce(&Context, &str),
) where
    V: Into<WidgetText>,
    S: AsRef<str>,
{
    let dismissed_id = response.id.with(TOOLTIP_DISMISSED_KEY);
    let announced_id = response.id.with(TOOLTIP_ANNOUNCED_KEY);
    let (dismissed, already_announced) = response.ctx.data(|d| {
        (
            d.get_temp::<bool>(dismissed_id).unwrap_or(false),
            d.get_temp::<bool>(announced_id).unwrap_or(false),
        )
    });
    let flags = TooltipFrameFlags {
        dismissed_id,
        announced_id,
        dismissed,
        already_announced,
        any_popup_open: Popup::is_any_open(&response.ctx),
    };
    if !should_display_widget_tooltip(response, &flags) {
        return;
    }

    let (visual_into, speech_ref) = resolve_payload();
    let widget_text = visual_into.into();
    let speech = speech_ref.as_ref();
    if !flags.already_announced {
        if !is_action_announcement_active(&response.ctx) && !speech.is_empty() {
            announce_fn(&response.ctx, speech);
        }
        mark_tooltip_announced(&response.ctx, response.id);
    }

    let in_fg_popup = flags.any_popup_open && response.layer_id.order == Order::Foreground;
    render_widget_tooltip_popup(response, widget_text, in_fg_popup);
}

/// Extension trait adding WCAG 2.2 SC 1.4.13 compliant tooltips to [`Response`].
pub trait AccessibleTooltipExt {
    /// Displays a tooltip on pointer hover or keyboard focus that stays open
    /// while hovering the popup and dismisses cleanly on `Key::Escape`.
    fn accessible_tooltip(self, text: impl Into<WidgetText>) -> Self;
}

impl AccessibleTooltipExt for Response {
    fn accessible_tooltip(self, text: impl Into<WidgetText>) -> Self {
        show_accessible_widget_tooltip(
            &self,
            || {
                let widget_text = text.into();
                let raw = widget_text.text().to_owned();
                let spoken = crate::latex::format_math_for_speech(&raw);
                let visual = match widget_text {
                    WidgetText::LayoutJob(_) | WidgetText::Galley(_) => widget_text,
                    _ => {
                        let style = self.ctx.global_style();
                        let font_id = egui::TextStyle::Body.resolve(&style);
                        let color = style.visuals.text_color();
                        WidgetText::from(crate::latex::parse_prose_with_font(&raw, font_id, color))
                    }
                };
                (visual, spoken)
            },
            |ctx, plain| super::emit_plot_tooltip_message(ctx, plain.to_owned()),
        );
        self
    }
}
