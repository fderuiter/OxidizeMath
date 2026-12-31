//! Pane keyboard/text/IME/clipboard masking while an `Order::Foreground` modal is active.

use egui::{Context, Event, Id, Key, LayerId, Order};

use super::active_top_modal_layer;

const MASKED_PANE_INPUT_KEY: &str = "egui_plot_masked_pane_input";

#[derive(Clone, Default)]
struct MaskedPaneInput {
    events: Vec<Event>,
    keys_down: Vec<Key>,
}

fn is_pane_scoped_event(ev: &Event) -> bool {
    matches!(
        ev,
        Event::Key { .. }
            | Event::Text(_)
            | Event::Ime(_)
            | Event::Copy
            | Event::Cut
            | Event::Paste(_)
    )
}

fn drain_pane_scoped_input(ctx: &Context) -> MaskedPaneInput {
    ctx.input_mut(|i| {
        let mut kept = Vec::with_capacity(i.events.len());
        let mut stashed = Vec::new();
        for ev in i.events.drain(..) {
            if is_pane_scoped_event(&ev) {
                stashed.push(ev);
            } else {
                kept.push(ev);
            }
        }
        i.events = kept;
        let keys_down = i.keys_down.drain().collect();
        MaskedPaneInput {
            events: stashed,
            keys_down,
        }
    })
}

/// Runs `f` while temporarily masking keyboard, text, IME, and clipboard events when `allow_input`
/// is `false`, stashing them so the topmost [`Order::Foreground`] [`super::ModalLifecycle`] can
/// unmask them.
pub fn with_masked_pane_input<R>(ctx: &Context, allow_input: bool, f: impl FnOnce() -> R) -> R {
    if allow_input {
        return f();
    }
    let has_pane_input =
        ctx.input(|i| !i.keys_down.is_empty() || i.events.iter().any(is_pane_scoped_event));
    if !has_pane_input {
        return f();
    }

    let stash_id = Id::unique(MASKED_PANE_INPUT_KEY);
    let stashed = drain_pane_scoped_input(ctx);
    let prev_stash = ctx.data_mut(|d| {
        let prev = d.get_temp::<MaskedPaneInput>(stash_id);
        d.insert_temp(stash_id, stashed);
        prev
    });

    let out = f();

    let remaining = ctx.data_mut(|d| {
        let rem = d.get_temp::<MaskedPaneInput>(stash_id);
        if let Some(prev) = prev_stash {
            d.insert_temp(stash_id, prev);
        } else {
            d.remove::<MaskedPaneInput>(stash_id);
        }
        rem
    });
    if let Some(rem) = remaining
        && (!rem.events.is_empty() || !rem.keys_down.is_empty())
    {
        ctx.input_mut(|i| {
            i.events.extend(rem.events);
            i.keys_down.extend(rem.keys_down);
        });
    }
    out
}

pub(super) fn with_unmasked_top_modal_input<R>(
    ctx: &Context,
    modal_id: Id,
    f: impl FnOnce() -> R,
) -> R {
    let modal_layer = LayerId::new(Order::Foreground, modal_id);
    if active_top_modal_layer(ctx) != Some(modal_layer) {
        return f();
    }
    let stash_id = Id::unique(MASKED_PANE_INPUT_KEY);
    let Some(stashed) = ctx.data_mut(|d| {
        let cur = d.get_temp::<MaskedPaneInput>(stash_id);
        d.remove::<MaskedPaneInput>(stash_id);
        cur
    }) else {
        return f();
    };

    ctx.input_mut(|i| {
        i.events.extend(stashed.events);
        i.keys_down.extend(stashed.keys_down);
    });
    let out = f();
    let remaining = drain_pane_scoped_input(ctx);
    ctx.data_mut(|d| d.insert_temp(stash_id, remaining));
    out
}
