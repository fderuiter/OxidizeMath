#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{MathExplorerApp, SharedTabJson, ViewportLayout};
use eframe::egui;

pub(super) fn clone_pane_to(app: &mut MathExplorerApp, src_pane: usize, dst_pane: usize) -> bool {
    if src_pane >= 4 || dst_pane >= 4 || src_pane == dst_pane || app.tabs.is_empty() {
        return false;
    }
    let Some((src_tab_idx, tab_name, saved_json)) = snapshot_pane_for_clone(app, src_pane) else {
        return false;
    };

    app.clear_active_pane_caches();
    while app.layout.pane_tabs.len() < 4 {
        let next_idx = app
            .layout
            .pane_tabs
            .len()
            .min(app.tabs.len().saturating_sub(1));
        app.layout.pane_tabs.push(next_idx);
    }
    app.layout.pane_tabs[dst_pane] = src_tab_idx;
    if dst_pane == 0 {
        app.selected_tab = src_tab_idx;
    } else if dst_pane == 1 {
        app.layout.secondary_tab = src_tab_idx;
    }

    apply_cloned_state_to_pane(app, dst_pane, src_tab_idx, &tab_name, saved_json.as_ref());
    app.buses.pipeline_dag.on_clone_pane(src_pane, dst_pane);
    app.buses.workspace_bus.clear_pane(dst_pane);
    app.prune_incompatible_pipeline_links();
    app.tab_state_cache.invalidate_tab(&tab_name);
    app.clear_active_pane_caches();
    app.sync_viewport_visibility();
    true
}

fn snapshot_pane_for_clone(
    app: &MathExplorerApp,
    src_pane: usize,
) -> Option<(usize, String, Option<SharedTabJson>)> {
    let src_tab_idx = if src_pane == 0 {
        app.active_primary_tab_index()
    } else {
        app.layout.pane_tabs.get(src_pane).copied()?
    };
    let primary_tab = app.tabs.get(src_tab_idx)?;
    let tab_name = primary_tab.name().to_string();

    let saved_json = if src_pane == 0 {
        primary_tab.save_state().map(SharedTabJson::from)
    } else if let Some(slot) = app.layout.pane_slots.slot(src_pane) {
        if let Some((active_idx, ref active_tab)) = slot.active {
            if active_idx == src_tab_idx {
                active_tab.save_state().map(SharedTabJson::from)
            } else {
                slot.saved_states.get(&tab_name).cloned()
            }
        } else {
            slot.saved_states
                .get(&tab_name)
                .cloned()
                .or_else(|| primary_tab.save_state().map(SharedTabJson::from))
        }
    } else {
        None
    };
    Some((src_tab_idx, tab_name, saved_json))
}

fn apply_cloned_state_to_pane(
    app: &mut MathExplorerApp,
    dst_pane: usize,
    src_tab_idx: usize,
    tab_name: &str,
    saved_json: Option<&SharedTabJson>,
) {
    if dst_pane == 0 {
        if let Some(json) = saved_json {
            if let Some(tab) = app.tabs.get_mut(src_tab_idx) {
                tab.load_state(json);
            }
        } else if let Some(fresh) = crate::tabs::instantiate_tab(src_tab_idx) {
            app.tabs[src_tab_idx] = fresh;
        }
        return;
    }

    let is_active_pane = dst_pane < app.effective_viewport_layout().pane_count();
    let Some(slot) = app.layout.pane_slots.slot_mut(dst_pane) else {
        return;
    };
    slot.initialized = true;
    if let Some(json) = saved_json {
        slot.saved_states.insert(tab_name.to_string(), json.clone());
    } else {
        slot.saved_states.remove(tab_name);
    }
    slot.clear_active_cache();

    if is_active_pane {
        if let Some(dst_tab) = slot.ensure_tab(src_tab_idx, false) {
            if let Some(json) = saved_json {
                dst_tab.load_state(json);
            }
        }
        slot.snapshot_active();
    } else if slot
        .active
        .as_ref()
        .is_some_and(|(idx, _)| *idx != src_tab_idx)
    {
        slot.reset_active_without_snapshot();
    }
}

pub(super) fn duplicate_focused_pane(
    app: &mut MathExplorerApp,
    ctx: Option<&egui::Context>,
) -> Option<usize> {
    if app.tabs.is_empty() {
        return None;
    }
    let (src_pane, dst_pane) = match app.viewport_layout {
        ViewportLayout::Single => {
            app.viewport_layout = ViewportLayout::SplitHorizontal;
            app.sync_layout();
            if !app.layout.pane_tabs.is_empty() {
                app.layout.pane_tabs[0] = app.selected_tab;
            }
            (0, 1)
        }
        ViewportLayout::SplitHorizontal | ViewportLayout::SplitVertical => {
            let src = app.active_focused_pane();
            (src, 1 - src)
        }
        ViewportLayout::QuadGrid => {
            let src = app.active_focused_pane();
            (src, (src + 1) % 4)
        }
    };

    if !clone_pane_to(app, src_pane, dst_pane) {
        return None;
    }
    app.focus_pane(dst_pane);
    announce_pane_clone(app, ctx, src_pane, dst_pane);
    Some(dst_pane)
}

pub(super) fn clone_pane_interactive(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    src_pane: usize,
    dst_pane: usize,
) -> bool {
    if !clone_pane_to(app, src_pane, dst_pane) {
        return false;
    }
    announce_pane_clone(app, Some(ctx), src_pane, dst_pane);
    ctx.request_repaint();
    true
}

fn announce_pane_clone(
    app: &MathExplorerApp,
    ctx: Option<&egui::Context>,
    src_pane: usize,
    dst_pane: usize,
) {
    let Some(c) = ctx else {
        return;
    };
    let labels = app.viewport_layout.pane_labels();
    let src_lbl = labels.get(src_pane).copied().unwrap_or("Source Pane");
    let dst_lbl = labels.get(dst_pane).copied().unwrap_or("Target Pane");
    let tab_idx = app.layout.pane_tabs.get(dst_pane).copied().unwrap_or(0);
    let tab_name = app.tabs.get(tab_idx).map_or("module", |t| t.name());
    let msg = format!("Duplicated {tab_name} from {src_lbl} to {dst_lbl}");
    crate::accessibility::announce_live_status(c, msg);
    c.request_repaint();
}

/// Seeds uninitialized secondary slots with Pane 0's live state when entering multi-pane mode
/// for the first time, unless the caller explicitly pre-assigned `secondary_tab`.
pub(super) fn seed_uninitialized_panes_on_initial_split(
    app: &mut MathExplorerApp,
    target_layout: ViewportLayout,
) {
    if target_layout == ViewportLayout::Single || app.tabs.is_empty() {
        return;
    }
    let secondary_explicitly_preassigned =
        app.layout.secondary_tab != app.layout.pane_tabs.get(1).copied().unwrap_or(1);
    let Some((src_tab_idx, tab_name, saved_json)) = snapshot_pane_for_clone(app, 0) else {
        return;
    };
    let pane_count = target_layout.pane_count();
    let mut cloned_any = false;
    for pane_idx in 1..pane_count {
        if pane_idx == 1 && secondary_explicitly_preassigned {
            if let Some(slot) = app.layout.pane_slots.slot_mut(1) {
                slot.initialized = true;
            }
            continue;
        }
        let already_init = app
            .layout
            .pane_slots
            .slot(pane_idx)
            .is_some_and(|s| s.initialized);
        if already_init {
            continue;
        }
        if pane_idx < app.layout.pane_tabs.len() {
            app.layout.pane_tabs[pane_idx] = src_tab_idx;
        }
        if pane_idx == 1 {
            app.layout.secondary_tab = src_tab_idx;
        }
        if let Some(slot) = app.layout.pane_slots.slot_mut(pane_idx) {
            slot.initialized = true;
            if let Some(ref json) = saved_json {
                slot.saved_states.insert(tab_name.clone(), json.clone());
            } else {
                slot.saved_states.remove(&tab_name);
            }
            slot.clear_active_cache();
        }
        cloned_any = true;
    }
    if cloned_any {
        app.tab_state_cache.invalidate_tab(&tab_name);
        app.clear_active_pane_caches();
    }
}

/// Registers and handles `Ctrl+Shift+2` (`Cmd+Shift+2` on macOS) to duplicate the focused pane.
pub(super) fn poll_duplicate_pane_shortcut(app: &mut MathExplorerApp, ctx: &egui::Context) {
    let base_mod = if cfg!(target_os = "macos") {
        egui::Modifiers::MAC_CMD
    } else {
        egui::Modifiers::CTRL
    };
    let mods = base_mod | egui::Modifiers::SHIFT;
    let shortcut = egui_plot::commands::CommandTrigger::Shortcut(mods, egui::Key::Num2);
    let allowed = !app.has_active_modal_or_popup(ctx);
    let triggered = super::global_shortcuts::register_and_check_shortcut_if_allowed(
        ctx,
        super::global_shortcuts::DesktopShortcutSpec {
            name: "Duplicate Focused Pane",
            description:
                "Split or clone the focused simulation pane and its parameters into a comparison pane",
            trigger: shortcut,
            context_name: "Viewport",
        },
        None,
        allowed,
    ) || (allowed && consume_physical_shift_num2(ctx, mods));
    if triggered {
        let _ = duplicate_focused_pane(app, Some(ctx));
    }
}

fn consume_physical_shift_num2(ctx: &egui::Context, mods: egui::Modifiers) -> bool {
    if crate::framework::is_text_edit_focused(ctx) {
        return false;
    }
    ctx.input_mut(|i| {
        let mut matched = false;
        i.events.retain(|ev| {
            let hit = matches!(
                ev,
                egui::Event::Key {
                    physical_key: Some(egui::Key::Num2),
                    modifiers,
                    pressed: true,
                    ..
                } if modifiers.matches_logically(mods)
            );
            matched |= hit;
            !hit
        });
        matched
    })
}
