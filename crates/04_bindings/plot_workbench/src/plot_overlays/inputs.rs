//! CSV shortcut, clipboard paste, and drag-and-drop overlay import handlers.

use egui::{Id, Rect, Response, Ui};
use egui_plot::{PlotMemory, commands::CommandRegistryData};

use crate::{
    a11y::emit_plot_live_message, export, file_io::parse_immediate_csv_overlay, state::AccessState,
};

use super::merge_imported_datasets;

fn is_supported_csv_extension(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower.ends_with(".csv") || lower.ends_with(".tsv") || lower.ends_with(".txt")
}

fn dropped_file_display_name(dropped: &dyn egui::DroppedFile) -> Option<String> {
    let path = dropped.path().to_string_lossy();
    is_supported_csv_extension(&path)
        .then(|| export::sanitize_download_filename(&path, "dropped.csv"))
}

/// Registers CSV shortcuts and handles `Ctrl+Shift+I`, focused `Event::Paste`, and hovered drops.
pub(crate) fn handle_plot_csv_inputs(
    ui: &mut Ui,
    response: &Response,
    plot_rect: Rect,
    plot_id: Id,
    allow_csv_import: bool,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    if !allow_csv_import || !ui.is_enabled() {
        return;
    }
    CommandRegistryData::register_csv_import_commands(ui.ctx());

    let modal_open = access_state.show_table
        || access_state.export_modal.open
        || access_state.show_settings_modal
        || access_state.show_add_callout_modal
        || access_state.show_edit_callout_modal;
    if modal_open {
        return;
    }

    let can_trigger_shortcut = response.has_focus()
        || (!ui.ctx().egui_wants_keyboard_input()
            && (response.hovered() || ui.memory(|m| m.focused().is_none())));
    if can_trigger_shortcut && CommandRegistryData::check_import_csv_shortcut(ui.ctx(), ui) {
        export::trigger_import_csv_for_plot(ui.ctx(), plot_id);
    }

    if response.has_focus() {
        handle_focused_plot_paste(ui, mem, access_state);
    }
    let pointer_inside = ui.input(|i| {
        i.pointer
            .latest_pos()
            .is_some_and(|p| plot_rect.contains(p))
    });
    if response.hovered() || response.contains_pointer() || pointer_inside {
        handle_hovered_plot_drops(ui, plot_id, mem, access_state);
    }
}

fn handle_focused_plot_paste(ui: &mut Ui, mem: &mut PlotMemory, access_state: &mut AccessState) {
    let pasted: Vec<String> = ui.ctx().input_mut(|i| {
        let mut out = Vec::new();
        i.events.retain(|evt| {
            if let egui::Event::Paste(text) = evt {
                out.push(text.clone());
                false
            } else {
                true
            }
        });
        out
    });
    for text in pasted {
        match parse_immediate_csv_overlay(ui.ctx(), "clipboard", &text) {
            Ok((datasets, msg)) => {
                merge_imported_datasets(&mut mem.imported_datasets, datasets);
                access_state.import_toast = Some((msg, false));
            }
            Err(err) => {
                access_state.import_toast = Some((err.to_string(), true));
            }
        }
    }
}

fn handle_hovered_plot_drops(
    ui: &Ui,
    plot_id: Id,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    let matched_drops: Vec<(egui::DroppedFileHandle, String)> = ui.ctx().input_mut(|i| {
        let mut matched = Vec::new();
        i.raw.dropped_files.retain(|f| {
            if let Some(name) = dropped_file_display_name(f.as_ref()) {
                matched.push((f.clone(), name));
                false
            } else {
                true
            }
        });
        matched
    });
    for (dropped, name) in matched_drops {
        import_dropped_csv(ui, plot_id, dropped.as_ref(), &name, mem, access_state);
    }
}

/// Reads a dropped file synchronously from disk and merges its datasets into this plot.
#[cfg(not(target_arch = "wasm32"))]
fn import_dropped_csv(
    ui: &Ui,
    _plot_id: Id,
    dropped: &dyn egui::DroppedFile,
    name: &str,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    match crate::file_io::read_bounded_csv_path(dropped.path(), name) {
        Ok((src, content)) => match parse_immediate_csv_overlay(ui.ctx(), &src, &content) {
            Ok((datasets, msg)) => {
                merge_imported_datasets(&mut mem.imported_datasets, datasets);
                access_state.import_toast = Some((msg, false));
            }
            Err(err) => {
                access_state.import_toast = Some((err.to_string(), true));
            }
        },
        Err(err) => {
            let msg = err.to_string();
            emit_plot_live_message(ui.ctx(), msg.clone(), true);
            access_state.import_toast = Some((msg, true));
            ui.ctx().request_repaint();
        }
    }
}

/// Starts an asynchronous browser read whose datasets arrive through the plot import queue.
#[cfg(target_arch = "wasm32")]
fn import_dropped_csv(
    ui: &Ui,
    plot_id: Id,
    dropped: &dyn egui::DroppedFile,
    name: &str,
    _mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    if let Some(file) = dropped.web_file() {
        crate::file_io::import_browser_csv_file(ui.ctx(), plot_id, file.clone());
    } else {
        let msg = format!("Dropped file {name} contained no readable bytes.");
        emit_plot_live_message(ui.ctx(), msg.clone(), true);
        access_state.import_toast = Some((msg, true));
        ui.ctx().request_repaint();
    }
}
