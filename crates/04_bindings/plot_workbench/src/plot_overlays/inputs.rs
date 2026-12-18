//! CSV shortcut, clipboard paste, and drag-and-drop overlay import handlers.

use egui::{Id, Rect, Response, Ui};
use egui_plot::{PlotMemory, commands::CommandRegistryData};

use crate::{
    a11y::emit_plot_live_message, csv_import::MAX_CSV_IMPORT_BYTES, export,
    file_io::parse_immediate_csv_overlay, state::AccessState,
};

use super::merge_imported_datasets;

fn is_supported_csv_extension(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower.ends_with(".csv") || lower.ends_with(".tsv") || lower.ends_with(".txt")
}

fn dropped_file_display_name(dropped: &egui::DroppedFile) -> Option<String> {
    if !dropped.name.trim().is_empty() && is_supported_csv_extension(&dropped.name) {
        return Some(export::sanitize_download_filename(
            &dropped.name,
            "dropped.csv",
        ));
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(ref path) = dropped.path {
        let s = path.to_string_lossy();
        if is_supported_csv_extension(&s) {
            return Some(export::sanitize_download_filename(&s, "dropped.csv"));
        }
    }
    None
}

fn read_dropped_csv_payload(
    dropped: &egui::DroppedFile,
    name: &str,
) -> Result<(String, String), String> {
    if let Some(ref bytes) = dropped.bytes {
        if bytes.len() > MAX_CSV_IMPORT_BYTES {
            return Err(format!(
                "Dropped file {name} ({:.2} MiB) exceeds maximum allowed size of 2.0 MiB.",
                bytes.len() as f64 / (1024.0 * 1024.0)
            ));
        }
        let text = std::str::from_utf8(bytes)
            .map_err(|_| format!("Dropped file {name} is not valid UTF-8 text."))?;
        return Ok((name.to_owned(), text.to_owned()));
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(ref path) = dropped.path {
        return crate::file_io::read_bounded_csv_path(path, name).map_err(|e| e.to_string());
    }
    Err(format!("Dropped file {name} contained no readable bytes."))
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
        || (!ui.ctx().wants_keyboard_input()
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
        handle_hovered_plot_drops(ui, mem, access_state);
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

fn handle_hovered_plot_drops(ui: &mut Ui, mem: &mut PlotMemory, access_state: &mut AccessState) {
    let matched_drops: Vec<(egui::DroppedFile, String)> = ui.ctx().input_mut(|i| {
        let mut matched = Vec::new();
        i.raw.dropped_files.retain(|f| {
            if let Some(name) = dropped_file_display_name(f) {
                matched.push((f.clone(), name));
                false
            } else {
                true
            }
        });
        matched
    });
    for (dropped, name) in matched_drops {
        match read_dropped_csv_payload(&dropped, &name) {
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
                emit_plot_live_message(ui.ctx(), err.clone(), true);
                access_state.import_toast = Some((err, true));
                ui.ctx().request_repaint();
            }
        }
    }
}
