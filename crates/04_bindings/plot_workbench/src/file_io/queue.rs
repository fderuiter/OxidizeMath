//! Plot-scoped asynchronous CSV dataset and import status queues.

use std::collections::VecDeque;

use egui::{Context, Id};
use egui_plot::ImportedDataset;

use crate::csv_import::{CsvImportError, CsvImportOutcome, parse_csv_bounded};

/// Maximum number of unconsumed plot CSV import payloads or status messages retained per context.
pub(super) const MAX_PENDING_PLOT_IMPORTS: usize = 64;

const PENDING_IMPORTS_KEY: &str = "PLOT_WORKBENCH_PENDING_IMPORTS";

pub(super) type PendingImport = (Id, Vec<ImportedDataset>);
pub(super) type PendingImportStatus = (Id, String, bool);

#[derive(Clone, Default)]
struct PendingImportQueues {
    imports: VecDeque<PendingImport>,
    statuses: VecDeque<PendingImportStatus>,
}

fn push_bounded<T>(queue: &mut VecDeque<T>, item: T) {
    if queue.len() >= MAX_PENDING_PLOT_IMPORTS {
        queue.pop_front();
    }
    queue.push_back(item);
}

fn format_import_outcome_message(source: &str, outcome: &CsvImportOutcome) -> String {
    let count = outcome.datasets.len();
    let base = format!("Imported {count} dataset(s) from {source}");
    match (outcome.truncated_rows, outcome.truncated_series) {
        (true, true) => format!("{base} (capped at 10,000 rows and 64 series)"),
        (true, false) => format!("{base} (capped at 10,000 rows)"),
        (false, true) => format!("{base} (capped at 64 series)"),
        (false, false) => base,
    }
}

/// Drains any asynchronously imported datasets queued for `plot_id` in `ctx` (preserving sibling plots' entries).
#[must_use]
pub fn drain_imported_datasets(ctx: &Context, plot_id: Id) -> Vec<ImportedDataset> {
    ctx.data_mut(|d| {
        let queues = d.get_temp_mut_or_default::<PendingImportQueues>(Id::new(PENDING_IMPORTS_KEY));
        let mut datasets = Vec::new();
        let mut remaining = VecDeque::with_capacity(queues.imports.len());
        for (id, ds_list) in queues.imports.drain(..) {
            if id == plot_id || id == Id::NULL {
                datasets.extend(ds_list);
            } else {
                remaining.push_back((id, ds_list));
            }
        }
        queues.imports = remaining;
        datasets
    })
}

/// Drains the latest asynchronous CSV import status `(message, is_error)` for `plot_id` in `ctx`.
#[must_use]
pub fn drain_import_status(ctx: &Context, plot_id: Id) -> Option<(String, bool)> {
    ctx.data_mut(|d| {
        let queues = d.get_temp_mut_or_default::<PendingImportQueues>(Id::new(PENDING_IMPORTS_KEY));
        let mut latest = None;
        let mut remaining = VecDeque::with_capacity(queues.statuses.len());
        for (id, msg, is_error) in queues.statuses.drain(..) {
            if id == plot_id || id == Id::NULL {
                latest = Some((msg, is_error));
            } else {
                remaining.push_back((id, msg, is_error));
            }
        }
        queues.statuses = remaining;
        latest
    })
}

/// Parses CSV text immediately for a plot overlay and emits a live-region status announcement.
pub fn parse_immediate_csv_overlay(
    ctx: &egui::Context,
    source: &str,
    content: &str,
) -> Result<(Vec<ImportedDataset>, String), crate::PlotWorkbenchError> {
    match parse_csv_bounded(content) {
        Ok(outcome) => {
            let msg = format_import_outcome_message(source, &outcome);
            crate::a11y::emit_plot_live_message(ctx, msg.clone(), false);
            ctx.request_repaint();
            Ok((outcome.datasets, msg))
        }
        Err(CsvImportError::PayloadTooLarge {
            byte_len,
            max_bytes,
        }) => {
            let msg = format!(
                "Import failed for {source}: payload ({:.2} MiB) exceeds {:.1} MiB limit.",
                byte_len as f64 / (1024.0 * 1024.0),
                max_bytes as f64 / (1024.0 * 1024.0)
            );
            crate::a11y::emit_plot_live_message(ctx, msg.clone(), true);
            ctx.request_repaint();
            Err(crate::PlotWorkbenchError::FileIo(msg))
        }
        Err(CsvImportError::NoValidData) => {
            let msg =
                format!("Invalid or empty CSV file: no numeric data points found in {source}");
            crate::a11y::emit_plot_live_message(ctx, msg.clone(), true);
            ctx.request_repaint();
            Err(crate::PlotWorkbenchError::FileIo(msg))
        }
    }
}

/// Parses and enqueues a CSV text import for `plot_id`, returning `(status_message, is_error)`.
pub fn enqueue_csv_text_import(
    ctx: &egui::Context,
    plot_id: egui::Id,
    source: &str,
    content: &str,
) -> (String, bool) {
    match parse_immediate_csv_overlay(ctx, source, content) {
        Ok((datasets, msg)) => {
            ctx.data_mut(|d| {
                let queues =
                    d.get_temp_mut_or_default::<PendingImportQueues>(Id::new(PENDING_IMPORTS_KEY));
                push_bounded(&mut queues.imports, (plot_id, datasets));
                push_bounded(&mut queues.statuses, (plot_id, msg.clone(), false));
            });
            (msg, false)
        }
        Err(err) => {
            let msg = err.to_string();
            ctx.data_mut(|d| {
                let queues =
                    d.get_temp_mut_or_default::<PendingImportQueues>(Id::new(PENDING_IMPORTS_KEY));
                push_bounded(&mut queues.statuses, (plot_id, msg.clone(), true));
            });
            (msg, true)
        }
    }
}

/// Processes a completed asynchronous file picker result for `plot_id`.
pub fn process_plot_csv_import(
    ctx: &egui::Context,
    plot_id: egui::Id,
    outcome: Result<(String, String), String>,
) {
    match outcome {
        Ok((name, content)) => {
            let _ = enqueue_csv_text_import(ctx, plot_id, &name, &content);
        }
        Err(err) => {
            ctx.data_mut(|d| {
                let queues =
                    d.get_temp_mut_or_default::<PendingImportQueues>(Id::new(PENDING_IMPORTS_KEY));
                push_bounded(&mut queues.statuses, (plot_id, err.clone(), true));
            });
            crate::a11y::emit_plot_live_message(ctx, err, true);
            ctx.request_repaint();
        }
    }
}
