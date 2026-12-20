//! Bounded client-side `.csv`, `.tsv`, and `.json` point-cloud import and persistence interval export.
//! Core parsing/formatting is delegated to `oxidizemath::pure_math::statistics::tda::io`.

use crate::web_io::{
    spawn_open_file_dialog, spawn_save_as_file_dialog, FileDialogChannel, OpenDialogConfig,
    SaveAsDialogConfig,
};
use oxidizemath::pure_math::statistics::tda::io as core_tda_io;
use oxidizemath::pure_math::statistics::tda::RipsPersistenceResult;

pub use core_tda_io::{
    format_intervals_csv, quantize_url_coord, ImportedCloud, IntervalExportRow, MAX_IMPORT_BYTES,
    MAX_URL_CUSTOM_POINTS_2D, MAX_VIETORIS_RIPS_POINTS,
};

/// Parses a `.csv`, `.tsv`, or `.json` point-cloud payload strictly within safety bounds.
#[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn parse_point_cloud_text(filename: &str, raw: &str) -> Result<ImportedCloud, crate::GuiError> {
    core_tda_io::parse_point_cloud_text(filename, raw).map_err(crate::GuiError::from)
}

/// Formats persistence intervals as a structured `.json` document.
#[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn format_intervals_json(result: &RipsPersistenceResult) -> Result<String, crate::GuiError> {
    core_tda_io::format_intervals_json(result).map_err(crate::GuiError::from)
}

/// Asynchronous channel state for non-blocking client-side open/save file dialogs.
#[derive(Default)]
pub struct PendingIoTasks {
    open_rx: FileDialogChannel<Result<(String, String), String>>,
    save_rx: FileDialogChannel<Result<String, String>>,
}

impl PendingIoTasks {
    /// Launches a local `.csv`, `.tsv`, or `.json` file picker via [`spawn_open_file_dialog`].
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    pub fn trigger_point_cloud_open(&mut self) {
        let cfg = OpenDialogConfig {
            filter_name: "Point Cloud (*.csv, *.tsv, *.json)",
            extensions: &["csv", "tsv", "json"],
            accept: ".csv,.tsv,.json,text/csv,text/tab-separated-values,application/json",
            read_error_prefix: "Failed to read point-cloud file",
        };
        spawn_open_file_dialog(self.open_rx.start(), cfg, |path| {
            path.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "cloud.csv".to_string())
        });
    }

    /// Triggers a `.csv` download/save dialog for `result` via [`spawn_save_as_file_dialog`].
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    pub fn trigger_intervals_csv_save(&mut self, result: &RipsPersistenceResult) {
        let cfg = SaveAsDialogConfig {
            filter_name: "Persistence Intervals CSV (*.csv)",
            extensions: &["csv"],
            fallback_filename: "vietoris_rips_intervals.csv",
            write_error_prefix: "Failed to save intervals CSV",
        };
        let payload = format_intervals_csv(result);
        spawn_save_as_file_dialog(
            self.save_rx.start(),
            cfg,
            "vietoris_rips_intervals.csv",
            payload,
            |_, name| format!("Saved persistence intervals to {name}"),
        );
    }

    /// Triggers a `.json` download/save dialog for `result` via [`spawn_save_as_file_dialog`].
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    pub fn trigger_intervals_json_save(
        &mut self,
        result: &RipsPersistenceResult,
    ) -> Result<(), crate::GuiError> {
        let payload = format_intervals_json(result)?;
        let cfg = SaveAsDialogConfig {
            filter_name: "Persistence Intervals JSON (*.json)",
            extensions: &["json"],
            fallback_filename: "vietoris_rips_intervals.json",
            write_error_prefix: "Failed to save intervals JSON",
        };
        spawn_save_as_file_dialog(
            self.save_rx.start(),
            cfg,
            "vietoris_rips_intervals.json",
            payload,
            |_, name| format!("Saved persistence intervals to {name}"),
        );
        Ok(())
    }

    /// Polls any completed file-open outcome without blocking the UI thread.
    #[oxidizemath::verified_engine::verified]
    pub fn poll_open(&mut self) -> Option<Result<(String, String), String>> {
        self.open_rx.poll()
    }

    /// Polls any completed interval-save outcome without blocking the UI thread.
    #[oxidizemath::verified_engine::verified]
    pub fn poll_save(&mut self) -> Option<Result<String, String>> {
        self.save_rx.poll()
    }
}

#[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub(super) fn poll_tool_io(tool: &mut super::VietorisRipsTool) {
    if let Some(open_res) = tool.io_tasks.poll_open() {
        match open_res {
            Ok((name, text)) => {
                if let Err(err) = tool.import_point_cloud_text(&name, &text) {
                    tool.error_msg = Some(String::from(err));
                }
            }
            Err(err) => tool.error_msg = Some(err),
        }
    }
    if let Some(save_res) = tool.io_tasks.poll_save() {
        match save_res {
            Ok(msg) => {
                tool.error_msg = None;
                tool.status_msg = Some(msg);
            }
            Err(err) => tool.error_msg = Some(err),
        }
    }
}

// [cite:graph_parameters_rust]
