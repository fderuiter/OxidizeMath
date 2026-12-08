//! Dataset (`CSV`, `JSON`) export serialization and modal source adapter for [`super::SimulationFramework`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::*;

impl SimulationFramework {
    /// Resolves export datasets for the active tool, falling back to `current_valid_plot_datasets`
    /// when thread-local plot datasets were cleared prior to modal rendering or across panes.
    pub(crate) fn export_datasets_with_fallback(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        let Some(tool) = &self.active_tool else {
            return Vec::new();
        };
        let datasets = tool.export_datasets();
        if datasets.is_empty()
            && self.sync_state.datasets_owner_tool == Some(tool.name())
            && !self.current_valid_plot_datasets.is_empty()
        {
            super::export_queue::materialize_shared_datasets(&self.current_valid_plot_datasets)
        } else {
            datasets
        }
    }

    pub(crate) fn export_datasets_3d_with_fallback(&self) -> Vec<(String, Vec<[f64; 3]>)> {
        let Some(tool) = &self.active_tool else {
            return Vec::new();
        };
        let datasets = tool.export_datasets_3d();
        if datasets.is_empty()
            && self.sync_state.datasets_owner_tool == Some(tool.name())
            && !self.current_valid_plot_datasets_3d.is_empty()
        {
            self.current_valid_plot_datasets_3d.clone()
        } else {
            datasets
        }
    }

    pub(super) fn serialize_active_dataset_export(
        &self,
        tool_name: &str,
        format: ExportFormat,
    ) -> Result<String, String> {
        if let Some(tool) = &self.active_tool {
            let tables = tool.export_tables();
            if tables.iter().any(ExportTable::is_non_empty) {
                return match format {
                    ExportFormat::Csv => super::export_tables::format_tables_csv(&tables)
                        .ok_or_else(|| {
                            format!("No table rows available to export from {tool_name}.")
                        }),
                    ExportFormat::Json => super::export_tables::format_tables_json(&tables)
                        .ok_or_else(|| {
                            format!("No table rows available to export from {tool_name}.")
                        }),
                    _ => Err("Unsupported dataset format".to_string()),
                };
            }
        }
        let datasets_3d: Vec<(String, Vec<[f64; 3]>)> = self
            .export_datasets_3d_with_fallback()
            .into_iter()
            .filter(|(_, pts)| {
                pts.iter()
                    .any(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
            })
            .collect();
        if !datasets_3d.is_empty() {
            return match format {
                ExportFormat::Csv => Ok(plot_workbench::export::format_csv_3d(&datasets_3d)),
                ExportFormat::Json => Ok(plot_workbench::export::format_json_3d(&datasets_3d)),
                _ => Err("Unsupported dataset format".to_string()),
            };
        }
        let datasets: Vec<(String, Vec<[f64; 2]>)> = self
            .export_datasets_with_fallback()
            .into_iter()
            .filter(|(_, pts)| pts.iter().any(|p| p[0].is_finite() && p[1].is_finite()))
            .collect();
        if plot_workbench::export_primitives::has_finite_dataset_points(&datasets) {
            return match format {
                ExportFormat::Csv => Ok(plot_workbench::export::format_csv(&datasets)),
                ExportFormat::Json => Ok(plot_workbench::export::format_json(&datasets)),
                _ => Err("Unsupported dataset format".to_string()),
            };
        }
        Err(format!(
            "No dataset points available to export from {tool_name}."
        ))
    }

    pub(super) fn dispatch_dataset_export(
        &mut self,
        format: ExportFormat,
        target: ExportTarget,
        ctx: Option<&egui::Context>,
    ) {
        let Some(tool) = &self.active_tool else {
            return;
        };
        let caps = tool.export_capabilities();
        if !caps.dataset {
            self.set_export_status(ExportStatusSeverity::Warning, caps.dataset_disabled_reason);
            return;
        }
        let tool_name = tool.name().to_string();
        let content = match self.serialize_active_dataset_export(&tool_name, format) {
            Ok(s) => s,
            Err(err) => {
                self.set_export_status(ExportStatusSeverity::Error, err);
                return;
            }
        };
        match target {
            ExportTarget::File => {
                let filename = Self::build_export_filename(&tool_name, format);
                let bytes = content.as_bytes().to_vec();
                self.complete_file_export(
                    format,
                    &filename,
                    &bytes,
                    Some(content),
                    format.filter_name(),
                    "Export failed",
                );
            }
            ExportTarget::Clipboard => self.dispatch_clipboard_text_request(format, content, ctx),
        }
    }
}
