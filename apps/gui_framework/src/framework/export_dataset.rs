//! Dataset (`CSV`, `JSON`) export serialization and modal source adapter for [`super::SimulationFramework`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::*;

/// Resolves export datasets for the active tool, falling back to `current_valid_plot_datasets`
/// when thread-local plot datasets were cleared prior to modal rendering or across panes.
pub(in crate::framework) fn export_datasets_with_fallback(
    fw: &SimulationFramework,
) -> Vec<(String, Vec<[f64; 2]>)> {
    let Some(tool) = &fw.active_tool else {
        return Vec::new();
    };
    let mut datasets = tool.export_datasets();
    if datasets.is_empty() {
        if let Some(ctx) = fw.recovery.last_plot_ctx.as_ref() {
            datasets = egui_plot::get_last_plot_datasets(ctx);
        }
    }
    if datasets.is_empty()
        && fw.url_sync.sync_state.datasets_owner_tool == Some(tool.name())
        && !fw.recovery.current_valid_plot_datasets.is_empty()
    {
        super::export_queue::materialize_shared_datasets(&fw.recovery.current_valid_plot_datasets)
    } else {
        datasets
    }
}

pub(in crate::framework) fn export_datasets_3d_with_fallback(
    fw: &SimulationFramework,
) -> Vec<(String, Vec<[f64; 3]>)> {
    let Some(tool) = &fw.active_tool else {
        return Vec::new();
    };
    let mut datasets = tool.export_datasets_3d();
    if datasets.is_empty() {
        if let Some(ctx) = fw.recovery.last_plot_ctx.as_ref() {
            datasets = plot_workbench::get_last_plot_datasets_3d(ctx);
        }
    }
    if datasets.is_empty()
        && fw.url_sync.sync_state.datasets_owner_tool == Some(tool.name())
        && !fw.recovery.current_valid_plot_datasets_3d.is_empty()
    {
        fw.recovery.current_valid_plot_datasets_3d.clone()
    } else {
        datasets
    }
}

pub(in crate::framework) fn serialize_active_dataset_export(
    fw: &SimulationFramework,
    tool_name: &str,
    format: ExportFormat,
) -> Result<String, String> {
    if let Some(tool) = &fw.active_tool {
        let tables = tool.export_tables();
        if tables.iter().any(ExportTable::is_non_empty) {
            return match format {
                ExportFormat::Csv => super::export_tables::format_tables_csv(&tables)
                    .ok_or_else(|| format!("No table rows available to export from {tool_name}.")),
                ExportFormat::Json => super::export_tables::format_tables_json(&tables)
                    .ok_or_else(|| format!("No table rows available to export from {tool_name}.")),
                _ => Err("Unsupported dataset format".to_string()),
            };
        }
    }
    let datasets_3d: Vec<(String, Vec<[f64; 3]>)> = fw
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
    let datasets: Vec<(String, Vec<[f64; 2]>)> = fw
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

pub(in crate::framework) fn dispatch_dataset_export(
    fw: &mut SimulationFramework,
    format: ExportFormat,
    target: ExportTarget,
    ctx: Option<&egui::Context>,
) {
    let Some(tool) = &fw.active_tool else {
        return;
    };
    let caps = tool.export_capabilities();
    if !caps.dataset {
        fw.set_export_status(ExportStatusSeverity::Warning, caps.dataset_disabled_reason);
        return;
    }
    let tool_name = tool.name().to_string();
    let content = match serialize_active_dataset_export(fw, &tool_name, format) {
        Ok(s) => s,
        Err(err) => {
            fw.set_export_status(ExportStatusSeverity::Error, err);
            return;
        }
    };
    match target {
        ExportTarget::File => {
            let filename =
                crate::framework::export_persistence::build_export_filename(&tool_name, format);
            let bytes = content.as_bytes().to_vec();
            crate::framework::export_persistence::complete_file_export(
                fw,
                format,
                &filename,
                &bytes,
                Some(content),
                format.filter_name(),
                "Export failed",
            );
        }
        ExportTarget::Clipboard => {
            crate::framework::export_shader::dispatch_clipboard_text_request(
                fw, format, content, ctx,
            )
        }
    }
}
