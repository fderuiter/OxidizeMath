#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::*;
use eframe::egui;

struct FrameworkExportSource<'a> {
    active_tool: &'a mut Option<Box<dyn InteractiveTool>>,
    cached_tool_name: Option<&'static str>,
    cached_plot_datasets: &'a [(String, egui_plot::SharedPoints)],
    export_queue: &'a mut ExportQueue,
    gif_progress: Option<(usize, usize)>,
    cancel_gif_requested: &'a mut bool,
    status_color: egui::Color32,
    ctx: egui::Context,
}

impl plot_workbench::export_modal::ExportDataSource for FrameworkExportSource<'_> {
    fn export_datasets(&mut self) -> Vec<plot_workbench::export::ExportDataset> {
        let Some(tool) = self.active_tool.as_ref() else {
            return Vec::new();
        };
        let mut datasets = tool.export_datasets();
        if datasets.is_empty() {
            datasets = egui_plot::get_last_plot_datasets(&self.ctx);
        }
        if datasets.is_empty()
            && self.cached_tool_name == Some(tool.name())
            && !self.cached_plot_datasets.is_empty()
        {
            super::export_queue::materialize_shared_datasets(self.cached_plot_datasets)
        } else {
            datasets
        }
    }

    fn sample_gif_frames(
        &mut self,
        num_frames: usize,
    ) -> Vec<plot_workbench::export::DatasetFrame> {
        let step_count = num_frames.max(1);
        let Some(tool) = self.active_tool.as_mut() else {
            return Vec::new();
        };
        let frames = tool.sample_animation_frames(step_count);
        if frames.is_empty()
            && self.cached_tool_name == Some(tool.name())
            && !self.cached_plot_datasets.is_empty()
        {
            let owned = super::export_queue::materialize_shared_datasets(self.cached_plot_datasets);
            plot_workbench::export::sample_progressive_frames(&owned, step_count)
        } else {
            frames
        }
    }

    fn figure_capability(&self) -> (bool, &'static str) {
        if let Some(tool) = self.active_tool.as_ref() {
            let caps = tool.export_capabilities();
            (caps.figure, caps.figure_disabled_reason)
        } else {
            let caps = ExportCapabilities::none();
            (caps.figure, caps.figure_disabled_reason)
        }
    }

    fn status_color(&self) -> Option<egui::Color32> {
        Some(self.status_color)
    }

    fn intercept_action(&mut self, action: plot_workbench::ExportModalAction) -> bool {
        if action == plot_workbench::ExportModalAction::SaveGif && self.gif_progress.is_some() {
            return true;
        }
        let (format, target) = match action {
            plot_workbench::ExportModalAction::SavePng => (ExportFormat::Png, ExportTarget::File),
            plot_workbench::ExportModalAction::SaveSvg => (ExportFormat::Svg, ExportTarget::File),
            plot_workbench::ExportModalAction::SaveGif => (ExportFormat::Gif, ExportTarget::File),
            plot_workbench::ExportModalAction::CopyClipboard => {
                (ExportFormat::Png, ExportTarget::Clipboard)
            }
        };
        self.export_queue.push_target(format, target);
        self.ctx.request_repaint();
        true
    }

    fn active_gif_progress(&self) -> Option<(usize, usize)> {
        self.gif_progress
    }

    fn cancel_gif_export(&mut self) -> bool {
        if self.gif_progress.is_some() {
            *self.cancel_gif_requested = true;
            true
        } else {
            false
        }
    }
}

pub(in crate::framework) fn open_export_modal_for_active_tool(fw: &mut SimulationFramework) {
    if let Some(tool) = &fw.active_tool {
        if let Some(custom_opts) = tool.export_figure_options() {
            fw.export.export_bg_dark = custom_opts.background_color != egui::Color32::WHITE;
            fw.export.options = custom_opts;
        }
    }
    fw.export.show_modal = true;
}

pub(in crate::framework) fn export_filenames_for_tool(tool_name: &str) -> (String, String, String) {
    (
        crate::framework::export_persistence::build_export_filename(tool_name, ExportFormat::Png),
        crate::framework::export_persistence::build_export_filename(tool_name, ExportFormat::Svg),
        crate::framework::export_persistence::build_export_filename(tool_name, ExportFormat::Gif),
    )
}

pub(in crate::framework) fn export_modal_scope_id(
    fw: &SimulationFramework,
    id_source: &str,
) -> egui::Id {
    egui::Id::new(("framework_export", id_source, fw.session.instance_id))
}

pub(in crate::framework) fn poll_export_modal_clipboard_status(
    fw: &mut SimulationFramework,
    ctx: &egui::Context,
    scope_id: egui::Id,
) {
    if let Some(msg) =
        ctx.data_mut(|d| d.remove_temp::<String>(plot_workbench::clipboard_status_id(scope_id)))
    {
        let sev = if msg.contains("failed") || msg.contains("unavailable") {
            ExportStatusSeverity::Error
        } else {
            ExportStatusSeverity::Success
        };
        fw.set_export_status(sev, msg);
    }
}

pub(in crate::framework) fn show_export_modal_dialog(
    fw: &mut SimulationFramework,
    ctx: &egui::Context,
    id_source: &str,
) {
    let scope_id = export_modal_scope_id(fw, id_source);
    fw.url_sync.sync_state.last_modal_scope_id = Some(scope_id);
    poll_export_modal_clipboard_status(fw, ctx, scope_id);

    let tool_name = fw
        .active_tool
        .as_ref()
        .map_or("simulation", |tool| tool.name());
    let (png_filename, svg_filename, gif_filename) = export_filenames_for_tool(tool_name);
    let window_title = format!("Export High-Res Plot - {id_source}");
    let config = plot_workbench::export_modal::ExportModalConfig {
        window_title: &window_title,
        id: scope_id,
        png_filename: &png_filename,
        svg_filename: &svg_filename,
        gif_filename: &gif_filename,
    };
    let status_color = fw
        .export
        .status_severity
        .palette_color(&ctx.style().visuals);
    let gif_progress = crate::framework::export_gif_job::active_gif_progress(fw);
    let mut cancel_gif_requested = false;
    let bindings = plot_workbench::export_modal::ExportModalBindings {
        open: &mut fw.export.show_modal,
        options: &mut fw.export.options,
        bg_dark: &mut fw.export.export_bg_dark,
        gif_fps: &mut fw.export.export_gif_fps,
        gif_frames: &mut fw.export.gif_frames,
        status_message: &mut fw.export.status_message,
        gif_job: None,
    };
    let mut source = FrameworkExportSource {
        active_tool: &mut fw.active_tool,
        cached_tool_name: fw.url_sync.sync_state.datasets_owner_tool,
        cached_plot_datasets: &fw.recovery.current_valid_plot_datasets,
        export_queue: &mut fw.export.queue,
        gif_progress,
        cancel_gif_requested: &mut cancel_gif_requested,
        status_color,
        ctx: ctx.clone(),
    };
    plot_workbench::export_modal::show_export_modal(ctx, bindings, &config, &mut source);
    if cancel_gif_requested {
        crate::framework::export_gif_job::cancel_active_gif_export(fw, true);
    }
}
