//! Action button handlers, async clipboard polling, and GIF job coordination for [`super::show_export_modal`].

use crate::a11y::{AccessibleTooltipExt as _, focusable_action_button};
use crate::export::{
    ExportOptions, copy_image_to_clipboard_with_callback, export_custom_image, export_custom_png,
    export_custom_svg, save_file_dialog,
};

use super::gif_job::ModalGifJobHandle;
use super::{
    ExportDataSource, ExportModalAction, ExportModalBindings, ExportModalConfig,
    clipboard_status_id,
};

#[cfg(not(target_arch = "wasm32"))]
const INITIAL_CLIPBOARD_STATUS: &str = "Copied plot image to clipboard!";
#[cfg(target_arch = "wasm32")]
const INITIAL_CLIPBOARD_STATUS: &str = "Copying plot image to clipboard...";

pub(super) fn poll_clipboard_status(
    ctx: &egui::Context,
    scope_id: egui::Id,
    status_message: &mut Option<String>,
) -> bool {
    let status_id = clipboard_status_id(scope_id);
    if let Some(msg) = ctx.data_mut(|d| d.remove_temp::<String>(status_id)) {
        *status_message = Some(msg);
        true
    } else {
        false
    }
}

fn handle_save_png(
    options: &ExportOptions,
    filename: &str,
    source: &mut impl ExportDataSource,
    status_message: &mut Option<String>,
) {
    let datasets = source.export_datasets();
    match export_custom_png(&datasets, options) {
        Ok(png_bytes) => {
            save_file_dialog(filename, &png_bytes, "PNG Image", &["png"]);
            *status_message = Some("PNG image saved successfully.".to_string());
        }
        Err(e) => {
            *status_message = Some(format!("Export failed: {e}"));
        }
    }
}

fn handle_save_svg(
    options: &ExportOptions,
    filename: &str,
    source: &mut impl ExportDataSource,
    status_message: &mut Option<String>,
) {
    let datasets = source.export_datasets();
    match export_custom_svg(&datasets, options) {
        Ok(svg_text) => {
            save_file_dialog(filename, svg_text.as_bytes(), "SVG Vector Image", &["svg"]);
            *status_message = Some("SVG image saved successfully.".to_string());
        }
        Err(e) => {
            *status_message = Some(format!("Export failed: {e}"));
        }
    }
}

fn start_standalone_gif_job(
    ctx: &egui::Context,
    scope_id: egui::Id,
    bindings: &mut ExportModalBindings<'_>,
    source: &mut impl ExportDataSource,
) {
    let sampled_frames = source.sample_gif_frames((*bindings.gif_frames).max(1) as usize);
    if let Some(job) = bindings.gif_job.as_deref_mut() {
        job.start(
            ctx,
            sampled_frames,
            bindings.options,
            *bindings.gif_fps,
            bindings.status_message,
        );
    } else {
        let fallback_id = scope_id.with("standalone_modal_gif_job");
        let mut handle = ctx
            .data_mut(|d| d.get_temp::<ModalGifJobHandle>(fallback_id))
            .unwrap_or_default();
        handle.start(
            ctx,
            sampled_frames,
            bindings.options,
            *bindings.gif_fps,
            bindings.status_message,
        );
        if handle.is_active() {
            ctx.data_mut(|d| d.insert_temp(fallback_id, handle));
        }
    }
}

pub(super) fn current_modal_gif_progress(
    ctx: &egui::Context,
    scope_id: egui::Id,
    bindings: &ExportModalBindings<'_>,
    source: &impl ExportDataSource,
) -> Option<(usize, usize)> {
    if let Some(ext) = source.active_gif_progress() {
        return Some(ext);
    }
    if let Some(job) = bindings.gif_job.as_deref() {
        return job.progress();
    }
    let fallback_id = scope_id.with("standalone_modal_gif_job");
    ctx.data(|d| d.get_temp::<ModalGifJobHandle>(fallback_id))
        .and_then(|h| h.progress())
}

fn cancel_modal_gif_job(
    ctx: &egui::Context,
    scope_id: egui::Id,
    bindings: &mut ExportModalBindings<'_>,
    source: &mut impl ExportDataSource,
) {
    if source.cancel_gif_export() {
        ctx.request_repaint();
        return;
    }
    let canceled = if let Some(job) = bindings.gif_job.as_deref_mut() {
        job.cancel()
    } else {
        let fallback_id = scope_id.with("standalone_modal_gif_job");
        ctx.data_mut(|d| d.remove_temp::<ModalGifJobHandle>(fallback_id))
            .is_some_and(|mut h| h.cancel())
    };
    if canceled {
        let msg = "GIF export canceled.".to_string();
        crate::a11y::emit_plot_live_message(ctx, msg.clone(), false);
        *bindings.status_message = Some(msg);
        ctx.request_repaint();
    }
}

pub(super) fn poll_standalone_gif_job(
    ctx: &egui::Context,
    scope_id: egui::Id,
    filename: &str,
    bindings: &mut ExportModalBindings<'_>,
) {
    if let Some(job) = bindings.gif_job.as_deref_mut() {
        job.poll(ctx, filename, bindings.status_message);
        return;
    }
    let fallback_id = scope_id.with("standalone_modal_gif_job");
    let Some(mut handle) = ctx.data_mut(|d| d.remove_temp::<ModalGifJobHandle>(fallback_id)) else {
        return;
    };
    handle.poll(ctx, filename, bindings.status_message);
    if handle.is_active() {
        ctx.data_mut(|d| d.insert_temp(fallback_id, handle));
    }
}

fn handle_copy_clipboard(
    ctx: &egui::Context,
    scope_id: egui::Id,
    options: &ExportOptions,
    source: &mut impl ExportDataSource,
    status_message: &mut Option<String>,
) {
    let datasets = source.export_datasets();
    match export_custom_image(&datasets, options) {
        Ok(color_img) => {
            let cb_ctx = ctx.clone();
            let status_id = clipboard_status_id(scope_id);
            match copy_image_to_clipboard_with_callback(&color_img, move |res| {
                cb_ctx.data_mut(|d| {
                    let msg = match res {
                        Ok(()) => "Copied plot image to clipboard!".to_string(),
                        Err(e) => format!("Clipboard copy failed: {e}"),
                    };
                    d.insert_temp(status_id, msg);
                });
                cb_ctx.request_repaint();
            }) {
                Ok(()) => {
                    *status_message = Some(INITIAL_CLIPBOARD_STATUS.to_string());
                }
                Err(e) => {
                    *status_message = Some(format!("Clipboard copy failed: {e}"));
                }
            }
        }
        Err(e) => {
            *status_message = Some(format!("Render failed: {e}"));
        }
    }
}

fn modal_fig_button(ui: &mut egui::Ui, enabled: bool, label: &str, disabled_reason: &str) -> bool {
    let mut resp = focusable_action_button(ui, enabled, egui::Button::new(label), Some(label));
    if !enabled && !disabled_reason.is_empty() {
        resp = resp.accessible_tooltip(disabled_reason);
    }
    enabled && resp.clicked()
}

fn render_gif_and_clipboard_buttons(
    ui: &mut egui::Ui,
    gif_active: bool,
    bindings: &mut ExportModalBindings<'_>,
    config: &ExportModalConfig<'_>,
    source: &mut impl ExportDataSource,
) {
    let (enabled, reason) = source.figure_capability();
    let gif_enabled = enabled && !gif_active;
    let gif_reason = if !enabled {
        reason
    } else {
        "GIF export already in progress"
    };
    if modal_fig_button(ui, gif_enabled, "🎬 Save GIF", gif_reason)
        && !gif_active
        && !source.intercept_action(ExportModalAction::SaveGif)
    {
        start_standalone_gif_job(ui.ctx(), config.id, bindings, source);
    }
    if gif_active && ui.button("⏹ Cancel GIF").clicked() {
        cancel_modal_gif_job(ui.ctx(), config.id, bindings, source);
    }
    if modal_fig_button(ui, enabled, "📋 Copy to Clipboard", reason)
        && !source.intercept_action(ExportModalAction::CopyClipboard)
    {
        handle_copy_clipboard(
            ui.ctx(),
            config.id,
            bindings.options,
            source,
            bindings.status_message,
        );
    }
}

pub(super) fn render_action_buttons(
    ui: &mut egui::Ui,
    gif_active: bool,
    bindings: &mut ExportModalBindings<'_>,
    config: &ExportModalConfig<'_>,
    source: &mut impl ExportDataSource,
) -> bool {
    let mut close_requested = false;
    let (enabled, reason) = source.figure_capability();
    ui.horizontal_wrapped(|ui| {
        if modal_fig_button(ui, enabled, "💾 Save PNG", reason)
            && !source.intercept_action(ExportModalAction::SavePng)
        {
            handle_save_png(
                bindings.options,
                config.png_filename,
                source,
                bindings.status_message,
            );
        }
        if modal_fig_button(ui, enabled, "💾 Save SVG", reason)
            && !source.intercept_action(ExportModalAction::SaveSvg)
        {
            handle_save_svg(
                bindings.options,
                config.svg_filename,
                source,
                bindings.status_message,
            );
        }
        render_gif_and_clipboard_buttons(ui, gif_active, bindings, config, source);
        if ui.button("Close").clicked() {
            close_requested = true;
        }
    });
    close_requested
}

#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests {
    use super::INITIAL_CLIPBOARD_STATUS;

    #[wasm_bindgen_test::wasm_bindgen_test]
    fn wasm_export_modal_uses_async_clipboard_initial_status() {
        assert_eq!(
            INITIAL_CLIPBOARD_STATUS,
            "Copying plot image to clipboard..."
        );
    }
}
