//! Floating curve-fit summary badge and failed-fit diagnostic banner.

use egui::{Color32, Pos2, Rect, RichText, Stroke, Ui, pos2, vec2};
use egui_plot::Corner;

use crate::{
    a11y::{self, AccessibleTooltipExt as _},
    fit::{FitResult, FitType},
    state::AccessState,
};

use super::{FitOverlayStatus, display_dataset_name};

/// Placement context for the floating curve-fit summary frame or error banner.
pub(crate) struct FitOverlayLayout {
    pub plot_rect: Rect,
    pub legend_placement: Option<(Corner, Rect)>,
    pub right_controls_rect: Option<Rect>,
    pub dataset_idx: usize,
}

/// Paints either the wrapping curve-fit formula summary or the inline failed-fit diagnostic banner.
pub(crate) fn paint_fit_status_overlay(
    ui: &mut Ui,
    layout: &FitOverlayLayout,
    status: &FitOverlayStatus,
    access_state: &mut AccessState,
) {
    match status {
        FitOverlayStatus::Inactive | FitOverlayStatus::Hidden => {}
        FitOverlayStatus::Succeeded {
            result,
            accent_color,
        } => {
            if access_state.show_fit_overlay {
                let avail_rect = compute_fit_overlay_rect(layout);
                paint_succeeded_fit_frame(
                    ui,
                    avail_rect,
                    result,
                    layout.dataset_idx,
                    *accent_color,
                    &mut access_state.import_toast,
                );
            }
        }
        FitOverlayStatus::Failed {
            fit_type,
            dataset_name,
            reason,
        } => {
            announce_fit_failure_once(ui, access_state, *fit_type, dataset_name, reason);
            let avail_rect = compute_fit_overlay_rect(layout);
            paint_failed_fit_banner(
                ui,
                avail_rect,
                *fit_type,
                dataset_name,
                reason,
                access_state,
            );
        }
    }
}

fn compute_fit_overlay_rect(layout: &FitOverlayLayout) -> Rect {
    const PAD: f32 = 8.0;
    let plot_rect = layout.plot_rect;
    let x_min = plot_rect.min.x + PAD;
    let mut y_min = plot_rect.min.y + PAD;
    let ctrl_left = layout
        .right_controls_rect
        .map_or(plot_rect.max.x - PAD, |r| r.min.x - PAD);
    let mut x_max = ctrl_left;

    if let Some((corner, lrect)) = layout.legend_placement {
        match corner {
            Corner::LeftTop => {
                y_min = (lrect.max.y + PAD).min(plot_rect.max.y - PAD);
                if layout
                    .right_controls_rect
                    .is_none_or(|ctrl| y_min > ctrl.max.y + 4.0)
                {
                    x_max = plot_rect.max.x - PAD;
                }
            }
            Corner::RightTop => {
                let left_of_legend = lrect.min.x - PAD;
                if left_of_legend - x_min >= 180.0 {
                    x_max = x_max.min(left_of_legend);
                } else {
                    let below_ctrl = layout
                        .right_controls_rect
                        .map_or(lrect.max.y, |c| lrect.max.y.max(c.max.y));
                    y_min = (below_ctrl + PAD).min(plot_rect.max.y - PAD);
                    x_max = plot_rect.max.x - PAD;
                }
            }
            Corner::LeftBottom | Corner::RightBottom => {}
        }
    }

    let safe_max = Pos2::new(
        x_max.max(x_min + 64.0),
        (plot_rect.max.y - PAD).max(y_min + 24.0),
    );
    Rect::from_min_max(pos2(x_min, y_min), safe_max)
}

fn paint_succeeded_fit_frame(
    ui: &mut Ui,
    avail_rect: Rect,
    fit_res: &FitResult,
    dataset_idx: usize,
    accent_color: Color32,
    import_toast: &mut Option<(String, bool)>,
) {
    let max_frame_w = avail_rect.width().clamp(64.0, 384.0);
    let wrap_w = (max_frame_w - 16.0).max(48.0);
    let mut overlay_ui = ui.new_child(egui::UiBuilder::new().max_rect(avail_rect));
    overlay_ui.set_clip_rect(avail_rect.intersect(ui.clip_rect()));
    overlay_ui.scope(|ui| {
        ui.set_max_width(max_frame_w);
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
        egui::Frame::window(ui.style())
            .fill(ui.visuals().window_fill.gamma_multiply(0.92_f32))
            .stroke(Stroke::new(1.5_f32, accent_color))
            .corner_radius(6.0_f32)
            .inner_margin(6.0_f32)
            .show(ui, |ui| {
                ui.set_max_width(wrap_w);
                ui.vertical(|ui| {
                    let name_display = display_dataset_name(&fit_res.dataset_name, dataset_idx);
                    let mode_tag = if fit_res.log_mode { " [Log Mode]" } else { "" };
                    let title_job = crate::latex::parse_plot_label_to_layout_job(
                        &format!("Fit: {name_display}{mode_tag}"),
                        egui::TextStyle::Body,
                        ui,
                        accent_color,
                    );
                    ui.label(title_job);
                    ui.add(
                        egui::Label::new(
                            RichText::new(&fit_res.formula).monospace().size(12.0_f32),
                        )
                        .wrap(),
                    );
                    let stats = format!(
                        "R² = {:.4}   RMSE = {}",
                        fit_res.r_squared,
                        format_metric_compact(fit_res.rmse)
                    );
                    ui.label(
                        RichText::new(stats)
                            .small()
                            .color(ui.visuals().text_color()),
                    );
                    crate::fit_export::render_fit_overlay_actions(ui, fit_res, import_toast);
                });
            });
    });
}

fn announce_fit_failure_once(
    ui: &Ui,
    access_state: &mut AccessState,
    fit_type: FitType,
    dataset_name: &str,
    reason: &str,
) {
    let key = (fit_type, access_state.fit_dataset_idx, reason.to_owned());
    if access_state.last_fit_error_announced.as_ref() != Some(&key) {
        access_state.last_fit_error_announced = Some(key);
        let msg = format!(
            "Curve fit failed ({}) on {}: {reason}",
            fit_type.short_label(),
            crate::latex::format_math_for_speech(dataset_name),
        );
        a11y::emit_plot_live_message(ui.ctx(), msg, true);
    }
}

fn paint_failed_fit_banner(
    ui: &mut Ui,
    avail_rect: Rect,
    fit_type: FitType,
    dataset_name: &str,
    reason: &str,
    access_state: &mut AccessState,
) {
    let err_color = if ui.visuals().dark_mode {
        Color32::from_rgb(255, 118, 118)
    } else {
        Color32::from_rgb(180, 28, 28)
    };
    let max_frame_w = avail_rect.width().clamp(64.0, 360.0);
    let wrap_w = (max_frame_w - 16.0).max(48.0);
    let mut overlay_ui = ui.new_child(egui::UiBuilder::new().max_rect(avail_rect));
    overlay_ui.set_clip_rect(avail_rect.intersect(ui.clip_rect()));
    overlay_ui.scope(|ui| {
        ui.set_max_width(max_frame_w);
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
        egui::Frame::window(ui.style())
            .fill(ui.visuals().window_fill.gamma_multiply(0.94_f32))
            .stroke(Stroke::new(1.5_f32, err_color))
            .corner_radius(6.0_f32)
            .inner_margin(6.0_f32)
            .show(ui, |ui| {
                ui.set_max_width(wrap_w);
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new(format!("⚠ Fit Failed ({})", fit_type.short_label()))
                            .strong()
                            .color(err_color),
                    );
                    let fail_job = crate::latex::parse_prose_with_inline_math(
                        &format!("{dataset_name}: {reason}"),
                        egui::TextStyle::Body,
                        ui,
                        ui.visuals().text_color(),
                    );
                    ui.add(egui::Label::new(fail_job).wrap());
                    let clear_btn = egui::Button::new("Clear Fit").min_size(vec2(72.0, 24.0));
                    if a11y::focusable_action_button(
                        ui,
                        true,
                        clear_btn,
                        Some("Clear failed curve fit"),
                    )
                    .accessible_tooltip("Clear failed curve fit")
                    .clicked()
                    {
                        access_state.fit_model = None;
                        access_state.custom_fit_error = None;
                        access_state.last_fit_error_announced = None;
                    }
                });
            });
    });
}

fn format_metric_compact(v: f64) -> String {
    if !v.is_finite() {
        "N/A".to_owned()
    } else if v == 0.0 {
        "0.0000".to_owned()
    } else {
        egui_plot::format::format_fit_param(v)
    }
}
