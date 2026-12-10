//! Shared fault recovery banners and empty-plot guidance widgets for async worker tools.
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::SimWorkerState;
use crate::accessibility::AccessibleHoverText;
use crate::framework::recovery::{render_recovery_banner, DiagnosticReport, RecoveryAction};
use eframe::egui;

/// User recovery action selected from a shared worker fault banner.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WorkerFaultAction {
    /// Reset simulation state in place or respawn a disconnected worker.
    Reset,
    /// Restore baseline model parameters and reset simulation state.
    ResetParameters,
    /// Apply a structured numerical solver recovery remedy.
    Recovery(RecoveryAction),
}

fn build_fault_alert_text(headline: &str, detail: Option<&str>) -> String {
    match detail {
        Some(info) if !info.is_empty() => format!("{headline} {info}"),
        _ => headline.to_string(),
    }
}

fn render_fault_reset_buttons(
    ui: &mut egui::Ui,
    dedup_id: egui::Id,
    offer_reset_parameters: bool,
) -> Option<WorkerFaultAction> {
    let mut chosen = None;
    ui.horizontal_wrapped(|ui| {
        if ui
            .button("↻ Reset")
            .accessible_hover_text(
                "Reset simulation state or respawn a disconnected background worker",
            )
            .clicked()
        {
            ui.ctx().data_mut(|d| d.remove_temp::<String>(dedup_id));
            crate::accessibility::announce_live_status(
                ui.ctx(),
                "Simulation worker reset; restoring ready state.",
            );
            chosen = Some(WorkerFaultAction::Reset);
        }
        if offer_reset_parameters
            && ui
                .button("↻ Reset Parameters")
                .accessible_hover_text("Restore default baseline parameters and reset simulation")
                .clicked()
        {
            ui.ctx().data_mut(|d| d.remove_temp::<String>(dedup_id));
            crate::accessibility::announce_live_status(
                ui.ctx(),
                "Baseline parameters restored and simulation worker reset.",
            );
            chosen = Some(WorkerFaultAction::ResetParameters);
        }
    });
    chosen
}

fn render_fault_frame(
    ui: &mut egui::Ui,
    headline: &str,
    detail: Option<&str>,
    offer_reset_parameters: bool,
) -> Option<WorkerFaultAction> {
    let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
    let alert_text = build_fault_alert_text(headline, detail);
    let mut chosen = None;
    egui::Frame::new()
        .fill(palette.error_banner_bg)
        .stroke(egui::Stroke::new(1.5_f32, palette.error_banner_stroke))
        .corner_radius(egui::CornerRadius::same(6))
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.vertical(|ui| {
                let headline_resp = ui.label(
                    egui::RichText::new(headline)
                        .color(palette.error)
                        .strong()
                        .size(13.0),
                );
                let dedup_id = headline_resp.id.with("fault_alert_announced");
                let _ = crate::accessibility::attach_accessible_alert(
                    headline_resp,
                    alert_text.as_str(),
                );
                let prev = ui.ctx().data(|d| d.get_temp::<String>(dedup_id));
                if prev.as_deref() != Some(alert_text.as_str()) {
                    crate::accessibility::announce_live_assertive_status(ui.ctx(), &alert_text);
                    ui.ctx()
                        .data_mut(|d| d.insert_temp(dedup_id, alert_text.clone()));
                }
                if let Some(info) = detail {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(info).monospace().color(palette.warning));
                }
                ui.add_space(6.0);
                chosen = render_fault_reset_buttons(ui, dedup_id, offer_reset_parameters);
            });
        });
    chosen
}

/// Returns a structured `DiagnosticReport` when a worker is faulted or carries a diagnostic.
pub fn worker_divergence_status(
    state: SimWorkerState,
    report: Option<&DiagnosticReport>,
) -> Option<DiagnosticReport> {
    if let Some(diag) = report {
        return Some(diag.clone());
    }
    state.is_faulted().then(|| {
        DiagnosticReport::new(
            0.0,
            0,
            "worker",
            "Background simulation worker faulted or disconnected.",
        )
    })
}

/// Renders a fault banner when a simulation worker is in `SimWorkerState::Faulted`
/// or carries a solver `DiagnosticReport`.
pub fn render_worker_fault_banner(
    ui: &mut egui::Ui,
    state: SimWorkerState,
    report: Option<&DiagnosticReport>,
    supports_param_recovery: bool,
) -> Option<WorkerFaultAction> {
    if state != SimWorkerState::Faulted && report.is_none() {
        return None;
    }

    if supports_param_recovery && report.is_some() {
        if let Some(action) = render_recovery_banner(ui, report) {
            return Some(WorkerFaultAction::Recovery(action));
        }
        return None;
    }

    if let Some(diag) = report {
        let context = format!(
            "{} (t: {:.4}s | Step: {} | Variable: {})",
            diag.message, diag.t_diverged, diag.step_index, diag.variable
        );
        render_fault_frame(
            ui,
            "⚠ Solver Divergence Warning: Non-finite state detected. Simulation halted.",
            Some(&context),
            false,
        )
    } else {
        render_fault_frame(
            ui,
            "⚠ Simulation Worker Faulted: Background worker disconnected or halted.",
            Some("Click Reset to restore Ready state or respawn the worker."),
            false,
        )
    }
}

/// Renders a fault banner with custom diagnostic detail and optional parameter reset button.
pub fn render_custom_fault_banner(
    ui: &mut egui::Ui,
    headline: &str,
    detail: Option<&str>,
    offer_reset_parameters: bool,
) -> Option<WorkerFaultAction> {
    render_fault_frame(ui, headline, detail, offer_reset_parameters)
}

/// Renders subtle guidance text above or inside an empty or baseline plot view.
pub fn render_empty_plot_guidance(ui: &mut egui::Ui, message: &str) {
    let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
    egui::Frame::new()
        .fill(palette.surface_fill)
        .stroke(egui::Stroke::new(1.0_f32, palette.graph_edge))
        .corner_radius(egui::CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(message)
                    .italics()
                    .color(palette.muted_text),
            );
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::{contrast_ratio, ThemeMode};

    fn find_text_color(output: &egui::FullOutput, needle: &str) -> Option<egui::Color32> {
        let mut stack: Vec<&egui::epaint::Shape> = output.shapes.iter().map(|c| &c.shape).collect();
        while let Some(shape) = stack.pop() {
            match shape {
                egui::epaint::Shape::Text(t) if t.galley.job.text.contains(needle) => {
                    return t
                        .galley
                        .job
                        .sections
                        .first()
                        .map(|s| s.format.color)
                        .or(Some(t.fallback_color));
                }
                egui::epaint::Shape::Vec(v) => stack.extend(v.iter()),
                _ => {}
            }
        }
        None
    }

    #[test]
    fn test_worker_fault_and_guidance_frames_meet_wcag_aa_across_themes() {
        for mode in [ThemeMode::Dark, ThemeMode::Light, ThemeMode::HighContrast] {
            let ctx = egui::Context::default();
            ctx.set_visuals(mode.visuals());
            let palette = mode.palette();
            let out = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let _ = render_worker_fault_banner(ui, SimWorkerState::Faulted, None, false);
                    render_empty_plot_guidance(ui, "Simulation ready — click Run.");
                });
            });
            let headline = find_text_color(&out, "Simulation Worker Faulted").expect("headline");
            let detail = find_text_color(&out, "Click Reset to restore").expect("detail");
            let guidance = find_text_color(&out, "Simulation ready").expect("guidance");
            assert!(contrast_ratio(headline, palette.error_banner_bg) >= 4.5);
            assert!(contrast_ratio(detail, palette.error_banner_bg) >= 4.5);
            assert!(contrast_ratio(guidance, palette.surface_fill) >= 4.5);
            assert!(contrast_ratio(palette.error_banner_stroke, palette.error_banner_bg) >= 3.0);
        }
    }

    fn test_screen_input(events: Vec<egui::Event>) -> egui::RawInput {
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1000.0, 600.0),
            )),
            events,
            ..Default::default()
        }
    }

    fn find_alert_node(
        out: &egui::FullOutput,
        needle: &str,
    ) -> Option<(egui::accesskit::Role, egui::accesskit::Live, bool, String)> {
        let ak = out.platform_output.accesskit_update.as_ref()?;
        for (_, node) in &ak.nodes {
            let label = node.label().unwrap_or_default();
            if node.role() == egui::accesskit::Role::Alert && label.contains(needle) {
                return Some((
                    node.role(),
                    node.live().unwrap_or(egui::accesskit::Live::Off),
                    node.is_live_atomic(),
                    label.to_string(),
                ));
            }
        }
        None
    }

    fn find_button_center(out: &egui::FullOutput, label_exact: &str) -> Option<egui::Pos2> {
        let ak = out.platform_output.accesskit_update.as_ref()?;
        for (_, node) in &ak.nodes {
            if node.role() == egui::accesskit::Role::Button
                && node.label().unwrap_or_default() == label_exact
            {
                if let Some(bounds) = node.bounds() {
                    return Some(egui::pos2(
                        ((bounds.x0 + bounds.x1) * 0.5) as f32,
                        ((bounds.y0 + bounds.y1) * 0.5) as f32,
                    ));
                }
            }
        }
        None
    }

    fn click_events(pos: egui::Pos2) -> Vec<egui::Event> {
        vec![
            egui::Event::PointerMoved(pos),
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            },
        ]
    }

    #[test]
    fn test_worker_and_custom_fault_banners_expose_accesskit_alert_and_dedup() {
        crate::accessibility::clear_test_announcements();
        let ctx = egui::Context::default();
        ctx.enable_accesskit();

        let out1 = ctx.run(test_screen_input(Vec::new()), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let _ = render_worker_fault_banner(ui, SimWorkerState::Faulted, None, false);
            });
        });
        let (role, live, atomic, label) =
            find_alert_node(&out1, "Simulation Worker Faulted").expect("worker fault alert");
        assert_eq!(role, egui::accesskit::Role::Alert);
        assert_eq!(live, egui::accesskit::Live::Assertive);
        assert!(atomic);
        assert!(label.contains("Click Reset"));
        assert_eq!(crate::accessibility::all_announcements().len(), 1);
        assert_eq!(crate::accessibility::all_announcements()[0].1, "assertive");

        // Second frame with identical fault emits zero duplicate alerts.
        let _ = ctx.run(test_screen_input(Vec::new()), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let _ = render_worker_fault_banner(ui, SimWorkerState::Faulted, None, false);
            });
        });
        assert_eq!(crate::accessibility::all_announcements().len(), 1);

        // Custom fault banner also exposes Role::Alert, Live::Assertive, live_atomic.
        let ctx_custom = egui::Context::default();
        ctx_custom.enable_accesskit();
        let out_custom = ctx_custom.run(test_screen_input(Vec::new()), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let _ = render_custom_fault_banner(
                    ui,
                    "Custom Worker Fault",
                    Some("Channel closed unexpectedly"),
                    true,
                );
            });
        });
        let (role, live, atomic, label) =
            find_alert_node(&out_custom, "Custom Worker Fault").expect("custom fault alert");
        assert_eq!(role, egui::accesskit::Role::Alert);
        assert_eq!(live, egui::accesskit::Live::Assertive);
        assert!(atomic);
        assert!(label.contains("Channel closed unexpectedly"));
    }

    #[test]
    fn test_fault_banner_reset_buttons_emit_polite_recovery_announcements() {
        for (needle, expected_action) in [
            ("↻ Reset", WorkerFaultAction::Reset),
            ("↻ Reset Parameters", WorkerFaultAction::ResetParameters),
        ] {
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            let out = ctx.run(test_screen_input(Vec::new()), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let _ = render_custom_fault_banner(ui, "Worker Halted", Some("Detail"), true);
                });
            });
            let center = find_button_center(&out, needle)
                .unwrap_or_else(|| panic!("expected button {needle}"));

            crate::accessibility::clear_test_announcements();
            let mut action = None;
            let _ = ctx.run(test_screen_input(click_events(center)), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    action = render_custom_fault_banner(ui, "Worker Halted", Some("Detail"), true);
                });
            });
            assert_eq!(action, Some(expected_action));
            let msgs = crate::accessibility::all_announcements();
            assert_eq!(msgs.len(), 1);
            assert_eq!(msgs[0].1, "polite");
            assert!(msgs[0].0.to_lowercase().contains("reset"));
        }
    }
}
