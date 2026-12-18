//! Edge-triggered assertive divergence alerts and polite recovery announcements
//! for [`super::SimulationFramework`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::recovery::{DiagnosticReport, StateGuardAction};
use super::SimulationFramework;
use eframe::egui;

/// Formats a concise assertive screen-reader announcement from an optional [`DiagnosticReport`],
/// distinguishing background worker faults from numerical solver divergence.
#[must_use]
pub(in crate::framework) fn format_divergence_announcement(
    report: Option<&DiagnosticReport>,
) -> String {
    let Some(diag) = report else {
        return "Solver divergence warning: non-finite state detected. Integration terminated."
            .to_string();
    };
    let is_worker_fault = diag.variable.eq_ignore_ascii_case("worker")
        || diag.message.to_ascii_lowercase().contains("worker");
    if is_worker_fault {
        format!(
            "Simulation worker fault: {} (variable {}, step {}, t {:.4}s).",
            diag.message, diag.variable, diag.step_index, diag.t_diverged
        )
    } else if diag.message.is_empty() {
        format!(
            "Solver diverged in variable {} at step {} (t = {:.4}s).",
            diag.variable, diag.step_index, diag.t_diverged
        )
    } else {
        format!(
            "Solver diverged in variable {} at step {} (t = {:.4}s): {}",
            diag.variable, diag.step_index, diag.t_diverged, diag.message
        )
    }
}

/// Returns the polite screen-reader confirmation message for a completed [`StateGuardAction`].
#[must_use]
pub(in crate::framework) const fn format_recovery_action_announcement(
    action: StateGuardAction,
) -> &'static str {
    match action {
        StateGuardAction::StepBack => {
            "Simulation recovered: stepped back to previous valid snapshot."
        }
        StateGuardAction::AutoScaleStepSize => "Simulation recovered: auto-scaled step size (dt).",
        StateGuardAction::ClampParameters => {
            "Simulation recovered: clamped instability parameters."
        }
        StateGuardAction::ResetParameters => {
            "Simulation recovered: reset all parameters to baseline."
        }
    }
}

/// Announces solver divergence or worker fault assertively only when the formatted alert changes.
pub(in crate::framework) fn announce_divergence_if_changed(
    ctx: &egui::Context,
    report: Option<&DiagnosticReport>,
    last_announced_fault: &mut Option<String>,
) {
    let msg = format_divergence_announcement(report);
    if last_announced_fault.as_deref() != Some(msg.as_str()) {
        crate::accessibility::announce_live_assertive_status(ctx, &msg);
        *last_announced_fault = Some(msg);
    }
}

/// Announces completion of a manual recovery action politely and resets fault deduplication state.
pub(in crate::framework) fn announce_recovery_action(
    ctx: &egui::Context,
    action: StateGuardAction,
    last_announced_fault: &mut Option<String>,
) {
    *last_announced_fault = None;
    crate::accessibility::announce_live_status(ctx, format_recovery_action_announcement(action));
}

/// Announces passive recovery politely when `is_diverged` clears after a valid edit.
pub(in crate::framework) fn announce_passive_recovery(
    ctx: &egui::Context,
    last_announced_fault: &mut Option<String>,
) {
    *last_announced_fault = None;
    crate::accessibility::announce_live_status(ctx, "Simulation recovered and resumed.");
}

/// Runs the active tool frame, inspects runtime state, and dispatches edge-triggered
/// assertive fault alerts or polite passive recovery announcements.
pub(in crate::framework) fn run_active_tool_with_state_guard(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
    ctx: &egui::Context,
) {
    if !fw.recovery.is_diverged {
        fw.cache_valid_snapshot();
        if let Some(tool) = &mut fw.active_tool {
            tool.show_inside(ui);
        }
        let _ = fw.inspect_runtime_state();
        if fw.recovery.is_diverged {
            fw.recovery.last_announced_fault = None;
            announce_divergence_if_changed(
                ctx,
                fw.recovery.diagnostic_report.as_ref(),
                &mut fw.recovery.last_announced_fault,
            );
            crate::audio::notify_solver_diverged();
            ctx.request_repaint();
        } else {
            fw.recovery.last_announced_fault = None;
            let _ = crate::framework::story_hud::evaluate_challenge_predicates(fw, Some(ctx));
        }
    } else if let Some(tool) = &mut fw.active_tool {
        tool.show_inside(ui);
        let _ = fw.inspect_runtime_state();
        if fw.recovery.is_diverged {
            announce_divergence_if_changed(
                ctx,
                fw.recovery.diagnostic_report.as_ref(),
                &mut fw.recovery.last_announced_fault,
            );
            if let Some(ref snapshot) = fw.recovery.last_valid_snapshot {
                egui_plot::clear_last_plot_datasets(ctx);
                plot_workbench::clear_last_plot_primitives(ctx);
                egui_plot::append_last_plot_shared_datasets(ctx, &snapshot.plot_datasets);
            }
        } else {
            announce_passive_recovery(ctx, &mut fw.recovery.last_announced_fault);
            let _ = crate::framework::story_hud::evaluate_challenge_predicates(fw, Some(ctx));
            ctx.request_repaint();
        }
    }
}
