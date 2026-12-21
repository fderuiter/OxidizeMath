#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use super::engine::ActuarialCache;
use super::state::ActuarialState;
use oxidizemath::actuarial::io as domain_io;
use oxidizemath::actuarial::reserving::LossTriangle;

fn to_audit_summary(cache: &ActuarialCache) -> domain_io::ActuarialAuditSummary {
    domain_io::ActuarialAuditSummary {
        a_x: cache.life.a_x,
        discrete_reserve_t: cache.life.discrete_reserve_t,
        thiele_reserve_t: cache.life.thiele_reserve_t,
        pareto_ruin_at_u: cache.ruin.pareto_ruin_at_u,
        exp_ruin_at_u: cache.ruin.exp_ruin_at_u,
        xl_expected_loss: cache.ruin.xl_expected_loss,
        total_paid: cache.reserving.total_paid,
        total_ibnr: cache.reserving.total_ibnr,
        total_ultimate: cache.reserving.total_ultimate,
        credibility_premium: cache.reserving.credibility_premium,
        scr_995: cache.evt.scr_995,
        pml_996: cache.evt.pml_996,
        p_clayton: cache.evt.p_clayton,
        clayton_amp: cache.evt.clayton_amp,
        p_student_t: cache.evt.p_student_t,
    }
}

/// Parses a cumulative loss triangle from CSV or JSON with strict `MAX_IMPORT_BYTES` and
/// finite-value validation.
pub fn parse_loss_triangle_payload(
    filename: &str,
    payload: &str,
) -> Result<LossTriangle, crate::GuiError> {
    domain_io::parse_loss_triangle_payload(filename, payload)
        .map_err(|e| crate::GuiError::from(e.to_string()))
}

/// Formats a formula-safe CSV audit summary of the active Actuarial Workbench state.
pub fn format_actuarial_csv(state: &ActuarialState, cache: &ActuarialCache) -> String {
    let view_label = format!("{:?}", state.view);
    domain_io::format_actuarial_csv(&to_audit_summary(cache), Some(&view_label))
}

/// Formats a structured JSON audit report for export or clipboard copy.
pub fn format_actuarial_json(state: &ActuarialState, cache: &ActuarialCache) -> String {
    let state_json = serde_json::to_string(state).unwrap_or_else(|_| "null".to_string());
    domain_io::format_actuarial_json(&state_json, &to_audit_summary(cache))
}

// [cite:actuarial_mathematics]
