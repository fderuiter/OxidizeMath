// [cite:actuarial_mathematics]
//! Headless CSV/JSON loss-triangle parser and actuarial audit report formatters.

use crate::actuarial::reserving::LossTriangle;
use crate::error::ActuarialError;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use oxidize_core::export::{BoundedDelimitedReader, escape_csv_field, strip_utf8_bom};

/// Maximum permitted CSV/JSON loss-triangle import payload size (2 MiB).
pub const MAX_IMPORT_BYTES: usize = 2 * 1024 * 1024;

/// Summary metrics for an actuarial audit export (CSV or JSON).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActuarialAuditSummary {
    /// Whole-life net single premium `A_x`.
    pub a_x: f64,
    /// Discrete terminal reserve `tVx`.
    pub discrete_reserve_t: f64,
    /// Continuous Thiele reserve at duration `t`.
    pub thiele_reserve_t: f64,
    /// Heavy-tailed Pareto ruin probability at surplus `u`.
    pub pareto_ruin_at_u: f64,
    /// Light-tailed exponential ruin probability at surplus `u`.
    pub exp_ruin_at_u: f64,
    /// Excess-of-loss reinsurance layer expected loss.
    pub xl_expected_loss: f64,
    /// Mack Chain-Ladder total paid losses.
    pub total_paid: f64,
    /// Mack Chain-Ladder total IBNR reserve.
    pub total_ibnr: f64,
    /// Mack Chain-Ladder total ultimate losses.
    pub total_ultimate: f64,
    /// Buhlmann-Straub credibility premium.
    pub credibility_premium: f64,
    /// Solvency II 99.5% SCR from GPD POT.
    pub scr_995: f64,
    /// Catastrophe 99.6% PML from GPD POT.
    pub pml_996: f64,
    /// Clayton copula joint crash probability.
    pub p_clayton: f64,
    /// Clayton copula crash amplification ratio.
    pub clayton_amp: f64,
    /// Student-t copula joint crash probability.
    pub p_student_t: f64,
}

/// Parses a cumulative loss triangle from CSV or JSON with strict `MAX_IMPORT_BYTES` and
/// finite non-negative cell validation.
pub fn parse_loss_triangle_payload(
    filename: &str,
    payload: &str,
) -> Result<LossTriangle, ActuarialError> {
    if payload.len() > MAX_IMPORT_BYTES {
        return Err(ActuarialError::PayloadTooLarge {
            max_bytes: MAX_IMPORT_BYTES,
            actual_bytes: payload.len(),
        });
    }
    let trimmed = strip_utf8_bom(payload).trim();
    if trimmed.is_empty() {
        return Err(ActuarialError::InvalidPayload {
            reason: "imported file is empty",
        });
    }
    if filename.to_ascii_lowercase().ends_with(".json")
        || trimmed.starts_with('{')
        || trimmed.starts_with('[')
    {
        let rows: Vec<Vec<f64>> =
            serde_json::from_str(trimmed).map_err(|_| ActuarialError::InvalidPayload {
                reason: "invalid JSON loss triangle array",
            })?;
        return LossTriangle::new(rows);
    }
    let parsed_rows = BoundedDelimitedReader::new()
        .with_max_bytes(MAX_IMPORT_BYTES)
        .parse_rows(trimmed)
        .map_err(|_| ActuarialError::InvalidPayload {
            reason: "malformed or oversized CSV loss triangle",
        })?;
    let mut rows = Vec::new();
    for parsed in parsed_rows {
        let mut row = Vec::new();
        for tok in &parsed.fields {
            if tok.is_empty() {
                continue;
            }
            let val: f64 = tok.parse().map_err(|_| ActuarialError::InvalidPayload {
                reason: "non-numeric cell in CSV loss triangle",
            })?;
            if !val.is_finite() || val < 0.0 {
                return Err(ActuarialError::InvalidParameter {
                    name: "triangle_cell",
                    value: val,
                });
            }
            row.push(val);
        }
        if !row.is_empty() {
            rows.push(row);
        }
    }
    LossTriangle::new(rows)
}

fn push_csv_row(out: &mut String, dom: &str, metric: &str, val: &str) {
    out.push_str(&format!(
        "{},{},{val}\n",
        escape_csv_field(dom),
        escape_csv_field(metric),
    ));
}

fn push_life_and_ruin_rows(out: &mut String, summary: &ActuarialAuditSummary) {
    let rows = [
        (
            "Life",
            "Whole-Life NSP A_x ($)",
            format!("{:.2}", summary.a_x),
        ),
        (
            "Life",
            "Discrete Reserve tVx ($)",
            format!("{:.2}", summary.discrete_reserve_t),
        ),
        (
            "Life",
            "Thiele Continuous Reserve ($)",
            format!("{:.2}", summary.thiele_reserve_t),
        ),
        (
            "Ruin",
            "Pareto Ruin Probability",
            format!("{:.6}", summary.pareto_ruin_at_u),
        ),
        (
            "Ruin",
            "Exponential Ruin Probability",
            format!("{:.6}", summary.exp_ruin_at_u),
        ),
        (
            "Ruin",
            "XL Layer Expected Loss",
            format!("{:.4}", summary.xl_expected_loss),
        ),
    ];
    for (dom, metric, val) in &rows {
        push_csv_row(out, dom, metric, val);
    }
}

fn push_reserving_and_tail_rows(out: &mut String, summary: &ActuarialAuditSummary) {
    let rows = [
        (
            "Reserving",
            "Mack Chain-Ladder Paid ($)",
            format!("{:.2}", summary.total_paid),
        ),
        (
            "Reserving",
            "Mack Chain-Ladder IBNR ($)",
            format!("{:.2}", summary.total_ibnr),
        ),
        (
            "Reserving",
            "Buhlmann-Straub Premium ($)",
            format!("{:.2}", summary.credibility_premium),
        ),
        (
            "EVT",
            "Solvency II 99.5% SCR ($M)",
            format!("{:.2}", summary.scr_995),
        ),
        (
            "EVT",
            "Catastrophe 99.6% PML ($M)",
            format!("{:.2}", summary.pml_996),
        ),
        (
            "Copula",
            "Clayton Crash Amplification",
            format!("{:.2}x", summary.clayton_amp),
        ),
    ];
    for (dom, metric, val) in &rows {
        push_csv_row(out, dom, metric, val);
    }
}

/// Formats a formula-safe CSV audit summary for an actuarial evaluation.
#[must_use]
pub fn format_actuarial_csv(summary: &ActuarialAuditSummary, view_comment: Option<&str>) -> String {
    let mut out = String::from("domain,metric,value\n");
    push_life_and_ruin_rows(&mut out, summary);
    push_reserving_and_tail_rows(&mut out, summary);
    if let Some(view) = view_comment {
        out.push_str(&format!("# view={view}\n"));
    }
    out
}

/// Formats a structured JSON audit report with optional caller-supplied serialized JSON state.
#[must_use]
pub fn format_actuarial_json(state_json: &str, summary: &ActuarialAuditSummary) -> String {
    let state: serde_json::Value =
        serde_json::from_str(state_json).unwrap_or(serde_json::Value::Null);
    let report = serde_json::json!({
        "schema_version": "1.0",
        "domain": "actuarial",
        "state": state,
        "summary": {
            "a_x": summary.a_x,
            "discrete_reserve_t": summary.discrete_reserve_t,
            "thiele_reserve_t": summary.thiele_reserve_t,
            "pareto_ruin": summary.pareto_ruin_at_u,
            "mack_paid": summary.total_paid,
            "mack_ibnr": summary.total_ibnr,
            "mack_ultimate": summary.total_ultimate,
            "buhlmann_straub_premium": summary.credibility_premium,
            "gpd_scr_995": summary.scr_995,
            "gpd_pml_996": summary.pml_996,
            "clayton_crash_prob": summary.p_clayton,
            "clayton_amplification": summary.clayton_amp,
            "student_t_crash_prob": summary.p_student_t,
        }
    });
    serde_json::to_string_pretty(&report).unwrap_or_else(|_| String::from("{}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_csv_and_json_loss_triangles() {
        let csv = "100,150,180\n120,175\n140\n";
        let tri = parse_loss_triangle_payload("claims.csv", csv).expect("valid CSV triangle");
        assert_eq!(tri.size, 3);

        let json = "[[100, 150, 180], [120, 175], [140]]";
        let tri_json =
            parse_loss_triangle_payload("claims.json", json).expect("valid JSON triangle");
        assert_eq!(tri_json.size, 3);
    }

    #[test]
    fn rejects_empty_and_negative_loss_triangles() {
        assert!(parse_loss_triangle_payload("empty.csv", "   ").is_err());
        assert!(parse_loss_triangle_payload("bad.csv", "100,-5\n120\n").is_err());
    }

    #[test]
    fn formats_actuarial_csv_and_json_audit_reports() {
        let summary = ActuarialAuditSummary {
            a_x: 250.5,
            discrete_reserve_t: 110.25,
            thiele_reserve_t: 111.0,
            pareto_ruin_at_u: 0.045,
            exp_ruin_at_u: 0.012,
            xl_expected_loss: 18.75,
            total_paid: 1_000.0,
            total_ibnr: 250.0,
            total_ultimate: 1_250.0,
            credibility_premium: 420.0,
            scr_995: 85.2,
            pml_996: 92.4,
            p_clayton: 0.03,
            clayton_amp: 3.1,
            p_student_t: 0.02,
        };
        let csv = format_actuarial_csv(&summary, Some("LifeAndThiele"));
        assert!(csv.contains("Whole-Life NSP A_x ($)"));
        assert!(csv.contains(",250.50\n"));
        assert!(csv.contains("# view=LifeAndThiele"));

        let json = format_actuarial_json(r#"{"view":"LifeAndThiele"}"#, &summary);
        assert!(json.contains("\"schema_version\": \"1.0\""));
        assert!(json.contains("\"mack_ibnr\": 250.0"));
    }
}
