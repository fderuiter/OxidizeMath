#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use super::engine::ActuarialCache;
use super::state::{ActuarialState, MAX_IMPORT_BYTES};
use oxidizemath::actuarial::reserving::LossTriangle;

/// Escapes spreadsheet formula prefixes (`=`, `+`, `-`, `@`) for safe CSV export.
fn csv_safe_cell(raw: &str) -> String {
    let trimmed = raw.trim_start();
    if trimmed.starts_with('=')
        || trimmed.starts_with('+')
        || trimmed.starts_with('-')
        || trimmed.starts_with('@')
    {
        format!("'{}", raw.replace('"', "\"\""))
    } else {
        raw.replace('"', "\"\"")
    }
}

/// Parses a cumulative loss triangle from CSV or JSON with strict `MAX_IMPORT_BYTES` and
/// finite-value validation.
pub fn parse_loss_triangle_payload(
    filename: &str,
    payload: &str,
) -> Result<LossTriangle, crate::GuiError> {
    if payload.len() > MAX_IMPORT_BYTES {
        return Err(crate::GuiError::from(format!(
            "Import file exceeds 2 MiB limit ({} bytes)",
            payload.len()
        )));
    }
    let trimmed = crate::web_io::strip_utf8_bom(payload).trim();
    if trimmed.is_empty() {
        return Err("Imported file is empty".into());
    }
    if filename.to_ascii_lowercase().ends_with(".json")
        || trimmed.starts_with('{')
        || trimmed.starts_with('[')
    {
        let rows: Vec<Vec<f64>> = serde_json::from_str(trimmed)
            .map_err(|e| format!("Invalid JSON loss triangle: {e}"))?;
        return (LossTriangle::new(rows).map_err(|e| e.to_string())).map_err(crate::GuiError::from);
    }
    let parsed_rows = crate::csv_reader::BoundedDelimitedReader::new()
        .with_max_bytes(2 * 1024 * 1024)
        .parse_rows(trimmed)?;
    let mut rows = Vec::new();
    for parsed in parsed_rows {
        let mut row = Vec::new();
        for tok in &parsed.fields {
            if tok.is_empty() {
                continue;
            }
            let val: f64 = tok.parse().map_err(|_| {
                format!("Non-numeric cell '{}' on line {}", tok, parsed.line_number)
            })?;
            if !val.is_finite() || val < 0.0 {
                return Err(crate::GuiError::from(format!(
                    "Invalid non-finite or negative value on line {}",
                    parsed.line_number
                )));
            }
            row.push(val);
        }
        if !row.is_empty() {
            rows.push(row);
        }
    }
    (LossTriangle::new(rows).map_err(|e| e.to_string())).map_err(crate::GuiError::from)
}

fn push_csv_row(out: &mut String, dom: &str, metric: &str, val: String) {
    out.push_str(&format!(
        "\"{}\",\"{}\",{}\n",
        csv_safe_cell(dom),
        csv_safe_cell(metric),
        val
    ));
}

fn push_reserving_and_evt_csv_rows(out: &mut String, cache: &ActuarialCache) {
    let (res, e) = (&cache.reserving, &cache.evt);
    push_csv_row(
        out,
        "Reserving",
        "Mack Chain-Ladder Paid ($)",
        format!("{:.2}", res.total_paid),
    );
    push_csv_row(
        out,
        "Reserving",
        "Mack Chain-Ladder IBNR ($)",
        format!("{:.2}", res.total_ibnr),
    );
    push_csv_row(
        out,
        "Reserving",
        "Buhlmann-Straub Premium ($)",
        format!("{:.2}", res.credibility_premium),
    );
    push_csv_row(
        out,
        "EVT",
        "Solvency II 99.5% SCR ($M)",
        format!("{:.2}", e.scr_995),
    );
    push_csv_row(
        out,
        "EVT",
        "Catastrophe 99.6% PML ($M)",
        format!("{:.2}", e.pml_996),
    );
    push_csv_row(
        out,
        "Copula",
        "Clayton Crash Amplification",
        format!("{:.2}x", e.clayton_amp),
    );
}

/// Formats a formula-safe CSV audit summary of the active Actuarial Workbench state.
pub fn format_actuarial_csv(state: &ActuarialState, cache: &ActuarialCache) -> String {
    let mut out = String::from("domain,metric,value\n");
    let (l, r) = (&cache.life, &cache.ruin);
    push_csv_row(
        &mut out,
        "Life",
        "Whole-Life NSP A_x ($)",
        format!("{:.2}", l.a_x),
    );
    push_csv_row(
        &mut out,
        "Life",
        "Discrete Reserve tVx ($)",
        format!("{:.2}", l.discrete_reserve_t),
    );
    push_csv_row(
        &mut out,
        "Life",
        "Thiele Continuous Reserve ($)",
        format!("{:.2}", l.thiele_reserve_t),
    );
    push_csv_row(
        &mut out,
        "Ruin",
        "Pareto Ruin Probability",
        format!("{:.6}", r.pareto_ruin_at_u),
    );
    push_csv_row(
        &mut out,
        "Ruin",
        "Exponential Ruin Probability",
        format!("{:.6}", r.exp_ruin_at_u),
    );
    push_csv_row(
        &mut out,
        "Ruin",
        "XL Layer Expected Loss",
        format!("{:.4}", r.xl_expected_loss),
    );
    push_reserving_and_evt_csv_rows(&mut out, cache);
    out.push_str(&format!("# view={:?}\n", state.view));
    out
}

/// Formats a structured JSON audit report for export or clipboard copy.
pub fn format_actuarial_json(state: &ActuarialState, cache: &ActuarialCache) -> String {
    let report = serde_json::json!({
        "schema_version": "1.0",
        "domain": "actuarial",
        "state": state,
        "summary": {
            "a_x": cache.life.a_x,
            "discrete_reserve_t": cache.life.discrete_reserve_t,
            "thiele_reserve_t": cache.life.thiele_reserve_t,
            "pareto_ruin": cache.ruin.pareto_ruin_at_u,
            "mack_paid": cache.reserving.total_paid,
            "mack_ibnr": cache.reserving.total_ibnr,
            "mack_ultimate": cache.reserving.total_ultimate,
            "buhlmann_straub_premium": cache.reserving.credibility_premium,
            "gpd_scr_995": cache.evt.scr_995,
            "gpd_pml_996": cache.evt.pml_996,
            "clayton_crash_prob": cache.evt.p_clayton,
            "clayton_amplification": cache.evt.clayton_amp,
            "student_t_crash_prob": cache.evt.p_student_t,
        }
    });
    serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".into())
}

// [cite:actuarial_mathematics]
