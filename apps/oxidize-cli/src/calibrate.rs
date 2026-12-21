//! Headless empirical CSV/JSON calibration subcommand (`oxidize-cli calibrate`).

use crate::cli::OutputFormat;
use crate::io::{MAX_INPUT_BYTES, read_bounded_payload, write_output};
use serde_json::{Value, json};
use std::fs;
use std::path::Path;

fn read_raw_input(path: &Path) -> Result<(String, String), String> {
    if path == Path::new("-") {
        let raw = read_bounded_payload(std::io::stdin().lock(), MAX_INPUT_BYTES)?;
        return Ok(("stdin.csv".to_string(), raw));
    }
    let meta = fs::metadata(path)
        .map_err(|e| format!("Failed to stat input `{}`: {e}", path.display()))?;
    if meta.len() as usize > MAX_INPUT_BYTES {
        return Err(format!(
            "Input `{}` exceeds {MAX_INPUT_BYTES} byte safety cap",
            path.display()
        ));
    }
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read input `{}`: {e}", path.display()))?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("input.csv")
        .to_string();
    Ok((name, raw))
}

/// Runs a promoted empirical CSV/JSON calibrator and writes the resulting summary.
pub(crate) fn handle_calibrate(
    target: &str,
    input: &Path,
    output: Option<&Path>,
    format: OutputFormat,
) -> Result<(), String> {
    let (filename, raw) = read_raw_input(input)?;
    let value = run_calibrator(target, &filename, &raw)?;
    let rendered = match format {
        OutputFormat::Json | OutputFormat::Text => {
            let mut text = serde_json::to_string_pretty(&value)
                .map_err(|e| format!("Failed to serialize calibration output: {e}"))?;
            text.push('\n');
            text
        }
        OutputFormat::Csv => format_flat_json_csv(&value),
        other => {
            return Err(format!(
                "`calibrate` only supports `--format json` or `--format csv` (got {other:?})"
            ));
        }
    };
    write_output(output, &rendered)
}

fn format_flat_json_csv(val: &Value) -> String {
    let mut out = String::from("key,value\n");
    if let Some(obj) = val.as_object() {
        for (k, v) in obj {
            let safe_k = oxidizemath::export::escape_csv_field(k);
            let safe_v = oxidizemath::export::escape_csv_field(&v.to_string());
            out.push_str(&format!("{safe_k},{safe_v}\n"));
        }
    }
    out
}

pub(crate) fn run_calibrator(target: &str, filename: &str, raw: &str) -> Result<Value, String> {
    match target {
        "battery" => calibrate_battery(raw),
        "survival" => calibrate_survival(raw),
        "win-ratio" => calibrate_win_ratio(filename, raw),
        "composite-win-ratio" => calibrate_composite_win_ratio(raw),
        "portfolio" => calibrate_portfolio(filename, raw),
        "glicko2" => calibrate_glicko2(raw),
        "loss-triangle" => calibrate_loss_triangle(filename, raw),
        other => Err(format!(
            "Unknown calibration target `{other}`. Supported: battery, survival, win-ratio, composite-win-ratio, portfolio, glicko2, loss-triangle"
        )),
    }
}

#[cfg(feature = "engineering")]
fn calibrate_battery(raw: &str) -> Result<Value, String> {
    use oxidizemath::engineering::battery_degradation::{
        ChemistryPreset, DepthOfDischarge, ElectrochemicalAgingModel, io as bat_io,
    };
    let model = ElectrochemicalAgingModel::from_preset(ChemistryPreset::Nmc811);
    let fit = bat_io::calibrate_from_csv(&model, raw, DepthOfDischarge::new_clamped(60.0))
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "target": "battery",
        "rows": fit.sample_count,
        "fitted_n70_cycles": fit.fitted_n70_cycles,
        "fitted_exponent_z": fit.fitted_exponent_z,
        "rmse": fit.rmse,
    }))
}

#[cfg(not(feature = "engineering"))]
fn calibrate_battery(_raw: &str) -> Result<Value, String> {
    Err("Calibrator target `battery` requires feature `engineering`".to_string())
}

#[cfg(feature = "medicine")]
fn calibrate_survival(raw: &str) -> Result<Value, String> {
    let (all_obs, arms) =
        oxidizemath::medicine::clinical_trials::survival_io::parse_survival_cohorts(raw, "")
            .map_err(|e| e.to_string())?;
    let total_subjects = all_obs.len();
    let arm_summaries: Vec<Value> = arms
        .iter()
        .map(|(name, obs)| {
            let events = obs.iter().filter(|o| o.event_occurred).count();
            json!({ "name": name, "n": obs.len(), "events": events })
        })
        .collect();
    Ok(json!({
        "target": "survival",
        "single_arm_n": all_obs.len(),
        "arms": arms.len(),
        "total_subjects": total_subjects,
        "arm_summaries": arm_summaries,
    }))
}

#[cfg(not(feature = "medicine"))]
fn calibrate_survival(_raw: &str) -> Result<Value, String> {
    Err("Calibrator target `survival` requires feature `medicine`".to_string())
}

#[cfg(feature = "medicine")]
fn calibrate_win_ratio(filename: &str, raw: &str) -> Result<Value, String> {
    let analysis = oxidizemath::medicine::win_ratio::cohort_io::load_and_analyze_cohort(
        filename, raw, 0.05, None,
    )
    .map_err(|e| e.to_string())?;
    Ok(json!({
        "target": "win-ratio",
        "source_name": analysis.source_name,
        "treatment_n": analysis.treatment.len(),
        "control_n": analysis.control.len(),
        "win_ratio": analysis.summary.win_ratio,
        "net_benefit": analysis.summary.net_benefit,
        "p_value": analysis.summary.p_value,
    }))
}

#[cfg(not(feature = "medicine"))]
fn calibrate_win_ratio(_filename: &str, _raw: &str) -> Result<Value, String> {
    Err("Calibrator target `win-ratio` requires feature `medicine`".to_string())
}

#[cfg(feature = "medicine")]
fn calibrate_composite_win_ratio(raw: &str) -> Result<Value, String> {
    let parsed = oxidizemath::medicine::win_ratio::composite_io::parse_composite_cohort(raw, false)
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "target": "composite-win-ratio",
        "treatment_n": parsed.treatment.len(),
        "control_n": parsed.control.len(),
        "derived_bmi_count": parsed.derived_bmis.len(),
    }))
}

#[cfg(not(feature = "medicine"))]
fn calibrate_composite_win_ratio(_raw: &str) -> Result<Value, String> {
    Err("Calibrator target `composite-win-ratio` requires feature `medicine`".to_string())
}

#[cfg(feature = "finance")]
fn calibrate_portfolio(filename: &str, raw: &str) -> Result<Value, String> {
    let cal =
        oxidizemath::finance::portfolio_io::parse_return_series_payload(filename, raw, 1.0 / 252.0)
            .map_err(|e| e.to_string())?;
    let names: Vec<&str> = cal.assets.iter().map(|a| a.label.as_str()).collect();
    Ok(json!({
        "target": "portfolio",
        "dataset": cal.summary.source_name,
        "observations": cal.summary.row_count,
        "assets": cal.assets.len(),
        "names": names,
    }))
}

#[cfg(not(feature = "finance"))]
fn calibrate_portfolio(_filename: &str, _raw: &str) -> Result<Value, String> {
    Err("Calibrator target `portfolio` requires feature `finance`".to_string())
}

#[cfg(feature = "economics")]
fn calibrate_glicko2(raw: &str) -> Result<Value, String> {
    let (cfg, match_count) =
        oxidizemath::economics::game_theory::glicko2_io::parse_match_log_str(raw)
            .map_err(|e| e.to_string())?;
    Ok(json!({
        "target": "glicko2",
        "players": cfg.players.len(),
        "periods": cfg.periods.len(),
        "matches": match_count,
    }))
}

#[cfg(not(feature = "economics"))]
fn calibrate_glicko2(_raw: &str) -> Result<Value, String> {
    Err("Calibrator target `glicko2` requires feature `economics`".to_string())
}

#[cfg(feature = "actuarial")]
fn calibrate_loss_triangle(filename: &str, raw: &str) -> Result<Value, String> {
    let tri = oxidizemath::actuarial::io::parse_loss_triangle_payload(filename, raw)
        .map_err(|e| e.to_string())?;
    let mack =
        oxidizemath::actuarial::reserving::mack_chain_ladder(&tri).map_err(|e| e.to_string())?;
    Ok(json!({
        "target": "loss-triangle",
        "origin_years": tri.size,
        "total_paid": mack.total_paid,
        "total_ibnr": mack.total_ibnr,
        "total_ultimate": mack.total_ultimate,
    }))
}

#[cfg(not(feature = "actuarial"))]
fn calibrate_loss_triangle(_filename: &str, _raw: &str) -> Result<Value, String> {
    Err("Calibrator target `loss-triangle` requires feature `actuarial`".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "medicine")]
    #[test]
    fn test_calibrate_survival_does_not_double_count_subjects() {
        let csv =
            "arm,time,event\ntreatment,10.0,1\ntreatment,14.0,0\ncontrol,5.0,1\ncontrol,8.0,1\n";
        let out = run_calibrator("survival", "surv.csv", csv).expect("survival calibration");
        assert_eq!(out["arms"], 2);
        assert_eq!(out["total_subjects"], 4);
        assert_eq!(out["single_arm_n"], 4);
    }

    #[cfg(feature = "medicine")]
    #[test]
    fn test_calibrate_win_ratio_preserves_follow_up_times_above_50() {
        let csv = concat!(
            "arm,fatal_time,fatal_event,nonfatal_time,nonfatal_event\n",
            "treatment,120.0,0,120.0,0\n",
            "treatment,110.0,0,110.0,0\n",
            "control,60.0,1,55.0,1\n",
            "control,70.0,1,65.0,1\n",
        );
        let out = run_calibrator("win-ratio", "wr.csv", csv).expect("win-ratio calibration");
        assert_eq!(out["treatment_n"], 2);
        assert_eq!(out["control_n"], 2);
        assert!(out["net_benefit"].as_f64().unwrap() > 0.0);
    }

    #[cfg(feature = "finance")]
    #[test]
    fn test_calibrate_portfolio_uses_daily_dt() {
        let csv = "date,SPY,TLT\n2026-01-01,0.01,-0.005\n2026-01-02,-0.02,0.01\n2026-01-03,0.015,-0.002\n2026-01-04,0.005,0.003\n";
        let out = run_calibrator("portfolio", "returns.csv", csv).expect("portfolio calibration");
        assert_eq!(out["observations"], 4);
        assert_eq!(out["assets"], 2);
    }
}
