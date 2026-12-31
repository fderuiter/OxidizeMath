//! Headless empirical CSV/JSON calibration subcommand (`oxidize-cli calibrate`).

use crate::cli::OutputFormat;
use crate::io::{MAX_INPUT_BYTES, read_bounded_payload, write_output};
use serde_json::Value;
#[cfg(any(
    feature = "actuarial",
    feature = "engineering",
    feature = "finance",
    feature = "medicine",
    all(feature = "economics", feature = "analytics")
))]
use serde_json::json;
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

pub(crate) fn format_flat_json_csv(val: &Value) -> String {
    let mut out = String::from("key,value\n");
    if let Some(obj) = val.as_object() {
        for (k, v) in obj {
            let safe_k = oxidizemath::export::escape_csv_field(k);
            let safe_v = crate::io::format_csv_metric_value(v);
            out.push_str(&format!("{safe_k},{safe_v}\n"));
        }
    }
    out
}

#[cfg(any(
    feature = "actuarial",
    feature = "engineering",
    feature = "finance",
    feature = "medicine",
    all(feature = "economics", feature = "analytics")
))]
fn serialize_f64_value(value: f64) -> Value {
    if value.is_finite() {
        json!(value)
    } else if value.is_nan() {
        Value::String("NaN".to_string())
    } else if value.is_sign_positive() {
        Value::String("Infinity".to_string())
    } else {
        Value::String("-Infinity".to_string())
    }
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
        "fitted_n70_cycles": serialize_f64_value(fit.fitted_n70_cycles),
        "fitted_exponent_z": serialize_f64_value(fit.fitted_exponent_z),
        "rmse": serialize_f64_value(fit.rmse),
    }))
}

#[cfg(not(feature = "engineering"))]
fn calibrate_battery(_raw: &str) -> Result<Value, String> {
    Err("Calibrator target `battery` requires feature `engineering`".to_string())
}

#[cfg(feature = "medicine")]
fn summarize_km_curve(
    curve: &[oxidizemath::medicine::clinical_trials::survival_analysis::TimePoint],
) -> (usize, Option<f64>, Option<f64>) {
    let median = curve
        .iter()
        .find(|tp| tp.survival_probability <= 0.5)
        .map(|tp| tp.time);
    let final_surv = curve.last().map(|tp| tp.survival_probability);
    (curve.len(), median, final_surv)
}

#[cfg(feature = "medicine")]
fn evaluate_two_arm_survival(
    arms: &[(
        String,
        Vec<oxidizemath::medicine::clinical_trials::survival_analysis::Observation>,
    )],
) -> (Option<Value>, Value, bool) {
    use oxidizemath::medicine::clinical_trials::survival_analysis::{
        log_rank_test, try_estimate_hazard_ratio,
    };
    if arms.len() < 2 {
        return (None, Value::Null, false);
    }
    let lr = log_rank_test(&arms[0].1, &arms[1].1).ok().map(|res| {
        json!({
            "arm1": arms[0].0,
            "arm2": arms[1].0,
            "statistic": serialize_f64_value(res.statistic),
            "p_value": serialize_f64_value(res.p_value),
            "observed_group1": serialize_f64_value(res.observed_group1),
            "expected_group1": serialize_f64_value(res.expected_group1),
            "variance": serialize_f64_value(res.variance),
        })
    });
    let (hr_val, hr_finite) = match try_estimate_hazard_ratio(&arms[0].1, &arms[1].1) {
        Ok(hr) => (serialize_f64_value(hr), hr.is_finite()),
        Err(_) => (Value::Null, false),
    };
    (lr, hr_val, hr_finite)
}

#[cfg(feature = "medicine")]
fn calibrate_survival(raw: &str) -> Result<Value, String> {
    use oxidizemath::medicine::clinical_trials::survival_analysis::kaplan_meier;
    let (all_obs, arms) =
        oxidizemath::medicine::clinical_trials::survival_io::parse_survival_cohorts(raw, "")
            .map_err(|e| e.to_string())?;
    let total_subjects = all_obs.len();
    let (pooled_km_points, pooled_median, pooled_final) =
        summarize_km_curve(&kaplan_meier(&all_obs));
    let arm_summaries: Vec<Value> = arms
        .iter()
        .map(|(name, obs)| {
            let events = obs.iter().filter(|o| o.event_occurred).count();
            let (km_points, median_survival, final_survival) =
                summarize_km_curve(&kaplan_meier(obs));
            json!({
                "name": name,
                "n": obs.len(),
                "events": events,
                "km_points": km_points,
                "median_survival": median_survival.map(serialize_f64_value),
                "final_survival": final_survival.map(serialize_f64_value),
            })
        })
        .collect();
    let (log_rank, hazard_ratio, hazard_ratio_is_finite) = evaluate_two_arm_survival(&arms);
    Ok(json!({
        "target": "survival",
        "single_arm_n": all_obs.len(),
        "arms": arms.len(),
        "total_subjects": total_subjects,
        "kaplan_meier_points": pooled_km_points,
        "median_survival": pooled_median.map(serialize_f64_value),
        "final_survival": pooled_final.map(serialize_f64_value),
        "arm_summaries": arm_summaries,
        "log_rank": log_rank,
        "hazard_ratio": hazard_ratio,
        "hazard_ratio_is_finite": hazard_ratio_is_finite,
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
        "win_ratio": serialize_f64_value(analysis.summary.win_ratio),
        "win_ratio_is_finite": analysis.summary.win_ratio.is_finite(),
        "net_benefit": serialize_f64_value(analysis.summary.net_benefit),
        "p_value": serialize_f64_value(analysis.summary.p_value),
    }))
}

#[cfg(not(feature = "medicine"))]
fn calibrate_win_ratio(_filename: &str, _raw: &str) -> Result<Value, String> {
    Err("Calibrator target `win-ratio` requires feature `medicine`".to_string())
}

#[cfg(feature = "medicine")]
fn format_composite_unmatched_json(
    parsed: &oxidizemath::medicine::win_ratio::composite_io::ParsedCompositeCohort,
    summary: &oxidizemath::medicine::win_ratio::pair_comparison::UnmatchedWinRatioSummary,
    tier_counts: &[oxidizemath::medicine::win_ratio::pair_comparison::TierCount],
) -> Value {
    let tiers: Vec<Value> = tier_counts
        .iter()
        .map(|t| {
            json!({
                "tier_index": t.tier_index + 1, "wins": t.wins,
                "losses": t.losses, "ties_remaining": t.ties_remaining,
            })
        })
        .collect();
    json!({
        "target": "composite-win-ratio",
        "treatment_n": parsed.treatment.len(),
        "control_n": parsed.control.len(),
        "derived_bmi_count": parsed.derived_bmis.len(),
        "total_pairs": summary.total_pairs, "wins": summary.wins,
        "losses": summary.losses, "ties": summary.ties,
        "win_ratio": serialize_f64_value(summary.win_ratio),
        "win_ratio_is_finite": summary.win_ratio.is_finite(),
        "win_odds": serialize_f64_value(summary.win_odds),
        "win_odds_is_finite": summary.win_odds.is_finite(),
        "net_benefit": serialize_f64_value(summary.net_benefit),
        "ci_low": serialize_f64_value(summary.ci_low),
        "ci_high": serialize_f64_value(summary.ci_high),
        "z_score": serialize_f64_value(summary.z_score),
        "p_value": serialize_f64_value(summary.p_value),
        "tiers": tiers,
    })
}

#[cfg(feature = "medicine")]
fn calibrate_composite_win_ratio(raw: &str) -> Result<Value, String> {
    use oxidizemath::medicine::win_ratio::pair_comparison::{
        HigherIsBetter, UnmatchedPairing, WinRatioAnalysis, calculate_win_ratio,
    };
    let parsed = oxidizemath::medicine::win_ratio::composite_io::parse_composite_cohort(raw, false)
        .map_err(|e| e.to_string())?;
    let n_tiers = parsed.treatment.first().map_or(0, Vec::len);
    let mut analysis = WinRatioAnalysis::<f64>::new();
    for _ in 0..n_tiers {
        analysis = analysis.add_strategy(Box::new(HigherIsBetter));
    }
    if let Some((summary, tier_counts)) =
        analysis.evaluate_unmatched(&parsed.treatment, &parsed.control, 0.05)
    {
        return Ok(format_composite_unmatched_json(
            &parsed,
            &summary,
            &tier_counts,
        ));
    }
    let tier_counts = analysis
        .evaluate_tiers(&parsed.treatment, &parsed.control, &UnmatchedPairing)
        .map_err(|e| e.to_string())?;
    let wins: usize = tier_counts.iter().map(|t| t.wins).sum();
    let losses: usize = tier_counts.iter().map(|t| t.losses).sum();
    let ties = tier_counts.last().map_or(0, |t| t.ties);
    let wr = if wins == 0 && losses == 0 {
        f64::NAN
    } else {
        calculate_win_ratio(wins as i32, losses as i32)
    };
    let tiers: Vec<Value> = tier_counts
        .iter()
        .enumerate()
        .map(|(i, t)| json!({ "tier_index": i + 1, "wins": t.wins, "losses": t.losses, "ties_remaining": t.ties }))
        .collect();
    Ok(json!({
        "target": "composite-win-ratio",
        "treatment_n": parsed.treatment.len(), "control_n": parsed.control.len(),
        "derived_bmi_count": parsed.derived_bmis.len(),
        "total_pairs": parsed.treatment.len().saturating_mul(parsed.control.len()),
        "wins": wins, "losses": losses, "ties": ties,
        "win_ratio": serialize_f64_value(wr), "win_ratio_is_finite": wr.is_finite(),
        "tiers": tiers,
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
    let asset_moments: Vec<Value> = cal
        .assets
        .iter()
        .map(|a| {
            json!({
                "label": a.label,
                "mu": serialize_f64_value(a.mu),
                "sigma": serialize_f64_value(a.sigma),
                "marginal_u": serialize_f64_value(a.marginal_u),
            })
        })
        .collect();
    let corr_upper: Vec<Value> = cal
        .corr_upper
        .iter()
        .map(|&v| serialize_f64_value(v))
        .collect();
    let ou_calibrated = cal.summary.ou_calibrated.map(|(mu, theta, sigma)| {
        json!({
            "mu": serialize_f64_value(mu),
            "theta": serialize_f64_value(theta),
            "sigma": serialize_f64_value(sigma),
        })
    });
    Ok(json!({
        "target": "portfolio",
        "dataset": cal.summary.source_name,
        "observations": cal.summary.row_count,
        "assets": cal.assets.len(),
        "names": names,
        "asset_moments": asset_moments,
        "mean_rho": serialize_f64_value(cal.mean_rho),
        "corr_upper": corr_upper,
        "ou_calibrated": ou_calibrated,
    }))
}

#[cfg(not(feature = "finance"))]
fn calibrate_portfolio(_filename: &str, _raw: &str) -> Result<Value, String> {
    Err("Calibrator target `portfolio` requires feature `finance`".to_string())
}

#[cfg(all(feature = "economics", feature = "analytics"))]
fn calibrate_glicko2(raw: &str) -> Result<Value, String> {
    use oxidizemath::analytics::glicko2::{
        GlickoPlayer, PeriodMatch, Rating, RatingDeviation, SystemConstant, Volatility,
        evaluate_rating_period,
    };
    let (cfg, match_count) =
        oxidizemath::economics::game_theory::glicko2_io::parse_match_log_str(raw)
            .map_err(|e| e.to_string())?;
    let tau = SystemConstant::new(cfg.tau).map_err(|e| e.to_string())?;
    let mut roster: Vec<GlickoPlayer> = cfg
        .players
        .iter()
        .map(|p| {
            Ok(GlickoPlayer::new(
                Rating::new(p.rating).map_err(|e| e.to_string())?,
                RatingDeviation::new(p.rd).map_err(|e| e.to_string())?,
                Volatility::new(p.volatility).map_err(|e| e.to_string())?,
            ))
        })
        .collect::<Result<_, String>>()?;
    for period in &cfg.periods {
        let matches: Vec<PeriodMatch> = period
            .matches
            .iter()
            .map(|m| PeriodMatch::new(m.player_a, m.player_b, m.score_a).map_err(|e| e.to_string()))
            .collect::<Result<_, String>>()?;
        roster = evaluate_rating_period(&roster, &matches, &tau).map_err(|e| e.to_string())?;
    }
    let ratings: Vec<Value> = cfg
        .players
        .iter()
        .zip(roster.iter())
        .map(|(spec, player)| {
            json!({
                "name": spec.name,
                "rating": serialize_f64_value(player.rating.value()),
                "rd": serialize_f64_value(player.rating_deviation.value()),
                "volatility": serialize_f64_value(player.volatility.value()),
            })
        })
        .collect();
    Ok(json!({
        "target": "glicko2",
        "players": cfg.players.len(),
        "periods": cfg.periods.len(),
        "matches": match_count,
        "tau": serialize_f64_value(cfg.tau),
        "ratings": ratings,
    }))
}

#[cfg(not(all(feature = "economics", feature = "analytics")))]
fn calibrate_glicko2(_raw: &str) -> Result<Value, String> {
    Err("Calibrator target `glicko2` requires features `economics` and `analytics`".to_string())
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
        "total_paid": serialize_f64_value(mack.total_paid),
        "total_ibnr": serialize_f64_value(mack.total_ibnr),
        "total_ultimate": serialize_f64_value(mack.total_ultimate),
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
