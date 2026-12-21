//! Single-arm, multi-arm CSV/TSV, and optional separate Control-arm survival cohort parser.

// [cite:clinical_trials_statistics]

use super::survival_analysis::Observation;
use super::types::{ClinicalTrialError, SurvivalTime};
use math_commons::registry::MAX_ITERATIONS;
use oxidize_core::export::BoundedDelimitedReader;

/// Named survival-analysis arm bucket `(arm_name, observations)`.
pub type ArmBucket = (String, Vec<Observation>);

fn parse_event_flag(line_idx: usize, event_str: &str) -> Result<bool, ClinicalTrialError> {
    match event_str.parse::<u8>() {
        Ok(1) => Ok(true),
        Ok(0) => Ok(false),
        _ if event_str.eq_ignore_ascii_case("true") || event_str.eq_ignore_ascii_case("event") => {
            Ok(true)
        }
        _ if event_str.eq_ignore_ascii_case("false")
            || event_str.eq_ignore_ascii_case("censored") =>
        {
            Ok(false)
        }
        _ => Err(ClinicalTrialError::InvalidData(format!(
            "Line {}: Event must be 1 (event) or 0 (censored)",
            line_idx + 1
        ))),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ThreeColOrder {
    ArmTimeEvent,
    TimeEventArm,
}

fn is_header_line(parts: &[&str]) -> bool {
    parts.iter().any(|raw| {
        matches!(
            raw.trim().trim_matches('"').to_ascii_lowercase().as_str(),
            "time" | "duration" | "t" | "survival_time" | "arm" | "group" | "cohort"
        )
    })
}

fn detect_header_three_col_order(parts: &[&str]) -> Option<ThreeColOrder> {
    if parts.len() != 3 {
        return None;
    }
    let c0 = parts[0].trim().trim_matches('"').to_ascii_lowercase();
    let c2 = parts[2].trim().trim_matches('"').to_ascii_lowercase();
    if matches!(c0.as_str(), "arm" | "group" | "cohort") {
        Some(ThreeColOrder::ArmTimeEvent)
    } else if matches!(c2.as_str(), "arm" | "group" | "cohort")
        || matches!(c0.as_str(), "time" | "duration" | "t" | "survival_time")
    {
        Some(ThreeColOrder::TimeEventArm)
    } else {
        None
    }
}

fn is_binary_code(raw: &str) -> bool {
    matches!(raw.trim().trim_matches('"'), "0" | "1")
}

fn infer_three_col_order(rows: &[(usize, Vec<&str>)]) -> Option<ThreeColOrder> {
    if rows.is_empty() || rows.iter().any(|(_, p)| p.len() != 3) {
        return None;
    }
    let can_ate = rows.iter().all(|(idx, p)| {
        let p0 = p[0].trim().trim_matches('"');
        let p1 = p[1].trim().trim_matches('"');
        let p2 = p[2].trim().trim_matches('"');
        !p0.is_empty() && p1.parse::<f64>().is_ok() && parse_event_flag(*idx, p2).is_ok()
    });
    let can_tea = rows.iter().all(|(idx, p)| {
        let p0 = p[0].trim().trim_matches('"');
        let p1 = p[1].trim().trim_matches('"');
        let p2 = p[2].trim().trim_matches('"');
        !p2.is_empty() && p0.parse::<f64>().is_ok() && parse_event_flag(*idx, p1).is_ok()
    });
    match (can_ate, can_tea) {
        (true, false) => Some(ThreeColOrder::ArmTimeEvent),
        (false, true) => Some(ThreeColOrder::TimeEventArm),
        (true, true) => {
            let col0_all_binary = rows.iter().all(|(_, p)| is_binary_code(p[0]));
            let col2_all_binary = rows.iter().all(|(_, p)| is_binary_code(p[2]));
            if !col0_all_binary && col2_all_binary {
                Some(ThreeColOrder::TimeEventArm)
            } else {
                Some(ThreeColOrder::ArmTimeEvent)
            }
        }
        (false, false) => None,
    }
}

fn canonicalize_arm_label(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches('"');
    match trimmed.to_ascii_lowercase().as_str() {
        "treatment" | "treated" | "trt" | "active" | "1" => "Treatment".to_string(),
        "control" | "ctrl" | "placebo" | "0" => "Control".to_string(),
        _ => trimmed.to_string(),
    }
}

fn parse_three_col_fields<'a>(
    line_idx: usize,
    parts: &[&'a str],
    order: Option<ThreeColOrder>,
) -> Result<(String, &'a str, &'a str), ClinicalTrialError> {
    let p0 = parts[0].trim().trim_matches('"');
    let p1 = parts[1].trim().trim_matches('"');
    let p2 = parts[2].trim().trim_matches('"');
    let empty_err = || {
        ClinicalTrialError::InvalidData(format!("Line {}: Arm label cannot be empty", line_idx + 1))
    };
    match order {
        Some(ThreeColOrder::ArmTimeEvent) => {
            if p0.is_empty() {
                return Err(empty_err());
            }
            Ok((canonicalize_arm_label(p0), p1, p2))
        }
        Some(ThreeColOrder::TimeEventArm) => {
            if p2.is_empty() {
                return Err(empty_err());
            }
            Ok((canonicalize_arm_label(p2), p0, p1))
        }
        None => {
            if p1.parse::<f64>().is_ok() && parse_event_flag(line_idx, p2).is_ok() {
                if p0.is_empty() {
                    return Err(empty_err());
                }
                Ok((canonicalize_arm_label(p0), p1, p2))
            } else if p0.parse::<f64>().is_ok() && parse_event_flag(line_idx, p1).is_ok() {
                if p2.is_empty() {
                    return Err(empty_err());
                }
                Ok((canonicalize_arm_label(p2), p0, p1))
            } else {
                Err(ClinicalTrialError::InvalidData(format!(
                    "Line {}: Invalid 3-column survival row (expected 'arm, time, event' or 'time, event, arm')",
                    line_idx + 1
                )))
            }
        }
    }
}

fn parse_survival_row(
    line_idx: usize,
    parts: &[&str],
    allow_three_col: bool,
    three_col_order: Option<ThreeColOrder>,
) -> Result<(String, Observation), ClinicalTrialError> {
    let (arm_name, time_str, event_str) = match parts.len() {
        2 => (
            "Cohort".to_string(),
            parts[0].trim().trim_matches('"'),
            parts[1].trim().trim_matches('"'),
        ),
        3 if allow_three_col => parse_three_col_fields(line_idx, parts, three_col_order)?,
        _ if allow_three_col => {
            return Err(ClinicalTrialError::InvalidData(format!(
                "Line {}: Expected 'time, event' or 'arm, time, event'",
                line_idx + 1
            )));
        }
        _ => {
            return Err(ClinicalTrialError::InvalidData(format!(
                "Line {}: Expected 'time, event'",
                line_idx + 1
            )));
        }
    };

    let time_val = time_str.parse::<f64>().map_err(|_| {
        ClinicalTrialError::InvalidData(format!(
            "Line {}: Invalid time '{}'",
            line_idx + 1,
            time_str
        ))
    })?;
    let event_occurred = parse_event_flag(line_idx, event_str)?;
    let time = SurvivalTime::new(time_val)
        .map_err(|e| ClinicalTrialError::InvalidData(format!("Line {}: {}", line_idx + 1, e)))?;

    Ok((
        arm_name,
        Observation {
            time,
            event_occurred,
        },
    ))
}

fn push_arm_obs(buckets: &mut Vec<ArmBucket>, arm: String, obs: Observation) {
    if let Some((_, bucket)) = buckets
        .iter_mut()
        .find(|(existing, _)| existing.eq_ignore_ascii_case(&arm))
    {
        bucket.push(obs);
    } else {
        buckets.push((arm, vec![obs]));
    }
}

fn prefix_err(err_prefix: &str, err: ClinicalTrialError) -> ClinicalTrialError {
    if err_prefix.is_empty() {
        return err;
    }
    match err {
        ClinicalTrialError::InvalidData(msg) => {
            ClinicalTrialError::InvalidData(format!("{err_prefix}{msg}"))
        }
        other => ClinicalTrialError::InvalidData(format!("{err_prefix}{other}")),
    }
}

fn parse_block_into(
    raw_text: &str,
    allow_three_col: bool,
    err_prefix: &str,
    all_obs: &mut Vec<Observation>,
    arm_buckets: &mut Vec<ArmBucket>,
) -> Result<(), ClinicalTrialError> {
    let parsed_rows = BoundedDelimitedReader::new()
        .with_max_rows(MAX_ITERATIONS + 2)
        .with_max_cols(16)
        .parse_rows(raw_text)
        .map_err(|e| ClinicalTrialError::InvalidData(format!("{err_prefix}{e}")))?;
    let mut saw_data_row = false;
    let mut header_order: Option<ThreeColOrder> = None;
    let (mut seen_two_col, mut seen_three_col) = (false, false);
    let mut rows: Vec<(usize, Vec<&str>)> = Vec::new();

    for parsed in &parsed_rows {
        let line_idx = parsed.line_number - 1;
        let parts: Vec<&str> = parsed.fields.iter().map(String::as_str).collect();
        if !saw_data_row && is_header_line(&parts) {
            saw_data_row = true;
            header_order = detect_header_three_col_order(&parts);
            continue;
        }
        saw_data_row = true;
        if all_obs.len() + rows.len() >= MAX_ITERATIONS {
            return Err(ClinicalTrialError::InvalidData(format!(
                "{err_prefix}Line {}: Maximum of {MAX_ITERATIONS} observations exceeded",
                line_idx + 1
            )));
        }
        seen_two_col |= parts.len() == 2;
        seen_three_col |= parts.len() == 3;
        if seen_two_col && seen_three_col {
            return Err(ClinicalTrialError::InvalidData(format!(
                "{err_prefix}Line {}: Cannot mix 2-column and 3-column survival rows",
                line_idx + 1
            )));
        }
        rows.push((line_idx, parts));
    }

    let resolved_order = if allow_three_col && seen_three_col {
        header_order.or_else(|| infer_three_col_order(&rows))
    } else {
        None
    };

    for (line_idx, parts) in rows {
        let (parsed_arm, obs) =
            parse_survival_row(line_idx, &parts, allow_three_col, resolved_order)
                .map_err(|e| prefix_err(err_prefix, e))?;
        let target_arm = if allow_three_col {
            parsed_arm
        } else {
            "Control".to_string()
        };
        all_obs.push(obs);
        push_arm_obs(arm_buckets, target_arm, obs);
    }
    Ok(())
}

/// Parses primary `input_text` plus optional separate `control_text` into validated arm buckets.
pub fn parse_survival_cohorts(
    input_text: &str,
    control_text: &str,
) -> Result<(Vec<Observation>, Vec<ArmBucket>), ClinicalTrialError> {
    let mut all_obs = Vec::new();
    let mut arm_buckets: Vec<ArmBucket> = Vec::new();
    parse_block_into(input_text, true, "", &mut all_obs, &mut arm_buckets)?;

    if !control_text.trim().is_empty() {
        for (arm_name, _) in &mut arm_buckets {
            if arm_name == "Cohort" {
                *arm_name = "Treatment".to_string();
            }
        }
        parse_block_into(
            control_text,
            false,
            "Control arm ",
            &mut all_obs,
            &mut arm_buckets,
        )?;
    }

    Ok((all_obs, arm_buckets))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_three_column_and_two_arm_survival_cohorts() {
        let csv =
            "arm,time,event\ntreatment,10.0,1\ntreatment,14.0,0\ncontrol,5.0,1\ncontrol,8.0,1\n";
        let (obs, buckets) = parse_survival_cohorts(csv, "").expect("valid survival CSV");
        assert_eq!(obs.len(), 4);
        assert_eq!(buckets.len(), 2);
        assert_eq!(buckets[0].0, "Treatment");
        assert_eq!(buckets[1].0, "Control");
    }
}
