//! Headless CSV and JSON match-log parser and validator for Glicko-2 tournament rating periods.

// [cite:game_theory]

use oxidize_core::export::{BoundedDelimitedReader, strip_utf8_bom};
use serde::Deserialize;
use std::collections::BTreeMap;

mod types;

pub use types::{
    Glicko2MatchSpec, Glicko2PairingMode, Glicko2PeriodSpec, Glicko2PlayerSpec,
    Glicko2TournamentConfig, MAX_TOURNAMENT_PERIODS, MAX_TOURNAMENT_PLAYERS, MatchLogIoError,
};

#[derive(Deserialize)]
#[serde(untagged)]
enum PlayerSelector {
    Index(usize),
    Name(String),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JsonMatchRecord {
    #[serde(default)]
    period: Option<usize>,
    player_a: PlayerSelector,
    player_b: PlayerSelector,
    score_a: f64,
}

fn resolve_or_add_csv_player(
    token: &str,
    players: &mut Vec<Glicko2PlayerSpec>,
) -> Result<usize, MatchLogIoError> {
    let trimmed = token.trim().trim_matches('"');
    if trimmed.is_empty() {
        return Err(MatchLogIoError::InvalidPayload(
            "Empty competitor identifier in match log".into(),
        ));
    }
    if let Some(idx) = players
        .iter()
        .position(|p| p.name.eq_ignore_ascii_case(trimmed))
    {
        return Ok(idx);
    }
    if let Ok(idx) = trimmed.parse::<usize>() {
        return (idx < players.len()).then_some(idx).ok_or_else(|| {
            MatchLogIoError::InvalidPayload(format!(
                "Player index {idx} out of bounds for {} players",
                players.len()
            ))
        });
    }
    if players.len() >= MAX_TOURNAMENT_PLAYERS {
        return Err(MatchLogIoError::InvalidPayload(format!(
            "Import exceeds player cap ({MAX_TOURNAMENT_PLAYERS})"
        )));
    }
    let new_idx = players.len();
    players.push(Glicko2PlayerSpec {
        name: trimmed.to_string(),
        rating: 1500.0,
        rd: 350.0,
        volatility: 0.06,
        inactive: false,
    });
    Ok(new_idx)
}

fn resolve_player_token(token: &str, names: &[String]) -> Result<usize, MatchLogIoError> {
    let trimmed = token.trim().trim_matches('"');
    if trimmed.is_empty() {
        return Err(MatchLogIoError::InvalidPayload(
            "Empty competitor identifier in match log".into(),
        ));
    }
    if let Some(idx) = names.iter().position(|n| n.eq_ignore_ascii_case(trimmed)) {
        return Ok(idx);
    }
    if let Ok(idx) = trimmed.parse::<usize>() {
        return (idx < names.len()).then_some(idx).ok_or_else(|| {
            MatchLogIoError::InvalidPayload(format!(
                "Player index {idx} out of bounds for {} players",
                names.len()
            ))
        });
    }
    Err(MatchLogIoError::InvalidPayload(format!(
        "Unknown competitor '{trimmed}' in match log"
    )))
}

fn resolve_selector(sel: &PlayerSelector, names: &[String]) -> Result<usize, MatchLogIoError> {
    match sel {
        PlayerSelector::Index(idx) => (*idx < names.len()).then_some(*idx).ok_or_else(|| {
            MatchLogIoError::InvalidPayload(format!(
                "Player index {idx} out of bounds for {} players",
                names.len()
            ))
        }),
        PlayerSelector::Name(name) => resolve_player_token(name, names),
    }
}

fn validate_match_entry(
    player_a: usize,
    player_b: usize,
    score_a: f64,
    row_num: usize,
) -> Result<Glicko2MatchSpec, MatchLogIoError> {
    if player_a == player_b {
        return Err(MatchLogIoError::InvalidPayload(format!(
            "Row {row_num}: invalid self-match for player index {player_a}"
        )));
    }
    if !score_a.is_finite() || !(0.0..=1.0).contains(&score_a) {
        return Err(MatchLogIoError::InvalidPayload(format!(
            "Row {row_num}: score_a must be finite in [0.0, 1.0] (got {score_a})"
        )));
    }
    Ok(Glicko2MatchSpec {
        player_a,
        player_b,
        score_a,
    })
}

fn is_csv_header_line(cols: &[&str]) -> bool {
    let first = cols
        .first()
        .map(|s| s.trim().trim_matches('"'))
        .unwrap_or("");
    matches!(
        first.to_ascii_lowercase().as_str(),
        "period" | "round" | "player_a" | "white"
    )
}

fn parse_csv_row<'a>(
    cols: &[&'a str],
    line_num: usize,
    base_period: usize,
) -> Result<(usize, &'a str, &'a str, &'a str), MatchLogIoError> {
    match cols {
        [pa, pb, sc] => Ok((base_period + 1, *pa, *pb, *sc)),
        [per, pa, pb, sc, ..] => {
            let p = per.trim().parse::<usize>().map_err(|_| {
                MatchLogIoError::InvalidPayload(format!(
                    "Line {line_num}: invalid period '{}'",
                    per.trim()
                ))
            })?;
            if p == 0 {
                return Err(MatchLogIoError::InvalidPayload(format!(
                    "Line {line_num}: period number must be >= 1"
                )));
            }
            Ok((p, *pa, *pb, *sc))
        }
        _ => Err(MatchLogIoError::InvalidPayload(format!(
            "Line {line_num}: expected 3 or 4 CSV columns ([period,]player_a,player_b,score_a)"
        ))),
    }
}

/// Parses CSV match-log rows into grouped [`Glicko2PeriodSpec`] entries, auto-adding unseen players.
pub fn parse_glicko2_csv_periods(
    cleaned: &str,
    players: &mut Vec<Glicko2PlayerSpec>,
    base_period: usize,
) -> Result<(Vec<Glicko2PeriodSpec>, usize), MatchLogIoError> {
    let rows = BoundedDelimitedReader::new()
        .with_max_cols(16)
        .parse_rows(cleaned)
        .map_err(|e| MatchLogIoError::InvalidPayload(e.to_string()))?;
    let mut grouped: BTreeMap<usize, Vec<Glicko2MatchSpec>> = BTreeMap::new();
    let mut match_count = 0usize;
    for (row_idx, row) in rows.iter().enumerate() {
        let cols: Vec<&str> = row.fields.iter().map(String::as_str).collect();
        if row_idx == 0 && is_csv_header_line(&cols) {
            continue;
        }
        let line_num = row.line_number;
        let (period_key, pa_raw, pb_raw, score_raw) = parse_csv_row(&cols, line_num, base_period)?;
        let pa = resolve_or_add_csv_player(pa_raw, players)
            .map_err(|e| MatchLogIoError::InvalidPayload(format!("Line {line_num}: {e}")))?;
        let pb = resolve_or_add_csv_player(pb_raw, players)
            .map_err(|e| MatchLogIoError::InvalidPayload(format!("Line {line_num}: {e}")))?;
        let score_a = score_raw.trim().parse::<f64>().map_err(|_| {
            MatchLogIoError::InvalidPayload(format!(
                "Line {line_num}: malformed score '{}'",
                score_raw.trim()
            ))
        })?;
        grouped
            .entry(period_key)
            .or_default()
            .push(validate_match_entry(pa, pb, score_a, line_num)?);
        match_count += 1;
    }
    if match_count == 0 {
        return Err(MatchLogIoError::InvalidPayload(
            "CSV match log contained no match rows".into(),
        ));
    }
    let periods = grouped
        .into_values()
        .map(|matches| Glicko2PeriodSpec {
            matches,
            bye_player: None,
        })
        .collect();
    Ok((periods, match_count))
}

/// Parses a JSON array of match records against an existing roster of player `names`.
pub fn parse_glicko2_json_match_array(
    cleaned: &str,
    names: &[String],
    base_period: usize,
) -> Result<(Vec<Glicko2PeriodSpec>, usize), MatchLogIoError> {
    let records: Vec<JsonMatchRecord> = serde_json::from_str(cleaned).map_err(|e| {
        MatchLogIoError::InvalidPayload(format!("Invalid JSON match log array: {e}"))
    })?;
    if records.is_empty() {
        return Err(MatchLogIoError::InvalidPayload(
            "JSON match log array is empty".into(),
        ));
    }
    let mut grouped: BTreeMap<usize, Vec<Glicko2MatchSpec>> = BTreeMap::new();
    for (idx, rec) in records.iter().enumerate() {
        let period_key = rec.period.unwrap_or(base_period + 1);
        if period_key == 0 {
            return Err(MatchLogIoError::InvalidPayload(format!(
                "Entry {}: period must be >= 1",
                idx + 1
            )));
        }
        let pa = resolve_selector(&rec.player_a, names)
            .map_err(|e| MatchLogIoError::InvalidPayload(format!("Entry {}: {e}", idx + 1)))?;
        let pb = resolve_selector(&rec.player_b, names)
            .map_err(|e| MatchLogIoError::InvalidPayload(format!("Entry {}: {e}", idx + 1)))?;
        grouped
            .entry(period_key)
            .or_default()
            .push(validate_match_entry(pa, pb, rec.score_a, idx + 1)?);
    }
    let periods = grouped
        .into_values()
        .map(|matches| Glicko2PeriodSpec {
            matches,
            bye_player: None,
        })
        .collect();
    Ok((periods, records.len()))
}

/// Atomically imports a UTF-8 (or BOM-prefixed) CSV/JSON match log or JSON tournament config
/// into `base`, returning the updated validated [`Glicko2TournamentConfig`] and imported match count.
pub fn import_match_log_str(
    raw: &str,
    base: &Glicko2TournamentConfig,
) -> Result<(Glicko2TournamentConfig, usize), MatchLogIoError> {
    let cleaned = strip_utf8_bom(raw).trim();
    if cleaned.is_empty() {
        return Err(MatchLogIoError::InvalidPayload(
            "Imported tournament file is empty".into(),
        ));
    }
    if cleaned.starts_with('{') {
        let cfg: Glicko2TournamentConfig = serde_json::from_str(cleaned).map_err(|e| {
            MatchLogIoError::InvalidPayload(format!("Invalid tournament JSON config: {e}"))
        })?;
        cfg.validate()?;
        let count = cfg.periods.iter().map(|p| p.matches.len()).sum();
        return Ok((cfg, count));
    }

    let mut candidate = base.clone();
    let base_period = candidate.periods.len();
    let (new_periods, count) = if cleaned.starts_with('[') {
        let names: Vec<String> = candidate.players.iter().map(|p| p.name.clone()).collect();
        parse_glicko2_json_match_array(cleaned, &names, base_period)?
    } else {
        parse_glicko2_csv_periods(cleaned, &mut candidate.players, base_period)?
    };

    if candidate.periods.len() + new_periods.len() > MAX_TOURNAMENT_PERIODS {
        return Err(MatchLogIoError::InvalidPayload(format!(
            "Import exceeds period cap ({MAX_TOURNAMENT_PERIODS})"
        )));
    }
    candidate.periods.extend(new_periods);
    candidate.validate()?;
    Ok((candidate, count))
}

/// Standalone headless convenience wrapper importing a CSV match log or JSON tournament config
/// into a fresh default [`Glicko2TournamentConfig`].
pub fn parse_match_log_str(raw: &str) -> Result<(Glicko2TournamentConfig, usize), MatchLogIoError> {
    import_match_log_str(raw, &Glicko2TournamentConfig::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_csv_match_log_headlessly() {
        let csv = "period,player_a,player_b,score_a\n1,Alice,Bob,1.0\n1,Bob,Carol,0.5\n2,Alice,Carol,0.0\n";
        let (cfg, count) = parse_match_log_str(csv).expect("valid match log");
        assert_eq!(count, 3);
        assert_eq!(cfg.players.len(), 3);
        assert_eq!(cfg.periods.len(), 2);
    }
}
