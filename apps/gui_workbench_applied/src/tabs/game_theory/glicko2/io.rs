//! Non-blocking local CSV/JSON match-log import and standings/pairings export for [`super::Glicko2TournamentTool`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

pub(crate) use super::state::TournamentIoState;
use super::Glicko2TournamentTool;
use crate::framework::InteractiveTool;
use crate::framework::InteractiveToolExt;
use crate::presets::{
    Glicko2MatchPreset, Glicko2PairingMode as GuiPairingMode, Glicko2PeriodPreset,
    Glicko2PlayerPreset, Glicko2TournamentPresetConfig,
};
use crate::web_io::strip_utf8_bom;
use oxidizemath::economics::game_theory::glicko2_io::{
    self, Glicko2MatchSpec, Glicko2PairingMode as DomainPairingMode, Glicko2PeriodSpec,
    Glicko2PlayerSpec, Glicko2TournamentConfig,
};
use oxidizemath::pure_math::statistics::glicko2::head_to_head_win_probability;

fn to_domain_config(cfg: &Glicko2TournamentPresetConfig) -> Glicko2TournamentConfig {
    let pairing_mode = match cfg.pairing_mode {
        GuiPairingMode::Swiss => DomainPairingMode::Swiss,
        GuiPairingMode::RoundRobin => DomainPairingMode::RoundRobin,
    };
    let players = cfg
        .players
        .iter()
        .map(|p| Glicko2PlayerSpec {
            name: p.name.clone(),
            rating: p.rating,
            rd: p.rd,
            volatility: p.volatility,
            inactive: p.inactive,
        })
        .collect();
    let periods = cfg
        .periods
        .iter()
        .map(|per| Glicko2PeriodSpec {
            matches: per
                .matches
                .iter()
                .map(|m| Glicko2MatchSpec {
                    player_a: m.player_a,
                    player_b: m.player_b,
                    score_a: m.score_a,
                })
                .collect(),
            bye_player: per.bye_player,
        })
        .collect();
    Glicko2TournamentConfig {
        tau: cfg.tau,
        draw_probability: cfg.draw_probability,
        pairing_mode,
        target_rounds: cfg.target_rounds,
        rng_seed: cfg.rng_seed,
        players,
        periods,
    }
}

fn from_domain_config(cfg: Glicko2TournamentConfig) -> Glicko2TournamentPresetConfig {
    let pairing_mode = match cfg.pairing_mode {
        DomainPairingMode::Swiss => GuiPairingMode::Swiss,
        DomainPairingMode::RoundRobin => GuiPairingMode::RoundRobin,
    };
    let players = cfg
        .players
        .into_iter()
        .map(|p| Glicko2PlayerPreset {
            name: p.name,
            rating: p.rating,
            rd: p.rd,
            volatility: p.volatility,
            inactive: p.inactive,
        })
        .collect();
    let periods = cfg
        .periods
        .into_iter()
        .map(|per| Glicko2PeriodPreset {
            matches: per
                .matches
                .into_iter()
                .map(|m| Glicko2MatchPreset {
                    player_a: m.player_a,
                    player_b: m.player_b,
                    score_a: m.score_a,
                })
                .collect(),
            bye_player: per.bye_player,
        })
        .collect();
    Glicko2TournamentPresetConfig {
        tau: cfg.tau,
        draw_probability: cfg.draw_probability,
        pairing_mode,
        target_rounds: cfg.target_rounds,
        rng_seed: cfg.rng_seed,
        players,
        periods,
    }
}

impl Glicko2TournamentTool {
    pub(crate) fn export_config(&self) -> Glicko2TournamentPresetConfig {
        let players = self
            .competitors
            .iter()
            .map(|c| Glicko2PlayerPreset {
                name: c.name.clone(),
                rating: c.initial.rating.value(),
                rd: c.initial.rating_deviation.value(),
                volatility: c.initial.volatility.value(),
                inactive: c.inactive,
            })
            .collect();
        Glicko2TournamentPresetConfig {
            tau: self.tau,
            draw_probability: self.draw_probability,
            pairing_mode: self.pairing_mode,
            target_rounds: self.target_rounds,
            rng_seed: self.rng_seed,
            players,
            periods: self.completed_periods.clone(),
        }
    }

    #[must_use]
    /// `estimated_url_state_bytes` (a method).
    pub fn estimated_url_state_bytes(&self) -> usize {
        serde_json::to_value(self.export_config())
            .ok()
            .and_then(|v| {
                crate::presets::serialize_compact_preset_envelope(self.name(), self.domain(), v)
                    .ok()
            })
            .map_or(0, |s| s.len())
    }

    #[must_use]
    /// `url_share_warning` (a method).
    pub fn url_share_warning(&self) -> Option<String> {
        let (bytes, cap) = (
            self.estimated_url_state_bytes(),
            crate::url_state::MAX_DECODED_URL_STATE_BYTES,
        );
        (bytes > cap).then(|| {
            format!(
                "URL share payload ({bytes} B) exceeds the {cap} B URL cap; Copy Share Link will be rejected. Local CSV/JSON and Preset JSON exports remain available."
            )
        })
    }

    /// Atomically imports a UTF-8 (or BOM-prefixed) CSV/JSON match log or JSON tournament preset.
    pub fn import_match_log_str(&mut self, raw: &str) -> Result<usize, String> {
        let cleaned = strip_utf8_bom(raw).trim();
        if cleaned.is_empty() {
            return Err("Imported tournament file is empty".to_string());
        }
        if cleaned.starts_with('{')
            && cleaned.contains("\"metadata\"")
            && cleaned.contains("\"config\"")
        {
            self.import_preset_json(cleaned)?;
            return Ok(self.completed_periods.iter().map(|p| p.matches.len()).sum());
        }

        let domain_cfg = to_domain_config(&self.export_config());
        let (updated_cfg, count) =
            glicko2_io::import_match_log_str(cleaned, &domain_cfg).map_err(|e| e.to_string())?;
        let candidate = from_domain_config(updated_cfg);
        candidate.validate()?;
        self.apply_config(candidate)?;
        Ok(count)
    }

    /// Formats ranked standings, 95% confidence bounds, volatility, and sequential drift as CSV.
    #[must_use]
    pub fn format_standings_csv(&self) -> String {
        let mut out = String::from(
            "rank,name,rating,rd,ci95_low,ci95_high,volatility,points,wins,draws,losses,byes,inactive,sequential_rating,sequential_drift\n",
        );
        for (rank_zero, idx) in self.standings_order().into_iter().enumerate() {
            let c = &self.competitors[idx];
            let (r, rd, seq_r) = (
                c.current.rating.value(),
                c.current.rating_deviation.value(),
                c.sequential.rating.value(),
            );
            out.push_str(&format!(
                "{},{},{r:.2},{rd:.2},{:.2},{:.2},{:.5},{:.1},{},{},{},{},{},{seq_r:.2},{:+.2}\n",
                rank_zero + 1,
                oxidizemath::export::escape_csv_field(&c.name),
                r - 2.0 * rd,
                r + 2.0 * rd,
                c.current.volatility.value(),
                c.points,
                c.wins,
                c.draws,
                c.losses,
                c.byes,
                c.inactive,
                seq_r - r
            ));
        }
        out
    }

    /// Formats ranked standings as pretty-printed JSON.
    pub fn format_standings_json(&self) -> Result<String, String> {
        let rows: Vec<serde_json::Value> = self
            .standings_order()
            .into_iter()
            .enumerate()
            .map(|(rank_zero, idx)| {
                let c = &self.competitors[idx];
                let (r, rd, seq_r) = (
                    c.current.rating.value(),
                    c.current.rating_deviation.value(),
                    c.sequential.rating.value(),
                );
                serde_json::json!({
                    "rank": rank_zero + 1,
                    "name": c.name,
                    "rating": r,
                    "rd": rd,
                    "ci95_low": r - 2.0 * rd,
                    "ci95_high": r + 2.0 * rd,
                    "volatility": c.current.volatility.value(),
                    "points": c.points,
                    "wins": c.wins,
                    "draws": c.draws,
                    "losses": c.losses,
                    "byes": c.byes,
                    "inactive": c.inactive,
                    "sequential_rating": seq_r,
                    "sequential_drift": seq_r - r,
                })
            })
            .collect();
        serde_json::to_string_pretty(&rows).map_err(|e| e.to_string())
    }

    /// Formats upcoming round pairings, win probabilities, and bye assignment as CSV.
    #[must_use]
    pub fn format_pairings_csv(&self) -> String {
        let (next_period, mode) = (self.completed_periods.len() + 1, self.pairing_mode.label());
        let mut out = String::from(
            "next_period,pairing_mode,board,player_a,rating_a,player_b,rating_b,expected_score_a,manual_score_a\n",
        );
        for (b_idx, row) in self.next_pairings.iter().enumerate() {
            let (ca, cb) = (
                &self.competitors[row.pairing.player_a],
                &self.competitors[row.pairing.player_b],
            );
            let win_prob = head_to_head_win_probability(&ca.current, &cb.current);
            out.push_str(&format!(
                "{next_period},{mode},{},{},{:.2},{},{:.2},{win_prob:.4},{:.1}\n",
                b_idx + 1,
                oxidizemath::export::escape_csv_field(&ca.name),
                ca.current.rating.value(),
                oxidizemath::export::escape_csv_field(&cb.name),
                cb.current.rating.value(),
                row.manual_score_a
            ));
        }
        if let Some(bye_idx) = self.next_bye_player {
            let cb = &self.competitors[bye_idx];
            out.push_str(&format!(
                "{next_period},{mode},0,{},{:.2},BYE,0.00,1.0000,1.0\n",
                oxidizemath::export::escape_csv_field(&cb.name),
                cb.current.rating.value()
            ));
        }
        out
    }

    /// Formats upcoming round pairings as pretty-printed JSON.
    pub fn format_pairings_json(&self) -> Result<String, String> {
        let (next_period, mode) = (self.completed_periods.len() + 1, self.pairing_mode.label());
        let rows: Vec<serde_json::Value> = self
            .next_pairings
            .iter()
            .enumerate()
            .map(|(b_idx, row)| {
                let (ca, cb) = (
                    &self.competitors[row.pairing.player_a],
                    &self.competitors[row.pairing.player_b],
                );
                serde_json::json!({
                    "next_period": next_period,
                    "pairing_mode": mode,
                    "board": b_idx + 1,
                    "player_a": ca.name,
                    "rating_a": ca.current.rating.value(),
                    "player_b": cb.name,
                    "rating_b": cb.current.rating.value(),
                    "expected_score_a": head_to_head_win_probability(&ca.current, &cb.current),
                    "manual_score_a": row.manual_score_a,
                })
            })
            .collect();
        serde_json::to_string_pretty(&rows).map_err(|e| e.to_string())
    }
}
