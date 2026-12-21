//! Atomic UTF-8/BOM CSV & JSON import, URL share budget guards, and takeaway artifact exports
//! for [`super::MarkovSequenceWorkbenchTool`].
// [cite:clinical_trials_statistics]

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::state::dmatrix_to_rows;
use super::MarkovSequenceWorkbenchTool;
use crate::framework::{InteractiveTool, ToolStateBounds};
use crate::presets::{
    deserialize_preset_envelope_bounded, DtmcStateKind, MarkovWorkbenchMode,
    MarkovWorkbenchPresetConfig,
};
use crate::web_io::strip_utf8_bom;
use oxidizemath::pure_math::statistics::markov::io::{
    parse_hmm_observations_csv as core_parse_hmm_csv,
    parse_hmm_observations_json as core_parse_hmm_json,
    parse_numeric_matrix_csv as core_parse_matrix_csv,
};
use oxidizemath::pure_math::statistics::markov::{
    ContinuousMarkovChain, HiddenMarkovModel, MarkovChain, StateType,
};

fn parse_hmm_observations_csv(raw: &str, symbol_names: &[String]) -> Result<Vec<usize>, String> {
    core_parse_hmm_csv(raw, symbol_names).map_err(|e| e.to_string())
}

fn parse_numeric_matrix_csv(raw: &str) -> Result<Vec<Vec<f64>>, String> {
    core_parse_matrix_csv(raw).map_err(|e| e.to_string())
}

fn default_labels(prefix: &str, count: usize) -> Vec<String> {
    (0..count).map(|i| format!("{prefix} {i}")).collect()
}

impl MarkovSequenceWorkbenchTool {
    pub(crate) fn export_config(&self) -> MarkovWorkbenchPresetConfig {
        self.config.clone()
    }

    /// Estimates the compact JSON byte size used when encoding a URL share link.
    #[must_use]
    pub fn estimated_url_state_bytes(&self) -> usize {
        serde_json::to_value(self.export_config())
            .ok()
            .and_then(|v| {
                crate::presets::serialize_compact_preset_envelope(self.name(), self.domain(), v)
                    .ok()
            })
            .map_or(0, |s| s.len())
    }

    /// Returns a proactive warning banner when the active state exceeds the `4,096`-byte URL cap.
    #[must_use]
    pub fn url_share_warning(&self) -> Option<String> {
        let bytes = self.estimated_url_state_bytes();
        let cap = crate::url_state::MAX_DECODED_URL_STATE_BYTES;
        (bytes > cap).then(|| {
            format!(
                "URL share payload ({bytes} B) exceeds the {cap} B URL cap; Copy Share Link will be rejected. Local CSV/JSON takeaway exports remain available."
            )
        })
    }

    fn apply_imported_hmm_model(&mut self, hmm: HiddenMarkovModel<f64>) -> Result<String, String> {
        let mut candidate = self.export_config();
        let (n, m) = (hmm.num_states(), hmm.num_observations());
        candidate.mode = MarkovWorkbenchMode::Hmm;
        if candidate.hmm.state_names.len() != n {
            candidate.hmm.state_names = default_labels("State", n);
        }
        if candidate.hmm.symbol_names.len() != m {
            candidate.hmm.symbol_names = default_labels("Symbol", m);
        }
        candidate.hmm.initial = hmm.initial().iter().copied().collect();
        candidate.hmm.transitions = dmatrix_to_rows(hmm.transitions());
        candidate.hmm.emissions = dmatrix_to_rows(hmm.emissions());
        if candidate.hmm.observations.iter().any(|&o| o >= m) {
            candidate.hmm.observations = (0..m.clamp(1, 8)).collect();
        }
        self.apply_config(candidate)?;
        Ok(format!("{n}-state, {m}-symbol HMM model"))
    }

    fn apply_imported_ctmc_model(
        &mut self,
        ctmc: ContinuousMarkovChain<f64>,
    ) -> Result<String, String> {
        let mut candidate = self.export_config();
        let n = ctmc.num_states();
        candidate.mode = MarkovWorkbenchMode::Ctmc;
        if candidate.ctmc.state_names.len() != n {
            candidate.ctmc.state_names = default_labels("State", n);
        }
        candidate.ctmc.generator = dmatrix_to_rows(ctmc.generator());
        candidate.ctmc.source_state = candidate.ctmc.source_state.min(n - 1);
        candidate.ctmc.transient_states = (0..n)
            .filter(|&i| candidate.ctmc.generator[i].iter().any(|&v| v.abs() > 1e-9))
            .collect();
        if candidate.ctmc.transient_states.len() == n {
            candidate.ctmc.transient_states.clear();
        }
        self.apply_config(candidate)?;
        Ok(format!("{n}-state CTMC generator"))
    }

    fn apply_imported_dtmc_model(&mut self, dtmc: MarkovChain<f64>) -> Result<String, String> {
        let mut candidate = self.export_config();
        let n = dtmc.transition_matrix().nrows();
        candidate.mode = MarkovWorkbenchMode::AbsorbingDtmc;
        if candidate.dtmc.state_names.len() != n {
            candidate.dtmc.state_names = default_labels("State", n);
        }
        candidate.dtmc.transition_matrix = dmatrix_to_rows(dtmc.transition_matrix());
        candidate.dtmc.state_types = dtmc
            .state_types()
            .iter()
            .map(|t| match t {
                StateType::Transient => DtmcStateKind::Transient,
                StateType::Absorbing => DtmcStateKind::Absorbing,
            })
            .collect();
        let num_abs = dtmc.num_absorbing();
        if candidate.dtmc.absorbing_rewards.len() != num_abs {
            candidate.dtmc.absorbing_rewards = (0..num_abs)
                .map(|k| if k == 0 { 1.0 } else { 0.0 })
                .collect();
        }
        self.apply_config(candidate)?;
        Ok(format!("{n}-state Absorbing DTMC"))
    }

    fn import_json_object(&mut self, cleaned: &str) -> Result<String, String> {
        ToolStateBounds::DEFAULT
            .for_preset_envelope()
            .validate_json(cleaned)?;
        if cleaned.contains("\"metadata\"") && cleaned.contains("\"config\"") {
            let cfg: MarkovWorkbenchPresetConfig = deserialize_preset_envelope_bounded(
                cleaned,
                self.domain(),
                self.name(),
                ToolStateBounds::DEFAULT,
            )?;
            self.apply_config(cfg)?;
            return Ok("preset envelope".to_string());
        }
        if cleaned.contains("\"hmm\"") && cleaned.contains("\"ctmc\"") {
            let cfg: MarkovWorkbenchPresetConfig = serde_json::from_str(cleaned)
                .map_err(|e| format!("Invalid workbench JSON: {e}"))?;
            self.apply_config(cfg)?;
            return Ok("workbench configuration".to_string());
        }
        if cleaned.contains("\"emissions\"") {
            let hmm: HiddenMarkovModel<f64> =
                serde_json::from_str(cleaned).map_err(|e| format!("Invalid HMM JSON: {e}"))?;
            return self.apply_imported_hmm_model(hmm);
        }
        if cleaned.contains("\"generator\"") {
            let ctmc: ContinuousMarkovChain<f64> =
                serde_json::from_str(cleaned).map_err(|e| format!("Invalid CTMC JSON: {e}"))?;
            return self.apply_imported_ctmc_model(ctmc);
        }
        if cleaned.contains("\"transition_matrix\"") {
            let dtmc: MarkovChain<f64> =
                serde_json::from_str(cleaned).map_err(|e| format!("Invalid DTMC JSON: {e}"))?;
            return self.apply_imported_dtmc_model(dtmc);
        }
        Err("Unrecognized JSON object schema for Markov workbench".to_string())
    }

    fn import_json_observations(&mut self, cleaned: &str) -> Result<String, String> {
        ToolStateBounds::DEFAULT.validate_json(cleaned)?;
        let obs = core_parse_hmm_json(cleaned, &self.config.hmm.symbol_names)
            .map_err(|e| e.to_string())?;
        let mut candidate = self.export_config();
        candidate.mode = MarkovWorkbenchMode::Hmm;
        candidate.hmm.observations = obs;
        let count = candidate.hmm.observations.len();
        self.apply_config(candidate)?;
        Ok(format!("{count} JSON observation(s)"))
    }

    fn import_csv_by_mode(&mut self, cleaned: &str) -> Result<String, String> {
        let mut candidate = self.export_config();
        match candidate.mode {
            MarkovWorkbenchMode::Hmm => {
                let obs = parse_hmm_observations_csv(cleaned, &candidate.hmm.symbol_names)?;
                let count = obs.len();
                candidate.hmm.observations = obs;
                self.apply_config(candidate)?;
                Ok(format!("{count} CSV observation(s)"))
            }
            MarkovWorkbenchMode::Ctmc => {
                let rows = parse_numeric_matrix_csv(cleaned)?;
                let n = rows.len();
                if candidate.ctmc.state_names.len() != n {
                    candidate.ctmc.state_names = default_labels("State", n);
                }
                candidate.ctmc.generator = rows;
                candidate.ctmc.source_state = candidate.ctmc.source_state.min(n.saturating_sub(1));
                candidate.ctmc.transient_states = (0..n)
                    .filter(|&i| candidate.ctmc.generator[i].iter().any(|&v| v.abs() > 1e-9))
                    .collect();
                if candidate.ctmc.transient_states.len() == n {
                    candidate.ctmc.transient_states.clear();
                }
                self.apply_config(candidate)?;
                Ok(format!("{n}x{n} CSV CTMC generator"))
            }
            MarkovWorkbenchMode::AbsorbingDtmc => self.import_dtmc_csv_matrix(cleaned, candidate),
        }
    }

    fn import_dtmc_csv_matrix(
        &mut self,
        cleaned: &str,
        mut candidate: MarkovWorkbenchPresetConfig,
    ) -> Result<String, String> {
        let rows = parse_numeric_matrix_csv(cleaned)?;
        let n = rows.len();
        if candidate.dtmc.state_names.len() != n {
            candidate.dtmc.state_names = default_labels("State", n);
        }
        candidate.dtmc.state_types = rows
            .iter()
            .enumerate()
            .map(|(i, r)| {
                if r.get(i).is_some_and(|&diag| (diag - 1.0).abs() <= 1e-6) {
                    DtmcStateKind::Absorbing
                } else {
                    DtmcStateKind::Transient
                }
            })
            .collect();
        let num_abs = candidate
            .dtmc
            .state_types
            .iter()
            .filter(|&&k| k == DtmcStateKind::Absorbing)
            .count();
        if candidate.dtmc.absorbing_rewards.len() != num_abs {
            candidate.dtmc.absorbing_rewards = (0..num_abs)
                .map(|k| if k == 0 { 1.0 } else { 0.0 })
                .collect();
        }
        candidate.dtmc.transition_matrix = rows;
        self.apply_config(candidate)?;
        Ok(format!("{n}x{n} CSV DTMC transition matrix"))
    }

    /// Atomically imports a UTF-8 or UTF-8 BOM-prefixed `.csv` or `.json` file without mutating
    /// active state when validation or parsing fails.
    pub fn import_file_str(&mut self, raw: &str) -> Result<String, String> {
        let cleaned = strip_utf8_bom(raw).trim();
        if cleaned.is_empty() {
            return Err("Imported Markov file is empty".to_string());
        }
        if cleaned.starts_with('{') {
            return self.import_json_object(cleaned);
        }
        if cleaned.starts_with('[') {
            return self.import_json_observations(cleaned);
        }
        self.import_csv_by_mode(cleaned)
    }
}
