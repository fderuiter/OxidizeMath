#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::persistence_extras::{
    capture_framework_extras, restore_framework_extras, SerializedAtlasHost, SerializedChallengeHud,
};
use super::*;
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::value::RawValue;
use std::collections::HashMap;
use std::sync::Arc;

struct RawToolStates<'a> {
    saved: &'a HashMap<String, String>,
    active: Option<(&'a str, &'a str)>,
}

impl Serialize for RawToolStates<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let extra = usize::from(
            self.active
                .is_some_and(|(name, _)| !self.saved.contains_key(name)),
        );
        let mut map = serializer.serialize_map(Some(self.saved.len() + extra))?;
        for (key, val) in self.saved {
            if self.active.is_some_and(|(active_key, _)| active_key == key) {
                continue;
            }
            serialize_raw_or_str(&mut map, key, val)?;
        }
        if let Some((active_key, active_val)) = self.active {
            serialize_raw_or_str(&mut map, active_key, active_val)?;
        }
        map.end()
    }
}

fn serialize_raw_or_str<M: SerializeMap>(
    map: &mut M,
    key: &str,
    json_or_text: &str,
) -> Result<(), M::Error> {
    if let Ok(raw) = serde_json::from_str::<&RawValue>(json_or_text) {
        map.serialize_entry(key, raw)
    } else {
        map.serialize_entry(key, json_or_text)
    }
}

fn decode_bounded_tool_entry(raw: Box<RawValue>) -> Option<String> {
    let raw_text = raw.get();
    let max_quoted_len = MAX_TOOL_STATE_BYTES.saturating_mul(2).saturating_add(2);
    if raw_text.starts_with('"') {
        if raw_text.len() > max_quoted_len {
            return None;
        }
        if let Ok(unescaped) = serde_json::from_str::<String>(raw_text) {
            return ToolStateBounds::DEFAULT
                .validate_json(&unescaped)
                .is_ok()
                .then_some(unescaped);
        }
    }
    if ToolStateBounds::DEFAULT.validate_json(raw_text).is_err() {
        return None;
    }
    let boxed_str: Box<str> = raw.into();
    Some(String::from(boxed_str))
}

fn deserialize_tool_states<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<HashMap<String, String>, D::Error> {
    struct ToolStatesVisitor;

    impl<'de> serde::de::Visitor<'de> for ToolStatesVisitor {
        type Value = HashMap<String, String>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a bounded map of tool names to serialized JSON states")
        }

        fn visit_map<M: serde::de::MapAccess<'de>>(
            self,
            mut map: M,
        ) -> Result<Self::Value, M::Error> {
            use serde::de::Error;
            let cap = map.size_hint().unwrap_or(0).min(MAX_SESSION_TOOL_ENTRIES);
            let mut out = HashMap::with_capacity(cap);
            let mut entry_count = 0_usize;
            let mut total_bytes = 0_usize;

            while let Some((key, raw)) = map.next_entry::<String, Box<RawValue>>()? {
                entry_count = entry_count.saturating_add(1);
                if entry_count > MAX_SESSION_TOOL_ENTRIES {
                    return Err(M::Error::custom("tool_states entry count limit exceeded"));
                }
                if key.len() > MAX_TOOL_KEY_BYTES {
                    return Err(M::Error::custom("tool_states key length limit exceeded"));
                }
                total_bytes = total_bytes
                    .saturating_add(key.len())
                    .saturating_add(raw.get().len());
                if total_bytes > MAX_SESSION_STATE_BYTES {
                    return Err(M::Error::custom("tool_states session byte limit exceeded"));
                }
                if let Some(decoded) = decode_bounded_tool_entry(raw) {
                    out.insert(key, decoded);
                }
            }
            Ok(out)
        }
    }

    deserializer.deserialize_map(ToolStatesVisitor)
}

fn is_false(v: &bool) -> bool {
    !*v
}

#[derive(Serialize)]
struct FrameworkStateSerialize<'a> {
    selected_tool_index: Option<usize>,
    selected_tool_name: Option<&'a str>,
    show_theory_portal: bool,
    show_starter_gallery: bool,
    tool_states: RawToolStates<'a>,
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    plot_states: &'a plot_persistence::SavedPlotStatesMap,
    #[serde(skip_serializing_if = "Option::is_none")]
    active_challenge: Option<&'a str>,
    #[serde(skip_serializing_if = "is_false")]
    challenge_was_passed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    challenge_hud: Option<SerializedChallengeHud>,
    #[serde(skip_serializing_if = "Option::is_none")]
    atlas_host: Option<SerializedAtlasHost>,
}

#[derive(Deserialize)]
struct FrameworkStateDeserialize {
    selected_tool_index: Option<usize>,
    selected_tool_name: Option<String>,
    show_theory_portal: bool,
    #[serde(default)]
    show_starter_gallery: bool,
    #[serde(deserialize_with = "deserialize_tool_states")]
    tool_states: HashMap<String, String>,
    #[serde(
        default,
        deserialize_with = "plot_persistence::deserialize_plot_states"
    )]
    plot_states: plot_persistence::SavedPlotStatesMap,
    #[serde(default)]
    active_challenge: Option<String>,
    #[serde(default)]
    challenge_was_passed: bool,
    #[serde(default)]
    challenge_hud: Option<SerializedChallengeHud>,
    #[serde(default)]
    atlas_host: Option<SerializedAtlasHost>,
}

fn tool_json_eq(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    match (
        serde_json::from_str::<serde_json::Value>(a),
        serde_json::from_str::<serde_json::Value>(b),
    ) {
        (Ok(va), Ok(vb)) => va == vb,
        _ => false,
    }
}

/// Compares two serialized framework JSON payloads while ignoring transient overlay chrome
/// (`show_theory_portal` and `show_starter_gallery`).
pub fn framework_json_semantically_eq(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let ca = plot_workbench::export::strip_utf8_bom(a);
    let cb = plot_workbench::export::strip_utf8_bom(b);
    let (Ok(da), Ok(db)) = (
        serde_json::from_str::<FrameworkStateDeserialize>(ca),
        serde_json::from_str::<FrameworkStateDeserialize>(cb),
    ) else {
        return ca == cb;
    };
    da.selected_tool_index == db.selected_tool_index
        && da.selected_tool_name == db.selected_tool_name
        && da.plot_states == db.plot_states
        && da.active_challenge == db.active_challenge
        && da.challenge_was_passed == db.challenge_was_passed
        && da.challenge_hud == db.challenge_hud
        && da.atlas_host == db.atlas_host
        && da.tool_states.len() == db.tool_states.len()
        && da
            .tool_states
            .iter()
            .all(|(k, va)| db.tool_states.get(k).is_some_and(|vb| tool_json_eq(va, vb)))
}

fn with_isolated_plot_globals<R>(f: impl FnOnce() -> R) -> R {
    let prev = egui_plot::get_last_plot_shared_datasets();
    let prev_3d = plot_workbench::get_last_plot_datasets_3d();
    let prev_prims = plot_workbench::get_last_plot_primitives();
    egui_plot::clear_last_plot_datasets();
    plot_workbench::clear_last_plot_primitives();
    let out = f();
    egui_plot::clear_last_plot_datasets();
    if !prev.is_empty() {
        egui_plot::append_last_plot_shared_datasets(&prev);
    }
    if !prev_3d.is_empty() {
        plot_workbench::append_last_plot_datasets_3d(&prev_3d);
    }
    if !prev_prims.is_empty() {
        plot_workbench::append_last_plot_primitives(&prev_prims);
    }
    out
}

pub(super) fn capture_isolated_tool_datasets(
    tool: &dyn InteractiveTool,
) -> Vec<(String, egui_plot::SharedPoints)> {
    with_isolated_plot_globals(|| {
        tool.export_datasets()
            .into_iter()
            .map(|(name, pts)| (name, egui_plot::SharedPoints::from(pts)))
            .collect()
    })
}

pub(super) fn capture_isolated_tool_datasets_3d(
    tool: &dyn InteractiveTool,
) -> Vec<(String, Vec<[f64; 3]>)> {
    with_isolated_plot_globals(|| tool.export_datasets_3d())
}

impl SimulationFramework {
    #[doc(hidden)]
    pub fn bump_framework_revision(&mut self) {
        self.url_sync.rev_cache.framework_revision =
            self.url_sync.rev_cache.framework_revision.wrapping_add(1);
        self.url_sync.rev_cache.untracked_tool_revision = self
            .url_sync
            .rev_cache
            .untracked_tool_revision
            .wrapping_add(1);
        self.url_sync.rev_cache.untracked_url_digest.set(None);
        *self.url_sync.rev_cache.active_tool_json.borrow_mut() = None;
        self.url_sync.rev_cache.last_snapshot_rev = None;
        self.url_sync
            .rev_cache
            .last_snapshot_source_datasets
            .clear();
    }

    pub(super) fn serialized_active_tool(&self) -> Option<(&'static str, Arc<str>)> {
        let active_tool = self.active_tool.as_ref()?;
        let name = active_tool.name();
        let rev = active_tool.state_revision();
        if rev > 0 {
            if let Some((cached_name, cached_rev, cached_json)) =
                self.url_sync.rev_cache.active_tool_json.borrow().as_ref()
            {
                if *cached_name == name && *cached_rev == rev {
                    return Some((name, Arc::clone(cached_json)));
                }
            }
        }
        let state_str = active_tool.save_state()?;
        let arc_json: Arc<str> = Arc::from(state_str);
        if rev > 0 {
            *self.url_sync.rev_cache.active_tool_json.borrow_mut() =
                Some((name, rev, Arc::clone(&arc_json)));
        }
        Some((name, arc_json))
    }

    /// Serializes the framework state to JSON, embedding `saved_tool_states` as `RawValue` entries.
    pub fn save_state(&self) -> Option<String> {
        let active_entry = self.serialized_active_tool();
        let selected_tool_name = self
            .session
            .selected_tool_index
            .and_then(|idx| self.available_tools.get(idx).map(|meta| meta.id));

        let extras = capture_framework_extras(self);
        let state = FrameworkStateSerialize {
            selected_tool_index: self.session.selected_tool_index,
            selected_tool_name,
            show_theory_portal: self.show_theory_portal,
            show_starter_gallery: self.show_starter_gallery,
            tool_states: RawToolStates {
                saved: &self.persistence.saved_tool_states,
                active: active_entry
                    .as_ref()
                    .map(|(name, json)| (*name, json.as_ref())),
            },
            plot_states: &self.persistence.saved_plot_states,
            active_challenge: extras.active_challenge,
            challenge_was_passed: extras.challenge_was_passed,
            challenge_hud: extras.challenge_hud,
            atlas_host: extras.atlas_host,
        };
        serde_json::to_string(&state).ok()
    }

    /// Deserializes and restores the framework state from JSON.
    pub fn load_state(&mut self, state_str: &str) {
        let cleaned = plot_workbench::export::strip_utf8_bom(state_str);
        if ToolStateBounds::SESSION.validate_json(cleaned).is_err() {
            return;
        }
        let Ok(state) = serde_json::from_str::<FrameworkStateDeserialize>(cleaned) else {
            return;
        };
        let _ = state.show_starter_gallery;
        self.show_theory_portal = state.show_theory_portal;
        self.show_starter_gallery = false;
        self.persistence.saved_tool_states = state.tool_states;
        self.persistence.saved_plot_states = state.plot_states;
        crate::framework::plot_persistence::bump_plot_sync_generation(self);
        self.bump_framework_revision();

        let tool_idx = state
            .selected_tool_name
            .as_deref()
            .and_then(|name| {
                let trimmed = name.trim();
                self.available_tools.iter().position(|m| {
                    super::url_share::tool_matches_domain_query(&self.domain, m, trimmed, false)
                })
            })
            .or(state.selected_tool_index);

        let Some(idx) = tool_idx.filter(|&i| i < self.available_tools.len()) else {
            if tool_idx.is_none() {
                crate::framework::export_gif_job::cancel_active_gif_export(self, false);
                if let Some(mut old) = self.active_tool.take() {
                    old.set_suspended(true);
                }
                self.session.selected_tool_index = None;
            }
            return;
        };

        if self.session.selected_tool_index == Some(idx) && self.active_tool.is_some() {
            self.reload_existing_active_tool(idx);
        } else {
            self.select_tool(idx);
        }
        restore_framework_extras(
            self,
            state.active_challenge.as_deref(),
            state.challenge_was_passed,
            state.challenge_hud,
            state.atlas_host,
        );
    }

    fn reload_existing_active_tool(&mut self, idx: usize) {
        crate::framework::export_gif_job::cancel_active_gif_export(self, false);
        let meta = self.available_tools[idx];
        self.recovery.is_diverged = false;
        self.recovery.diagnostic_report = None;
        if let Some(tool) = &mut self.active_tool {
            tool.set_suspended(self.session.suspended);
            if let Some(saved) = super::url_share::lookup_saved_tool_state(
                &self.persistence.saved_tool_states,
                &self.domain,
                meta,
                tool.name(),
            ) {
                tool.load_state(saved);
            }
            if !tool.has_finite_parameters() {
                if let Some(ref base) = self.persistence.baseline_tool_state {
                    let _ = tool.try_load_recovery_state(base);
                }
                if !tool.has_finite_parameters() {
                    tool.set_suspended(true);
                    let mut fresh = (meta.build)();
                    fresh.set_suspended(self.session.suspended);
                    self.persistence.baseline_tool_state = fresh.save_state();
                    *tool = fresh;
                }
            }
            tool.set_suspended(self.session.suspended);
        }
        if let Some(tool) = self.active_tool.take() {
            self.record_tool_initial_snapshot(tool.as_ref(), self.recovery.step_counter);
            self.active_tool = Some(tool);
        }
    }

    fn record_tool_initial_snapshot(&mut self, tool: &dyn InteractiveTool, step_index: usize) {
        let recovery = tool.save_recovery_state();
        let rev = tool.state_revision();
        let refreshed = capture_isolated_tool_datasets(tool);
        let refreshed_3d = capture_isolated_tool_datasets_3d(tool);
        self.url_sync.sync_state.datasets_owner_tool = Some(tool.name());
        self.recovery.current_valid_plot_datasets = refreshed.clone();
        self.recovery.current_valid_plot_datasets_3d = refreshed_3d;
        self.url_sync.rev_cache.last_snapshot_rev = (rev > 0).then_some((tool.name(), rev));
        self.url_sync.rev_cache.last_snapshot_source_datasets = refreshed.clone();
        let mut snap = StateSnapshot {
            tool_state: recovery,
            plot_datasets: refreshed,
            step_index,
            timestamp: crate::web_io::PlatformInstant::now(),
        };
        snap.enforce_memory_budget();
        self.recovery.last_valid_snapshot = Some(snap);
    }

    /// Selects and activates a tool by index in `available_tools`.
    pub fn select_tool(&mut self, index: usize) {
        if index >= self.available_tools.len()
            || (self.session.selected_tool_index == Some(index) && self.active_tool.is_some())
        {
            return;
        }
        if let Some((old_name, old_json)) = self.serialized_active_tool() {
            self.persistence
                .saved_tool_states
                .insert(old_name.to_string(), old_json.to_string());
        }
        crate::framework::export_gif_job::cancel_active_gif_export(self, false);
        if let Some(mut old_tool) = self.active_tool.take() {
            old_tool.set_suspended(true);
            if !self.session.audio_controller.is_muted() {
                self.session.audio_controller.silence_on_pause();
            }
        }
        crate::framework::plot_persistence::bump_plot_sync_generation(self);
        self.bump_framework_revision();
        crate::framework::story_hud::clear_challenge_hud(self);
        self.session.atlas_host.reset_for_tool_switch();
        self.challenge.active_challenge = None;
        self.challenge.challenge_was_passed = false;
        self.session.selected_tool_index = Some(index);
        let meta = self.available_tools[index];
        let mut new_tool = (meta.build)();
        new_tool.set_suspended(self.session.suspended);
        let factory_baseline_state = new_tool.save_state();
        if let Some(state) = super::url_share::lookup_saved_tool_state(
            &self.persistence.saved_tool_states,
            &self.domain,
            meta,
            new_tool.name(),
        ) {
            new_tool.load_state(state);
            new_tool.set_suspended(self.session.suspended);
        }
        self.recovery.is_diverged = false;
        self.recovery.diagnostic_report = None;
        self.export.status_message = None;
        self.export.queue.status = None;
        self.recovery.step_counter = 0;
        self.persistence.baseline_tool_state = factory_baseline_state;
        self.record_tool_initial_snapshot(new_tool.as_ref(), 0);
        oxidizemath::scientific_metadata::citation_registry::CitationRegistry::register(
            new_tool.name().to_string(),
            new_tool.theory().theory_citation(),
        );
        self.session.atlas_host.activate_for_tool(new_tool.as_ref());
        self.active_tool = Some(new_tool);
        crate::framework::plot_persistence::promote_legacy_plot_keys_for_active_tool(self);
    }

    /// Selects and activates a tool by ID, display name, or tag in `available_tools` (case-insensitively).
    pub fn select_tool_by_name(&mut self, name: &str) -> bool {
        let name_trimmed = name.trim();
        if let Some(index) = self.available_tools.iter().position(|t| {
            super::url_share::tool_matches_domain_query(&self.domain, t, name_trimmed, true)
        }) {
            self.select_tool(index);
            true
        } else {
            false
        }
    }

    /// Returns the active tool's interactive canvas `Id` if applicable.
    pub fn focused_canvas_id(&self) -> Option<egui::Id> {
        self.active_tool
            .as_ref()
            .and_then(|t| t.focused_canvas_id())
    }
}
