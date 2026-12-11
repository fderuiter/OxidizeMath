#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::*;
use crate::accessibility::AccessibleHoverText;
use crate::presets::{deserialize_preset_envelope_bounded, serialize_compact_preset_envelope};
use serde::{Deserialize, Serialize};

#[allow(missing_docs)]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum TraceabilityScanState {
    #[default]
    Idle,
    Scanning,
    Ready,
    Failed(String),
}

#[allow(missing_docs)]
impl TraceabilityScanState {
    pub fn is_scanning(&self) -> bool {
        matches!(self, Self::Scanning)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn is_failed(&self) -> bool {
        matches!(self, Self::Failed(_))
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn error(&self) -> Option<&str> {
        match self {
            Self::Failed(err) => Some(err.as_str()),
            _ => None,
        }
    }
}

impl std::fmt::Display for TraceabilityScanState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Idle => write!(f, "Idle"),
            Self::Scanning => write!(f, "Scanning"),
            Self::Ready => write!(f, "Ready"),
            Self::Failed(err) => write!(f, "Failed: {}", err),
        }
    }
}

#[doc(hidden)]
#[derive(Serialize, Deserialize)]
pub struct TraceabilityState {
    pub repo_path: Option<String>,
}

/// Validated `PresetWrapper` payload for `TraceabilityTab` URL share state.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct TraceabilityPresetConfig {
    /// Optional validated workspace-relative repository directory.
    pub repo_path: Option<String>,
}

impl TraceabilityTab {
    /// Domain identifier used in `PresetWrapper` envelopes for `TraceabilityTab`.
    #[must_use]
    pub fn domain(&self) -> &'static str {
        "traceability"
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn portable_share_repo_path(raw: &str) -> Option<String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || scanner::has_traversal_sequence(trimmed) {
            return None;
        }
        let ws_root = scanner::canonical_workspace_root()?;
        let candidate = std::path::Path::new(trimmed);
        let resolved = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            scanner::join_relative_segments(&ws_root, trimmed)
        };
        let canonical = resolved.canonicalize().ok()?;
        let rel = canonical.strip_prefix(&ws_root).ok()?;
        let norm = oxidize_traceability::path_utils::normalize_path(rel);
        let clean = norm.trim_matches('/');
        (!clean.is_empty()).then(|| clean.to_string())
    }

    #[cfg(target_arch = "wasm32")]
    fn portable_share_repo_path(_raw: &str) -> Option<String> {
        None
    }

    /// Exports current `TraceabilityTab` configuration as compact `PresetWrapper` JSON.
    pub fn to_compact_url_json(&self) -> Result<String, crate::GuiError> {
        let shareable_repo_path = if self.user_picked_repo {
            None
        } else {
            self.repo_path
                .as_deref()
                .and_then(Self::portable_share_repo_path)
        };
        serialize_compact_preset_envelope(
            "Traceability Portal",
            self.domain(),
            TraceabilityPresetConfig {
                repo_path: shareable_repo_path,
            },
        )
    }

    /// Validates and applies a `PresetWrapper` JSON payload to `TraceabilityTab`.
    #[allow(clippy::wrong_self_convention)]
    pub fn from_json_str(&mut self, json_str: &str) -> Result<(), crate::GuiError> {
        self.from_json_str_with_max_bytes(json_str, crate::url_state::MAX_DECODED_URL_STATE_BYTES)
    }

    /// Validates and applies a `PresetWrapper` JSON payload using an explicit byte ceiling.
    #[allow(clippy::wrong_self_convention)]
    pub fn from_json_str_with_max_bytes(
        &mut self,
        json_str: &str,
        max_bytes: usize,
    ) -> Result<(), crate::GuiError> {
        let bounds = crate::framework::ToolStateBounds::new(
            max_bytes,
            crate::framework::MAX_JSON_NESTING_DEPTH,
            crate::framework::MAX_JSON_ARRAY_LEN,
        );
        let config: TraceabilityPresetConfig =
            deserialize_preset_envelope_bounded(json_str, self.domain(), self.name(), bounds)?;
        let validated = match config.repo_path {
            None => None,
            Some(ref raw) => {
                if scanner::has_traversal_sequence(raw) || raw.trim().is_empty() {
                    return Err(crate::GuiError::from(
                        "Invalid repository path in shared Traceability URL".to_string(),
                    ));
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let Some(clean) = scanner::validate_session_repo_path(raw) else {
                        return Err(crate::GuiError::from(
                            "Shared Traceability repository path is outside the active workspace"
                                .to_string(),
                        ));
                    };
                    Some(clean)
                }
                #[cfg(target_arch = "wasm32")]
                {
                    None
                }
            }
        };
        self.user_picked_repo = false;
        if self.repo_path != validated {
            self.repo_path = validated;
            if self.has_initial_scan {
                self.refresh();
            }
        }
        Ok(())
    }

    /// Builds a shareable web URL for the `TraceabilityTab` view.
    pub fn encode_share_url(&self) -> Result<String, crate::GuiError> {
        let json = self.to_compact_url_json()?;
        let frag = crate::url_state::encode_share_fragment(self.url_slug(), None, Some(&json))?;
        Ok(crate::url_state::build_share_url_from_fragment(&frag))
    }

    pub(super) fn render_share_link_button(&mut self, ui: &mut egui::Ui) {
        let status_id = egui::Id::new("traceability_share_clipboard_status");
        let toast_id = egui::Id::new("traceability_share_toast");
        if let Some((is_err, msg)) = ui
            .ctx()
            .data_mut(|d| d.remove_temp::<(bool, String)>(status_id))
        {
            ui.ctx()
                .data_mut(|d| d.insert_temp(toast_id, (is_err, msg)));
        }
        if ui
            .button("🔗 Copy Share Link")
            .accessible_hover_text("Copy a shareable link to the Traceability Portal")
            .clicked()
        {
            match self.encode_share_url() {
                Ok(url) => {
                    let ctx_cb = ui.ctx().clone();
                    crate::url_state::copy_share_url_to_clipboard(ui.ctx(), url, move |res| {
                        let entry = match res {
                            Ok(()) => (
                                false,
                                "Copied shareable simulation link to clipboard".to_string(),
                            ),
                            Err(err) => (true, err),
                        };
                        ctx_cb.data_mut(|d| d.insert_temp(status_id, entry));
                    });
                }
                Err(err) => {
                    ui.ctx().data_mut(|d| d.insert_temp(toast_id, (true, err)));
                }
            }
        }
        if let Some((is_err, msg)) = ui
            .ctx()
            .data_mut(|d| d.get_temp::<(bool, String)>(toast_id))
        {
            if !msg.is_empty() {
                let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
                let color = if is_err {
                    palette.error
                } else {
                    palette.success
                };
                let prefix = if is_err { "⚠️" } else { "✓" };
                ui.colored_label(color, format!("{prefix} {msg}"));
            }
        }
    }
}
