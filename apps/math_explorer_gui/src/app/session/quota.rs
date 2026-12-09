//! Quota-resilient `WorkspaceEnvelope` persistence with progressive undo/redo stack halving.

#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use super::types::WorkspaceEnvelope;
use super::WorkspaceSessionManager;
use crate::app::AppState;
use crate::framework::MAX_SESSION_STATE_BYTES;

/// Result of bounded `WorkspaceEnvelope` serialization within `MAX_SESSION_STATE_BYTES`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BoundedEnvelopeJson {
    /// Serialized JSON string guaranteed to fit within `MAX_SESSION_STATE_BYTES`.
    pub(crate) json: String,
    /// Number of newest undo entries retained.
    pub(crate) kept_undo: usize,
    /// Number of newest redo entries retained.
    pub(crate) kept_redo: usize,
}

fn serialize_trimmed_envelope(
    app_state: &AppState,
    undo_stack: &[AppState],
    redo_stack: &[AppState],
    keep_lens: (usize, usize),
    storage_revision: Option<u64>,
    pretty: bool,
) -> Result<String, String> {
    let u_keep = keep_lens.0.min(undo_stack.len());
    let r_keep = keep_lens.1.min(redo_stack.len());
    let u_start = undo_stack.len().saturating_sub(u_keep);
    let r_start = redo_stack.len().saturating_sub(r_keep);
    let envelope = WorkspaceEnvelope {
        schema_version: "1.0".to_string(),
        app_version: env!("CARGO_PKG_VERSION").to_string(),
        timestamp: chrono::Utc::now().to_rfc3339(),
        app_state: app_state.clone(),
        history_undo_stack: undo_stack[u_start..].to_vec(),
        history_redo_stack: redo_stack[r_start..].to_vec(),
        callout_manager: None,
        storage_revision,
    };
    let res = if pretty {
        serde_json::to_string_pretty(&envelope)
    } else {
        serde_json::to_string(&envelope)
    };
    res.map_err(|e| format!("Failed to serialize workspace envelope: {e}"))
}

/// Builds a compact `WorkspaceEnvelope` JSON string containing `app_state` and the most recent
/// `undo_len` / `redo_len` entries from `undo_stack` and `redo_stack`.
pub(crate) fn serialize_trimmed_compact_envelope(
    app_state: &AppState,
    undo_stack: &[AppState],
    redo_stack: &[AppState],
    undo_len: usize,
    redo_len: usize,
    storage_revision: Option<u64>,
) -> String {
    serialize_trimmed_envelope(
        app_state,
        undo_stack,
        redo_stack,
        (undo_len, redo_len),
        storage_revision,
        false,
    )
    .unwrap_or_default()
}

/// Serializes a `WorkspaceEnvelope` within `MAX_SESSION_STATE_BYTES`, halving oldest undo/redo
/// entries down to `(0, 0)` before returning an error if zero-history state still exceeds 8 MiB.
pub(crate) fn serialize_bounded_envelope(
    app_state: &AppState,
    undo_stack: &[AppState],
    redo_stack: &[AppState],
    storage_revision: Option<u64>,
    pretty: bool,
) -> Result<BoundedEnvelopeJson, String> {
    let mut undo_len = undo_stack.len();
    let mut redo_len = redo_stack.len();

    loop {
        let json = serialize_trimmed_envelope(
            app_state,
            undo_stack,
            redo_stack,
            (undo_len, redo_len),
            storage_revision,
            pretty,
        )?;
        if json.len() <= MAX_SESSION_STATE_BYTES {
            return Ok(BoundedEnvelopeJson {
                json,
                kept_undo: undo_len,
                kept_redo: redo_len,
            });
        }
        if undo_len == 0 && redo_len == 0 {
            if pretty {
                let compact = serialize_trimmed_envelope(
                    app_state,
                    undo_stack,
                    redo_stack,
                    (0, 0),
                    storage_revision,
                    false,
                )?;
                if compact.len() <= MAX_SESSION_STATE_BYTES {
                    return Ok(BoundedEnvelopeJson {
                        json: compact,
                        kept_undo: 0,
                        kept_redo: 0,
                    });
                }
            }
            return Err(format!(
                "Workspace session state ({} bytes) exceeds the {} MiB session limit even without undo history.",
                json.len(),
                MAX_SESSION_STATE_BYTES / (1024 * 1024)
            ));
        }
        undo_len /= 2;
        redo_len /= 2;
    }
}

/// Emits a non-silent telemetry warning and sets an inline session error toast.
pub(crate) fn emit_session_size_warning(
    session_manager: &mut WorkspaceSessionManager,
    reason: &str,
) {
    session_manager.set_toast(reason, true);
    crate::telemetry::emit_telemetry(
        "WorkspaceSessionManager",
        federated_registry::Severity::Warning,
        reason.to_string(),
        std::collections::HashMap::new(),
    );
}

/// Serializes a bounded `WorkspaceEnvelope` JSON string for `WorkspaceSessionManager`, emitting a
/// warning telemetry event and returning an empty string when even zero-history state exceeds 8 MiB.
pub(crate) fn create_bounded_envelope_json(
    session_manager: &WorkspaceSessionManager,
    app_state: &AppState,
    pretty: bool,
) -> String {
    let rev = Some(crate::url_state::current_self_sync_revision());
    match serialize_bounded_envelope(
        app_state,
        &session_manager.undo_stack,
        &session_manager.redo_stack,
        rev,
        pretty,
    ) {
        Ok(bounded) => bounded.json,
        Err(err) => {
            crate::telemetry::emit_telemetry(
                "WorkspaceSessionManager",
                federated_registry::Severity::Warning,
                err,
                std::collections::HashMap::new(),
            );
            String::new()
        }
    }
}

/// Returns `true` (after emitting a warning toast and telemetry event) when `envelope_json` is
/// empty or exceeds `MAX_SESSION_STATE_BYTES` and must not be written to disk.
pub(crate) fn reject_unbounded_export(
    session_manager: &mut WorkspaceSessionManager,
    envelope_json: &str,
    action: &str,
) -> bool {
    if envelope_json.is_empty() || envelope_json.len() > MAX_SESSION_STATE_BYTES {
        let msg = format!(
            "Cannot {action} workspace: session state exceeds the {} MiB session limit.",
            MAX_SESSION_STATE_BYTES / (1024 * 1024)
        );
        emit_session_size_warning(session_manager, &msg);
        return true;
    }
    false
}

/// Persists a compact `WorkspaceEnvelope` via `write_fn`, first trimming history to stay within
/// `MAX_SESSION_STATE_BYTES` and then halving undo/redo stacks on storage quota failure down to
/// `(0, 0)` so `AppState` survives.
///
/// Returns `Some((kept_undo, kept_redo))` when a write succeeds, or `None` if even the empty-stack
/// envelope exceeds `MAX_SESSION_STATE_BYTES` or cannot be stored.
pub(crate) fn persist_envelope_with_quota_retry(
    app_state: &AppState,
    undo_stack: &[AppState],
    redo_stack: &[AppState],
    storage_revision: Option<u64>,
    mut write_fn: impl FnMut(&str) -> bool,
) -> Option<(usize, usize)> {
    let initial =
        serialize_bounded_envelope(app_state, undo_stack, redo_stack, storage_revision, false)
            .ok()?;
    let mut undo_len = initial.kept_undo;
    let mut redo_len = initial.kept_redo;
    let mut json = initial.json;

    loop {
        if !json.is_empty() && json.len() <= MAX_SESSION_STATE_BYTES && write_fn(&json) {
            return Some((undo_len, redo_len));
        }
        if undo_len == 0 && redo_len == 0 {
            return None;
        }
        undo_len /= 2;
        redo_len /= 2;
        json = serialize_trimmed_compact_envelope(
            app_state,
            undo_stack,
            redo_stack,
            undo_len,
            redo_len,
            storage_revision,
        );
    }
}

/// Persists a bounded `WorkspaceEnvelope` via `write_fn` and surfaces a telemetry warning plus
/// session toast when even zero-history `AppState` exceeds `MAX_SESSION_STATE_BYTES` or quota.
pub(crate) fn persist_envelope_with_warning(
    app_state: &AppState,
    session_manager: &mut WorkspaceSessionManager,
    storage_revision: Option<u64>,
    mut write_fn: impl FnMut(&str) -> bool,
) -> Option<(usize, usize)> {
    let mut attempted_write = false;
    let saved = persist_envelope_with_quota_retry(
        app_state,
        &session_manager.undo_stack,
        &session_manager.redo_stack,
        storage_revision,
        |json| {
            attempted_write = true;
            write_fn(json)
        },
    );
    if saved.is_none() {
        let msg = if !attempted_write {
            format!(
                "Auto-save skipped: workspace state exceeds the {} MiB session limit even without undo history.",
                MAX_SESSION_STATE_BYTES / (1024 * 1024)
            )
        } else {
            "Auto-save skipped: storage quota rejected workspace state even without undo history."
                .to_string()
        };
        emit_session_size_warning(session_manager, &msg);
    }
    saved
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::ThemeMode;

    fn make_history_stack(prefix: &str, count: usize, fill: &str) -> Vec<AppState> {
        (0..count)
            .map(|i| {
                let mut s = AppState::default();
                s.tab_states.insert(
                    format!("{prefix}_{i}"),
                    format!("{{\"payload\":\"{fill}\"}}").into(),
                );
                s
            })
            .collect()
    }

    #[test]
    fn test_quota_retry_halves_undo_redo_stacks_and_preserves_app_state() {
        let mut current = AppState {
            selected_tab: 3,
            selected_tab_name: Some("ODE Solvers".to_string()),
            theme: ThemeMode::HighContrast,
            ..Default::default()
        };
        current
            .tab_states
            .insert("ode".to_string(), "{\"step\":0.01}".to_string().into());

        let undo_stack = make_history_stack("undo", 80, &"x".repeat(256));
        let redo_stack = make_history_stack("redo", 21, &"y".repeat(256));

        // Full 101-snapshot envelope exceeds our simulated 4 KiB quota.
        let full_json = serialize_trimmed_compact_envelope(
            &current,
            &undo_stack,
            &redo_stack,
            undo_stack.len(),
            redo_stack.len(),
            Some(7),
        );
        assert!(full_json.len() > 4096);

        let mut stored_json = String::new();
        let mut attempts = 0usize;
        let kept = persist_envelope_with_quota_retry(
            &current,
            &undo_stack,
            &redo_stack,
            Some(7),
            |candidate| {
                attempts += 1;
                if candidate.len() <= 4096 {
                    stored_json = candidate.to_string();
                    true
                } else {
                    false
                }
            },
        )
        .expect("quota retry should succeed after trimming undo/redo history");

        assert!(attempts > 1, "expected multiple halving attempts");
        assert!(kept.0 < undo_stack.len());
        let parsed: WorkspaceEnvelope =
            serde_json::from_str(&stored_json).expect("stored JSON must remain a valid envelope");
        assert_eq!(parsed.app_state.selected_tab, 3);
        assert_eq!(parsed.app_state.theme, ThemeMode::HighContrast);
        assert_eq!(
            parsed.app_state.tab_states.get("ode").map(|s| s.as_str()),
            Some("{\"step\":0.01}")
        );
        assert_eq!(parsed.history_undo_stack.len(), kept.0);
        assert_eq!(parsed.history_redo_stack.len(), kept.1);
        assert_eq!(parsed.storage_revision, Some(7));
    }

    #[test]
    fn test_bounded_envelope_trims_history_under_8mib_and_roundtrips() {
        let mut current = AppState {
            selected_tab: 2,
            selected_tab_name: Some("Chaos Theory".to_string()),
            theme: ThemeMode::Light,
            ..Default::default()
        };
        current
            .tab_states
            .insert("chaos".to_string(), r#"{"rho":28.0}"#.into());

        let chunk = "a".repeat(900 * 1024);
        let mgr = WorkspaceSessionManager {
            undo_stack: make_history_stack("undo", 12, &chunk),
            redo_stack: make_history_stack("redo", 2, &chunk),
            ..Default::default()
        };

        let exported = mgr.create_envelope(current.clone());
        assert!(!exported.is_empty() && exported.len() <= MAX_SESSION_STATE_BYTES);
        let mut parser = WorkspaceSessionManager::default();
        let restored = parser.parse_envelope(&exported).unwrap();
        assert_eq!(restored.selected_tab, 2);
        assert!(parser.undo_stack.len() < mgr.undo_stack.len());
        assert!(parser
            .undo_stack
            .last()
            .unwrap()
            .tab_states
            .contains_key("undo_11"));

        let mut stored = String::new();
        let kept = persist_envelope_with_quota_retry(
            &current,
            &mgr.undo_stack,
            &mgr.redo_stack,
            Some(11),
            |candidate| {
                assert!(candidate.len() <= MAX_SESSION_STATE_BYTES);
                stored = candidate.to_string();
                true
            },
        )
        .unwrap();
        assert!(kept.0 < mgr.undo_stack.len());
        let mut reload_mgr = WorkspaceSessionManager::default();
        assert_eq!(reload_mgr.parse_envelope(&stored).unwrap().selected_tab, 2);
    }

    #[test]
    fn test_oversized_zero_history_app_state_warns_without_writing() {
        let mut oversized = AppState::default();
        let chunk = "z".repeat(950 * 1024);
        for i in 0..10 {
            oversized.tab_states.insert(
                format!("tab_{i}"),
                format!("{{\"blob\":\"{chunk}\"}}").into(),
            );
        }

        assert!(
            serialize_bounded_envelope(&oversized, &[], &[], Some(1), false).is_err(),
            "zero-history AppState exceeding 8 MiB must fail bounded serialization"
        );

        let mut mgr = WorkspaceSessionManager::default();
        let mut write_called = false;
        let saved = persist_envelope_with_warning(&oversized, &mut mgr, Some(1), |_| {
            write_called = true;
            true
        });
        assert!(saved.is_none());
        assert!(
            !write_called,
            "oversized zero-history AppState must not overwrite storage"
        );
        let (toast_msg, is_err) = mgr
            .toast()
            .expect("oversized zero-history save must surface a warning toast");
        assert!(*is_err);
        assert!(toast_msg.contains("8 MiB"));

        let mut export_mgr = WorkspaceSessionManager::default();
        let empty_export = export_mgr.create_envelope(oversized);
        assert!(empty_export.is_empty());
        export_mgr.trigger_save_as(empty_export);
        assert_eq!(
            export_mgr.lifecycle_state(),
            super::super::SessionLifecycleState::Idle
        );
        assert!(export_mgr.toast().is_some_and(|(_, is_err)| *is_err));
    }
}
