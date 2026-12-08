//! Quota-resilient `WorkspaceEnvelope` persistence with progressive undo/redo stack halving.

#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use super::types::WorkspaceEnvelope;
use crate::app::AppState;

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
    let u_keep = undo_len.min(undo_stack.len());
    let r_keep = redo_len.min(redo_stack.len());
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
    serde_json::to_string(&envelope).unwrap_or_default()
}

/// Persists a compact `WorkspaceEnvelope` via `write_fn`, halving undo/redo stacks on failure
/// (such as browser `localStorage` `QuotaExceededError`) down to `(0, 0)` so `AppState` survives.
///
/// Returns `Some((kept_undo, kept_redo))` when a write succeeds, or `None` if even the empty-stack
/// envelope cannot be stored.
pub(crate) fn persist_envelope_with_quota_retry(
    app_state: &AppState,
    undo_stack: &[AppState],
    redo_stack: &[AppState],
    storage_revision: Option<u64>,
    mut write_fn: impl FnMut(&str) -> bool,
) -> Option<(usize, usize)> {
    let mut undo_len = undo_stack.len();
    let mut redo_len = redo_stack.len();

    loop {
        let json = serialize_trimmed_compact_envelope(
            app_state,
            undo_stack,
            redo_stack,
            undo_len,
            redo_len,
            storage_revision,
        );
        if !json.is_empty() && write_fn(&json) {
            return Some((undo_len, redo_len));
        }
        if undo_len == 0 && redo_len == 0 {
            return None;
        }
        undo_len /= 2;
        redo_len /= 2;
    }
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
}
