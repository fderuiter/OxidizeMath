# Lossless Multi-Pane Share URLs, Secondary Slot Resets, and Bounded Session Persistence

## Status

Accepted

## Context

Three silent state-loss paths affected multi-pane workspaces in `apps/math_explorer_gui`:

1. **Lossy pipeline URL encoding**: `encode_pipeline_share_fragment` (`apps/math_explorer_gui/src/url_state/pipeline.rs`) stripped `state_b64 = None` from unlinked panes whenever `&pipe=` JSON exceeded `MAX_DECODED_URL_STATE_BYTES` (4,096 bytes) and returned `Ok`, preventing `encode_workspace_or_single_fragment` from falling back to the 32 KiB DEFLATE `#ws=` workspace encoder.
2. **Stale secondary pane slots on Undo/restore**: `restore_pane_tab_states` (`apps/math_explorer_gui/src/app/pane_slots.rs`) left `slot.saved_states` intact for omitted panes when `is_legacy == false`, and left an active secondary tab mutated in place when `slot.saved_states` lacked an entry for the active tab (for example after a Command Palette pane switch followed by mutation and Undo).
3. **Unbounded session saves**: `create_envelope` and `save_envelope_to_storage` (`apps/math_explorer_gui/src/app/session/persistence.rs`) could serialize envelopes above `MAX_SESSION_STATE_BYTES` (8 MiB) when undo/redo history grew large, which `parse_envelope` subsequently rejected on reload, resetting the workspace to defaults.

## Decision

1. **Lossless `&pipe=` with `#ws=` DEFLATE fallback**:
   - Removed the unlinked-pane stripping loop in `encode_pipeline_share_fragment` and returned an `Err` when `pipe_json.len() > MAX_DECODED_URL_STATE_BYTES`.
   - In `try_encode_compact_pipeline_fragment`, oversized or failed pipeline encodings return `None` so `encode_workspace_or_single_fragment` falls back to `encode_workspace_share_fragment` (`#ws=` DEFLATE), preserving all linked and unlinked panes.
2. **Deterministic secondary slot restoration**:
   - Updated `restore_pane_tab_states` to clear `slot.saved_states` whenever `pane_tab_states.get(pane_idx)` is `None` (retaining `fallback_tab_states` population only when `is_legacy && pane_idx < pane_count`).
   - When `active_idx == assigned` and `slot.saved_states.get(active_tab.name())` is `None`, suspended and dropped `slot.active` via `reset_active_without_snapshot` so `apply_app_state` re-instantiates a clean default tab while keeping lazy Command Palette navigation intact.
3. **Bounded session serialization within `MAX_SESSION_STATE_BYTES`**:
   - Added `serialize_bounded_envelope` in `apps/math_explorer_gui/src/app/session/quota.rs` to enforce the existing 8 MiB `MAX_SESSION_STATE_BYTES` ceiling by halving oldest undo/redo entries down to `(0, 0)` (with a compact-JSON fallback at `(0, 0)` for pretty exports).
   - Wired `persist_envelope_with_quota_retry`, `save_envelope_to_storage`, `create_envelope`, and `trigger_save`/`trigger_save_as` through the bounded serializer and non-silent warning path (`emit_session_size_warning` setting an error toast and emitting a `Severity::Warning` telemetry event) instead of writing unreadable >8 MiB payloads.

## Consequences

- Shared multi-pane URLs preserve every linked and unlinked pane across `&pipe=` and `#ws=` without silent state dropping.
- Secondary-pane Undo after a Command Palette switch reliably resets to default tab state, and omitted panes no longer retain stale `saved_states`.
- Auto-saved and exported `.mws` workspaces never exceed `MAX_SESSION_STATE_BYTES` and round-trip cleanly through `parse_envelope`, while oversized zero-history states surface an explicit warning instead of corrupting persisted storage.
