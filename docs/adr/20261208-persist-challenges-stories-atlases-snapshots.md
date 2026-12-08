# ADR 20261208: Persist Challenges, Stories, AST Sandboxes, and Per-Tool 2D Atlases in Framework Snapshots

## Status

Accepted

## Context

`WorkspaceHistory` undo/redo and `.mws` session snapshots capture per-tab state via `SimulationFramework::save_state` / `load_state` and detect edits via `AppStateFingerprint::capture`, which hashes `ExplorerTab::state_revision()` (`SimulationFramework::history_revision()`). Five architectural gaps degraded interactive undo/redo and session reliability:

1. **Incomplete Snapshot Reconciliation**: `SimulationFramework::save_state` / `load_state` and `hash_history_fields` did not consistently persist, reconcile, or hash `active_challenge`, `challenge_was_passed`, `challenge_hud` (guided stories, AST goal challenges, AST sandbox formula/open state), and per-tool `FrameworkAtlasHost` visibility/axis-pair state. Undoing a same-tool challenge launch left `active_challenge` set and controls locked; exiting a challenge or story was not undoable.
2. **Shared Atlas Visibility Leaks**: `FrameworkAtlasHost` stored a single global `visible` flag without per-tool persistence, causing visibility and axis-pair selection to be dropped or leaked across sibling tools.
3. **Opaque Undo/Redo UX**: The pane action bar displayed static `"Undo"` / `"Redo"` buttons with no context about what the next undo/redo transition affects and no feedback chip/announcement when an undo/redo restored a challenge, guided story, AST sandbox, or 2D atlas.
4. **Morphogenesis History Pollution**: `SurfaceMorphogenesisTool::state_revision` hashed `eng.step_count` and `MorphogenesisTool::state_revision` / `save_state` included `local_runner.step_count` and worker run state (`SimWorkerState`, `pending_initial_start`), causing playback ticks and Play/Pause toggles to flood the undo stack.
5. **Untracked Tool Revisions**: 39 stateful `InteractiveTool` implementations lacked `state_revision()`, forcing `AppStateFingerprint` into untracked fallback paths; `ParetoFrontierTool` and `DoseCalculationTool` also missed revision/state coverage on specific interactive controls.

## Decision

1. **Complete Framework Extras Persistence & Bounded Reconciliation (`apps/math_explorer_gui/src/framework/persistence_extras.rs`, `atlas_host.rs`, `history_ui.rs`)**:
   - Extend `SerializedAtlasHost` with a backward-compatible `per_tool: BTreeMap<String, SerializedToolAtlasState>` map (`#[serde(default, skip_serializing_if = "BTreeMap::is_empty")]`) and per-tool state tracking in `FrameworkAtlasHost` (`activate_for_tool`, `reset_for_tool_switch`, `hash_state`).
   - Always reconcile `active_challenge`, `challenge_hud`, and `atlas_host` inside `restore_framework_extras` even when absent (`None`), calling `tool.apply_challenge(None)` when clearing a challenge and clamping restored inverse-challenge state through `ToolStateBounds::SESSION` and `ChallengeMetadata::clamp_state_json`.
   - Include challenge, HUD mode, AST sandbox, and atlas host state in `hash_history_fields` while keeping `show_theory_portal` and `show_starter_gallery` as transient overlay chrome preserved across undo/redo.
2. **Contextual Undo/Redo Labels & Restored-Mode Status Chip (`apps/math_explorer_gui/src/app/session/history_labels.rs`, `shortcuts.rs`, `framework/history_ui.rs`)**:
   - Derive concise transition labels (`Undo: <context>`, `Redo: <context>`) by diffing adjacent `WorkspaceSnapshot`s and emit a compact green status chip (`Restored: ...`) plus polite `announce_live_status` screen-reader feedback when undo/redo restores active modes.
3. **Morphogenesis History Hygiene (`surface_morphogenesis/mod.rs`, `morphogenesis/tool.rs`)**:
   - Delegate `SurfaceMorphogenesisTool::state_revision` to `url_state_revision()` (excluding `step_count`).
   - Exclude `local_runner.step_count`, `worker.state()`, and `pending_initial_start` from `MorphogenesisTool::state_revision` and `save_state`, preserving live worker state on reload when omitted while remaining backward-compatible with legacy `"paused"` / `"state"` presets.
4. **100% `state_revision` Coverage (`framework/state_hash.rs` and 39 stateful tools)**:
   - Add a zero-allocation `serde::Serializer` -> `DefaultHasher` helper (`hash_state_revision`) and implement non-zero `state_revision()` across all remaining stateful `InteractiveTool` implementations, enforced by a full-registry audit test (`state_revision_audit_tests.rs`).

## Consequences

- **Positive**: Undo/Redo and `.mws` sessions faithfully restore challenges, guided stories, AST sandboxes, and per-tool 2D atlases with zero visibility leakage, clear contextual labels, and accessible announcements.
- **Positive**: Playing/pausing or stepping `MorphogenesisTool` and `SurfaceMorphogenesisTool` generates zero spurious undo entries.
- **Positive**: Every registered stateful `InteractiveTool` now reports a deterministic non-zero `state_revision()`, verified automatically in CI by `test_all_registered_stateful_tools_report_nonzero_state_revision`.
- **Trade-offs**: `SerializedAtlasHost` adds an optional `per_tool` map to framework snapshots; older snapshots without `per_tool` continue to load cleanly via `#[serde(default)]`.
