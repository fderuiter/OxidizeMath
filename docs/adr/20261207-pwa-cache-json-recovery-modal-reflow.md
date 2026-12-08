# ADR 20261207: Stamped PWA Cache, JSON Recovery Resilience, and Compact Modal Reflow

## Status

Accepted

## Context

Three reliability and usability gaps remained in the `math_explorer_gui` web deployment and `egui_plot` modal lifecycle:

1. **Offline PWA reliability & cache poisoning**: `apps/math_explorer_gui/sw.js` previously precached only the HTML/CSS/JS shell and returned `503` for `.wasm` offline, omitted five `site.webmanifest` icons, did not validate `Content-Type` or `\0asm` magic bytes before `cache.put`, and `TraceabilityTab` surfaced a fetch error offline instead of falling back to the embedded traceability snapshot.
2. **Workspace & WebGL recovery completeness**: `SimulationFramework` did not persist active inverse challenges, `StoryHud` / `AstSandboxState`, or `FrameworkAtlasHost` visibility/axis pair; `WebRunner` WebGL context-loss recovery did not preserve `egui::Context`-stored `AnimatedSliderState`/`AnimatedSliderSettings`; `localStorage` `QuotaExceededError` writes failed without trimming undo/redo history; and `History.state` self-sync markers did not compare revisions/timestamps against `localStorage["app"]`.
3. **Compact viewport overflow**: HTML bootstrap/recovery overlays (`#loading_indicator`, `#error_container`, `#webgl_recovery_overlay`) used unsafe vertical flex centering without scroll containers, and `ModalLifecycle` dialogs in `egui_plot` / `math_explorer_gui` did not clamp dimensions to `ctx.content_rect()` or wrap their body in a vertical `ScrollArea` at `640x512` and `320x256`.

## Decision

1. **Stamped PWA Cache & Validation**:
   - `scripts/finalize_web_dist.sh` stamps `math_explorer_gui.js`, `traceability_manifest.json`, and hashed/unhashed `.wasm` bundle paths into `apps/math_explorer_gui/sw.js` (`STAMPED_BUNDLE_PATHS`) and hashes all shell, bundle, manifest, and icon assets into `SHELL_CACHE_NAME`. `.pdf` paper artifacts remain excluded from precaching.
   - `sw.js` validates `Content-Type` headers and `\0asm` (`0x00 0x61 0x73 0x6d`) magic bytes before every `cache.put` to reject captive-portal HTML responses.
   - `TraceabilityTab` falls back to `embedded_traceability_report()` on `wasm32` when `fetch_web_traceability()` fails offline.
2. **JSON Persistence, Quota Retry, Slider Recovery, & Fresh URL Hydration**:
   - `SimulationFramework` serializes and restores optional bounded `active_challenge`, `challenge_was_passed`, `challenge_hud`, and `atlas_host` fields while preserving schema `1.0` `.mws` and ADR 20261123 backward compatibility.
   - `slider/state.rs` tracks registered slider IDs so `WorkspaceRecoverySnapshot` captures and restores `AnimatedSliderState` and `AnimatedSliderSettings` across `WebRunner` context-loss restarts.
   - `app/session/quota.rs` retries `QuotaExceededError` writes by progressively halving undo/redo stacks down to `(0, 0)` while keeping `AppState` intact, used by both `eframe::Storage` saves and WebGL recovery `localStorage` writes.
   - `url_state/browser.rs` tags `History.state` with monotonic `revision` and `synced_at_ms`; `share_link.rs` compares them against `WorkspaceEnvelope.storage_revision` and `timestamp` before preferring `localStorage["app"]` over `#ws=` / `#tab=` URLs.
3. **Overlay & Modal Reflow**:
   - HTML overlays use `overflow-y: auto` with `margin: auto` safe centering on inner `.overlay-content` / `.error-card` wrappers so headings remain at `top >= 0` and `#webgl_recovery_download_button` stays reachable at `640x512` and `320x256`.
   - `ModalLifecycle::show` clamps `default_width`, `max_width`, and `max_height` to `ctx.content_rect()`, wraps titles, and wraps body contents in `egui::ScrollArea::vertical()`, keeping `egui_plot` free of app-tier dependencies and preserving focus traps.

## Consequences

- Installed PWAs boot offline with HTTP 200 across shell, JS, WASM, manifest, traceability, and icons, while rejecting HTML captive-portal cache poisoning.
- Challenge/story progress, AST sandbox state, atlas host selection, and playing animated sliders survive saves and WebGL context loss; quota-constrained saves retain `AppState`; newer shared URLs override stale `localStorage`.
- All HTML overlays and `ModalLifecycle` dialogs remain readable, unclipped, and scrollable down to `320x256`.
