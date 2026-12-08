# 20261208 — Shortcut and Motion Preferences with Turbulence Playback Controls

## Status
Accepted

## Context
Speech-input users can trigger unintended actions when unmodified character keys (`?`, `Space`, `.`, `,`, `[`) are consumed globally without widget focus, violating WCAG 2.2 SC 2.1.4 (Character Key Shortcuts). Additionally, motion-sensitive users encounter unpausable streamline animation in `TurbulenceTool` (WCAG 2.2 SC 2.2.2) and autoplay animations in `TurbulenceTool`, `ChladniWaveTankTool`, `AbelianSandpileStudio`, and `AnimatedSlider` that ignore `prefers-reduced-motion: reduce`.

## Decision
1. Persist `character_shortcuts_enabled: bool` (default `true`) and `motion_preference: MotionPreference` (`System`, `Reduced`, `Full`, default `System`) in `AppState` with `#[serde(default)]` for backward-compatible workspace and `#ws=` URL deserialization.
2. Query `(prefers-reduced-motion: reduce)` on `wasm32` in `apps/math_explorer_gui/src/app/theme.rs` and `apps/math_explorer_gui/shell_storage.js`, and publish effective shortcut and reduced-motion flags into `egui::Context` each frame via `apps/math_explorer_gui/src/app/preferences.rs`.
3. Surface `Character Shortcuts` and `Motion` controls in the `Appearance` menu (non-macOS and macOS) and in the `Keyboard Shortcuts` modal header, emitting polite live-region announcements through `announce_live_status`.
4. Gate unfocused `?`, `Space`, `.`, `,`, and `[` shortcuts in `global_shortcuts.rs`, `framework/playback.rs`, and `app/viewport/compare_sync.rs` on `character_shortcuts_enabled`, hide inactive single-key badges/tooltips, and keep `Ctrl+/` (`Cmd+/`) and focused widget activation active at all times.
5. Add `PlaybackTransport::in_thread` and `paused: bool` to `TurbulenceTool` so streamlines can be played, paused, stepped deterministically, and reset without calling `ctx.request_repaint()` while paused.
6. Pause `TurbulenceTool`, `ChladniWaveTankTool`, and `AbelianSandpileStudio` when effective reduced motion activates, and halt continuous `AnimatedSlider` sweeps under reduced motion.

## Consequences
- Existing saved sessions, `#ws=` URLs, and default keyboard workflows remain backward compatible.
- Speech-input and motion-sensitive users gain persistent, accessible controls across desktop and WebAssembly builds.
