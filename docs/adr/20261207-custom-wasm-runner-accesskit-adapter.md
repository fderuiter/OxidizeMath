# ADR 20261207: Custom WebAssembly Runner with AccessKit Shadow DOM Adapter and Opt-In Speech

## Status
Accepted (extends [ADR 0032](0032-high-contrast-focus-selection-and-raster-tokens.md), [ADR 0033](0033-wasm32-browser-tests-and-playwright-ci-smoke-gate.md), and [ADR 0040](0040-dual-backend-web-audio-sonification.md))

## Context
Upstream `eframe` drops `AccessKit` tree emission on `wasm32-unknown-unknown`, forces `outline: none` inline on `#the_canvas_id`, and couples `web_screen_reader` to unsolicited `speechSynthesis` utterances when `egui::Options::screen_reader` is enabled at startup. On native desktop builds, `TwinSlotLiveRegion` previously merged polite and assertive announcements into a single slot pair without projecting atomic `AccessKit` `Role::Status` and `Role::Alert` nodes.

## Decision
1. **Manifests & Custom `wasm32` Runner**:
   - Remove `web_screen_reader` from workspace `eframe` features in [Cargo.toml](../../Cargo.toml) and link `egui_glow` + `accesskit_consumer` in [apps/math_explorer_gui/Cargo.toml](../../apps/math_explorer_gui/Cargo.toml).
   - Replace `eframe::WebRunner` on `wasm32` with a modular custom runner under [apps/math_explorer_gui/src/web_runner/mod.rs](../../apps/math_explorer_gui/src/web_runner/mod.rs) driving `egui::Context::run` passes, `egui_glow::Painter` rendering, `ResizeObserver`, pointer/touch/wheel/keyboard/clipboard listeners, IME `TextAgent`, `localStorage` persistence, and in-place WebGL context recovery without forcing `outline: none` on `#the_canvas_id`.
2. **Incremental `accesskit_consumer` Shadow DOM Projection & Action Routing**:
   - Enable `egui::Context::enable_accesskit()` on `wasm32`, feed post-pass `TreeUpdate` diffs into [tree_adapter.rs](../../apps/math_explorer_gui/src/accessibility/tree_adapter.rs) (`accesskit_consumer::Tree` + `TreeChangeHandler`), and project semantic controls into an open Shadow DOM under `#canvas_host` around `#the_canvas_id` via [a11y_dom.rs](../../apps/math_explorer_gui/src/web_runner/a11y_dom.rs).
   - Route Shadow DOM `focusin`, `click`, `increment`, `decrement`, and `set_value` events back into `egui::Event::AccessKitActionRequest`.
3. **Silent Cold Boot, `Accessibility & Speech` Popover, and Gain-Linked Speech**:
   - Keep `o.screen_reader = false` across all startup closures and exclude voice-readout opt-in flags from `AcousticSettings` ([settings.rs](../../apps/math_explorer_gui/src/audio/settings.rs)).
   - Expose the `Accessibility & Speech` popover from both top bars ([domain_bar.rs](../../apps/math_explorer_gui/src/app/domain_bar.rs) and [ui_panels.rs](../../apps/math_explorer_gui/src/app/ui_panels.rs)) via [popover.rs](../../apps/math_explorer_gui/src/accessibility/popover.rs) and [speech.rs](../../apps/math_explorer_gui/src/accessibility/speech.rs), scaling speech volume by master audio gain, honoring `Mute Audio`, and ducking widget speech during live announcements.
4. **High-Contrast Canvas Focus & Native Dual-Priority Live Regions**:
   - Define `>= 3:1` `:focus-visible` outline tokens for `#the_canvas_id` across `Dark`, `Light`, `HighContrast`, and `forced-colors: active` in [shell_themes.css](../../apps/math_explorer_gui/shell_themes.css), [shell_base.css](../../apps/math_explorer_gui/shell_base.css), and [shell_a11y.css](../../apps/math_explorer_gui/shell_a11y.css).
   - Separate polite and assertive twin-slot channels in `TwinSlotLiveRegion` ([accessibility.rs](../../apps/math_explorer_gui/src/accessibility.rs)) and project atomic `Role::Status` (`Live::Polite`) and `Role::Alert` (`Live::Assertive`) `AccessKit` nodes each frame.

## Consequences
- **Positive**: Desktop and WebAssembly share one `AccessKit` semantic tree pipeline with incremental diffs, full assistive action routing, silent cold boot, gain-linked opt-in speech, and WCAG 2.2 AA canvas focus visibility.
- **Neutral**: Custom `wasm32` runner modules are split into focused sub-500-line files under `src/web_runner/` and `src/accessibility/` while keeping compressed `.wasm` artifacts within the 5 MB CI budget.
