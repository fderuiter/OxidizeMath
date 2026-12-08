# ADR 20261207: AccessKit DOM Overlay, Opt-In Browser Speech, Canvas Focus Ring, and Native Live Nodes

## Status

Accepted

## Context

In `apps/math_explorer_gui`, WebAssembly builds using upstream `eframe` `0.33.3` dropped `platform_output.accesskit_update` without mounting interactive accessibility nodes into the browser DOM, forced `egui::Options::screen_reader = true` on startup and WebGL recovery (causing unsolicited `window.speechSynthesis.speak` calls on cold boot, preset imports, and URL hydration), and applied inline `outline: none` to `#the_canvas_id`. On native desktop builds, `TwinSlotLiveRegion` collapsed polite and assertive announcements into a single slot pair without projecting persistent `Role::Status` and `Role::Alert` nodes into `AccessKit`.

## Decision

1. **Sibling AccessKit DOM Overlay via `egui::Plugin`**: Keep upstream `eframe` `0.33.3` unpatched with zero new third-party crates. On `wasm32` startup and WebGL recovery, enable `AccessKit` updates and register `AccessKitDomOverlayPlugin` (`apps/math_explorer_gui/src/accessibility/dom_overlay.rs` and `dom_overlay_wasm.rs`). Each frame's `output_hook` projects active standard widgets and custom canvases/plots into `#accesskit_dom_overlay` beside `#the_canvas_id` with semantic roles, labels, values, and CSS bounds; DOM `focus`, `click`, `input`, and `change` events queue `accesskit::ActionRequest`s injected on the next frame via `input_hook`.
2. **Opt-In Browser Speech**: Initialize `egui::Options::screen_reader = false` across native startup, WebAssembly startup, and WebGL recovery, and exclude speech opt-in state from `AcousticSettings` so shared URLs and presets always boot silent. Expose a `Browser Speech` toggle in the `Sonification` panel and `Appearance` menu, and cancel active `speechSynthesis` immediately on `Mute Audio`, playback pause, window blur, and WebGL context loss.
3. **High-Contrast Canvas `:focus-visible` Ring**: Remove `eframe`'s inline `outline: none` on `#the_canvas_id` after startup and recovery and style `#the_canvas_id:focus-visible:not([data-internal-focus="true"])` with `>= 3:1` contrast across `Dark`, `Light`, `HighContrast`, and `forced-colors` (`Highlight`).
4. **Native Polite & Assertive Live Nodes**: Separate polite and assertive twin slots inside `TwinSlotLiveRegion` while preserving `active_slot`/`slots` compatibility, and mount persistent atomic `Role::Status` (`Live::Polite`) and `Role::Alert` (`Live::Assertive`) `AccessKit` nodes on native passes.

## Consequences

- Browser screen readers and accessibility inspectors see active interactive controls, custom canvases, and live status regions without overlapping unsolicited `speechSynthesis` audio.
- Keyboard users see a clear high-contrast perimeter focus ring on `#the_canvas_id` prior to internal widget focus.
- Native desktop screen readers (VoiceOver, NVDA, Narrator, Orca) receive atomic polite and assertive `AccessKit` live-region updates for status messages and tooltips.
- Compressed WebAssembly bundle size stays well below the `5,242,880`-byte budget with zero new crate dependencies.
