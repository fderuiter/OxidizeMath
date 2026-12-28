# ADR 20261228: Dependency Refresh to egui 0.38, rand 0.10, and a Pillow-Free Capture Pipeline

## Status

Accepted (2026-12-28).

## Context

Four Dependabot pull requests and one security alert were open and could not be merged one at a time:

1. `rand_chacha` 0.10 exposes `rand_core` 0.10 traits, so it does not compile against `rand` 0.8.
2. `eframe` 0.38 exposes `egui` 0.38, `accesskit` 0.25, and `epaint_default_fonts` 0.38 types, so it does not compile against the workspace's `egui` 0.33.
3. `muda` 0.22 and the grouped minor updates needed a lockfile that also satisfied the first two.
4. The Pillow alert covers every release up to and including 13.0.0 and has no patched version. Pillow was used only by `scripts/capture_readme_assets.py` to crop and recompress screenshots.

## Decision

1. **Move each peer-locked family in one change.** `rand`, `rand_chacha`, and `rand_core` move to 0.10; `eframe`, `egui`, `egui_glow`, `emath`, and `epaint_default_fonts` move to 0.38 with `accesskit_consumer` 0.39. `muda` moves to 0.22 and `rfd` to 0.18.
2. **Refresh the whole lockfile under the existing 7-day cooldown.** Releases younger than seven days stay out. The one exception is `zbus` 5.19.1, which backports the fix for RUSTSEC-2026-0724; it carries a short-lived allowlist entry because the advisory range does not list the backport yet.
3. **Adopt the `egui` 0.38 root `Ui` model.** `eframe::App::ui` receives the root `Ui`, and panels are shown inside it. `PanelState` is keyed by the parent `Ui` scope, so splitter helpers take that `Ui`.
4. **Select `eframe` features explicitly** so the `wgpu` renderer is not pulled in beside `glow`.
5. **Remove Pillow** instead of ignoring the alert. Playwright's `clip` option crops, and the standard library `zlib` recompresses losslessly.
6. **Group the `rand` and `egui` families in `.github/dependabot.yml`** without an update-type limit, so later majors arrive as a single pull request.

7. **Adapt to `egui` 0.38 behavior changes that compile cleanly but alter the shell:**
   - `egui` now closes the window on Ctrl+Q/Cmd+Q by itself, even over a modal. The shell clears `quit_shortcuts` and keeps its own guarded command.
   - Root panels share one auto-ID counter, so opening the diagnostics panel renamed every later widget and dropped keyboard focus. The menu, domain bar, and viewports now sit in a fixed `app_chrome` ID scope.
   - Emoji fonts moved behind `monochrome_emoji_fonts`, which `eframe` does not re-export. `plot_workbench` enables it for native targets.
   - `labelled_by` clears a control's own label, so the DOM overlay resolves names through the linked node.
   - Live regions are emitted from a plain background `Ui`, because `Area` content is absent from the accessibility tree on its first frame.
8. **Record the `rand` trait rename with `regenerate-baseline --allow-breaking-certified`.** `rand_core` 0.10 renamed `RngCore` to `Rng`, which changes four generic bounds in the Certified `EvolutionEngine`, `DoubleBufferedEvolutionEngine`, and `LangevinBaoab2D` APIs. The workspace version stays at 0.5.0; the next release that includes this change must be a breaking (minor) bump.
9. **Raise the compressed GUI bundle budget from 5 MB to 5.5 MB (5,767,168 bytes).** `egui` 0.38 replaces its text stack with `vello_cpu`, `harfrust`, `read-fonts`, and `skrifa`, which it does not make optional. The `gzip -9` bundle grows from 4,871,479 to 5,537,340 bytes; first-party code is nearly unchanged, and further `wasm-opt` passes save almost nothing. The 250 KB `oxidize_wasm` SDK budget is unchanged.

## Consequences

- First visits to the web app download about 14% more, and about 230 KB of `gzip` headroom remains under the new budget.
- Callers that implement or pass `rand` 0.8 generators to the APIs above must move to `rand` 0.10.
- Public GUI framework signatures that took `&egui::Context` to show panels now take `&mut egui::Ui`; the sharded API baseline is regenerated.
- Seeded `ChaCha8Rng` streams are unchanged. Values sampled through `rand` distributions can differ where upstream changed its algorithms.
- Duplicate crate families in the lockfile drop from 35 to 28, and the ceiling in `verification_whitelist.toml` is lowered to match.
- Exemptions for `paste` and `proc-macro-error` are removed because neither crate is in the lockfile.
- `walkdir` 3 and `flate2` 1.1.10 or later remain held back by `criterion` 0.8 and `png` 0.18.
