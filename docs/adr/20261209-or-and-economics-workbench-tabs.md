# Operations Research and Economics Unified Workbench Tabs and Game Theory Feature Isolation

## Status

Accepted

## Context

Default builds of `math_explorer_gui` compile both `domain_or` (`inventory`, `network`, `routing`, `scheduling`) and `domain_economics` (`econometrics`, `macroeconomics`, `social_choice`, `time_series`), yet `apps/math_explorer_gui/src/tabs/mod.rs` registered no GUI workbench tabs for those eight submodules. Additionally, `apps/math_explorer_gui/src/tabs/game_theory/mod.rs` declared `auction` and `replicator` without gating them on `feature = "economics"`, preventing `tabs/game_theory` (with `markov`) from compiling when `feature = "applied"` is enabled without `feature = "economics"`.

## Decision

1. **Operations Research Workbench (`tabs/operations_research`)**:
   - Registered `#[cfg(feature = "or")] pub mod operations_research;` with `TabDescriptor` (`id: "operations_research"`, `AcademicDomain::AppliedMath`, `module_tokens: &["or"]`).
   - Implemented `OrWorkbenchTool` with four switchable model views (`Inventory`, `Network`, `Routing`, `Scheduling`), reusing a preallocated `math_explorer::or::OrScratch` arena across solver invocations, strict `#[serde(deny_unknown_fields)]` state validation (including `HELD_KARP_MAX_NODES`), per-view lazy result caching, and four `StarterPresetMetadata` cards.
2. **Economics Workbench (`tabs/economics`)**:
   - Registered `#[cfg(feature = "economics")] pub mod economics;` with `TabDescriptor` (`id: "economics"`, `AcademicDomain::AppliedMath`, `module_tokens: &["economics"]`).
   - Implemented `EconomicsWorkbenchTool` with four switchable model views (`Econometrics`, `Macroeconomics`, `SocialChoice`, `TimeSeries`), calling `math_explorer::economics::*` directly, enforcing strict `#[serde(deny_unknown_fields)]` state validation (including the 20-player Shapley limit), per-view lazy caching for `solve_aiyagari_equilibrium` and `fit_garch11`, and four `StarterPresetMetadata` cards.
3. **Feature-Isolated `game_theory` Tab**:
   - Gated `pub mod auction;` and `pub mod replicator;` in `apps/math_explorer_gui/src/tabs/game_theory/mod.rs` on `#[cfg(feature = "economics")]` and gated `replicator_packs` in `starter_gallery/story_packs.rs` on `#[cfg(all(feature = "applied", feature = "economics"))]`, allowing `tabs/game_theory` to remain enabled under `#[cfg(feature = "applied")]`.

## Consequences

- All eight previously unsurfaced `domain_or` and `domain_economics` submodules are interactively accessible from the Applied Math domain bar, command palette, and Starter Gallery with URL state sharing and CSV export.
- `traceability.toml` tokens `"or"` and `"economics"` now map directly to registered `TabDescriptor` entries in the Theory Context Portal.
- Feature-isolated GUI builds (`--no-default-features --features applied`, `--features or`, and `--features economics`) compile cleanly without missing imports.
