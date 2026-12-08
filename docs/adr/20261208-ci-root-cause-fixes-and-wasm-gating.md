# 20261208 — Post-Merge Rustdoc Links, SemanticPalette Compliance, and Tight Opt-Out Cap Calibration

## Status

Accepted

## Context

Following the merges of #1963 (`domain_economics`), #1965 (workspace CI fixes), and #1960 (`domain_analytics`), three categories of CI failures remained on `main`:

1. **Rust 1.99.1 Rustdoc Broken Intra-Doc Links (`RUSTDOCFLAGS="-D warnings"`)**:
   - `domain_analytics/src/analytics/mod.rs` and `domain_finance/src/finance/mod.rs` had redundant one-line outer `///` comments on submodules (`elo`, `market_pricing`, `match_models`, `copula`, `kelly`) that already declare `//!` inner module docs, causing intra-doc links to resolve in the parent module scope.
   - `domain_analytics/src/analytics/music_theory/mod.rs` linked to non-existent `oxidize_core::arena::OwnedByteArena` instead of `math_memory::OwnedByteArena`.
   - `domain_analytics/src/analytics/music_theory/roughness.rs` linked to non-existent `MusicTheoryError::InvalidPartial` instead of `MusicTheoryError::InvalidParameter`.
   - `domain_analytics/src/analytics/rankings/plackett_luce_fit.rs`, `domain_ai/src/ai/grpo/controller.rs`, and `domain_or/src/or/mod.rs` contained unqualified intra-doc links.
2. **Hardcoded `Color32` Regressions (`math_explorer_gui`)**:
   - `apps/math_explorer_gui/src/tabs/financial_math/derivatives_surface/plots.rs` and `yield_microstructure/plots.rs` used hardcoded `Color32::from_rgb(...)`, `Color32::LIGHT_RED`, and `Color32::GRAY` constants instead of `SemanticPalette::from_visuals(ui.visuals())`, failing `app::theme::palette_tests::test_no_unguarded_hardcoded_color32_regressions`.
3. **Uncalibrated `[verification_debt]` Opt-Out Caps (`unified_verification`)**:
   - `verification_whitelist.toml` retained stale caps (`gui_tool = 10534`, `math_explorer_gui = 10601`) above the actual counts (`9212` and `9307`), failing `tests::test_workspace_opt_out_caps_enforce_reason_crate_and_file_ceilings`.

## Decision

1. **Fix All Broken Rustdoc Intra-Doc Links**:
   - Remove redundant outer `///` comments on submodules with `//!` inner docs in `domain_analytics` and `domain_finance`, and qualify/repair all intra-doc links in `domain_analytics`, `domain_ai`, and `domain_or`.
2. **Migrate Financial Math Plots to `SemanticPalette`**:
   - Replace all hardcoded `Color32` constants and literals in `derivatives_surface/plots.rs` and `yield_microstructure/plots.rs` with theme-aware `SemanticPalette::from_visuals(ui.visuals())` tokens.
3. **Ratchet `[verification_debt]` Opt-Out Caps**:
   - Calibrate `gui_tool = 9212` and `math_explorer_gui = 9307` in `verification_whitelist.toml` to match exact workspace opted-out production function counts.

## Consequences

- Workspace rustdoc (`-D warnings`), `test_no_unguarded_hardcoded_color32_regressions`, and `test_workspace_opt_out_caps_enforce_reason_crate_and_file_ceilings` pass cleanly without weakening any tests or verification floors.
