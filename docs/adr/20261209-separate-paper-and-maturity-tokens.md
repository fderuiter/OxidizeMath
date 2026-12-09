# ADR 20261209: Separate Theory Portal Paper Tokens from Maturity Module Tokens

## Status

Accepted

## Context

1. `TabDescriptor` (`apps/math_explorer_gui/src/tabs/mod.rs`) and `ToolMetadata` (`apps/math_explorer_gui/src/framework/overlay_sync.rs`) previously shared a single `module_tokens` field for both maturity tier resolution (`resolve_tool_maturity_tier`) and Theory Context Portal paper lookup (`resolve_portal_paper_links`).
2. Because `resolve_portal_paper_links` filters out `spec:` and `registry:` targets in `traceability_manifest.json`, domain tabs whose `module_tokens` map to `spec:*` specifications (such as `chaos`, `optics_waves`, `neuroscience`, and heterogeneous tabs like `analysis`, `ai`, `astrophysics`, `climate`, `fluid_dynamics`, `geometry_topology`, `medical`, and `number_theory`) resolved zero tab-level papers.
3. Adding `.tex` paper tokens directly into `module_tokens` would couple portal paper discovery to maturity tier calculation and risk regressing `Validated`/`Certified` badges to `Experimental`.

## Decision

1. **Add Dedicated `paper_tokens` Fields**:
   - Add `pub paper_tokens: &'static [&'static str]` to `TabDescriptor` and `ToolMetadata`.
   - Expose `tab_paper_tokens(slug)` in `apps/math_explorer_gui/src/tab_metadata.rs` for zero-instantiation static lookup.
2. **Decouple Portal Paper Resolution from Maturity Tier Resolution**:
   - Update `resolve_portal_paper_links` in `apps/math_explorer_gui/src/framework/theory_links.rs` to match `paper_tokens` first (tool-level primary, domain-level secondary) and fall back to `.tex` entries in `module_tokens` for backward compatibility, while continuing to filter `spec:` and `registry:` keys.
   - Keep `resolve_tool_maturity_tier` in `apps/math_explorer_gui/src/framework/maturity_badge.rs` reading only `module_tokens` so paper links never alter maturity badges.
3. **Populate Explicit `paper_tokens` Without Cross-Tool Leaks**:
   - Populate tab-level `paper_tokens` on homogeneous paper-backed tabs (`chaos` -> `chaos_theory`, `optics_waves` -> `geometric_optics_and_caustics`, `neuroscience` -> `computational_biology`).
   - Populate tool-level `paper_tokens` on specialized tools in heterogeneous tabs (`analysis` -> `ChladniWaveTankTool` (`advanced_linear_algebra`), `ai`, `astrophysics`, `climate`, `fluid_dynamics`, `geometry_topology`, `medical`, `number_theory`) so general tools do not inherit unrelated PDFs.
4. **Enforce Contract & Reachability Coverage Tests**:
   - Extend `test_inventory_referential_contract_and_traceability_tokens` in `apps/math_explorer_gui/src/tabs/tests.rs` to assert every `paper_tokens` entry maps to a `.tex` paper in `traceability.toml` (rejecting `spec:`, `registry:`, or unknown tokens).
   - Add `apps/math_explorer_gui/src/framework/theory_links_coverage_tests.rs` to verify all 34 `.tex` papers in `traceability_manifest.json` are either reachable from a registered tool or listed in a documented standalone allowlist (`essay.tex`, `lorahub.tex`), and to guard against silent zero-paper regressions on paper-backed tabs.

## Consequences

- All 11 audited mismatched tabs resolve their expected hosted PDF and `.tex` papers without leaking specialized PDFs onto unrelated sibling tools.
- `advanced_linear_algebra.tex` is reachable via `ChladniWaveTankTool`, and all 34 `.tex` papers in `papers/` are accounted for.
- `traceability.toml` schema, `traceability_manifest.json` wire format, and all tool maturity tiers remain unchanged.
