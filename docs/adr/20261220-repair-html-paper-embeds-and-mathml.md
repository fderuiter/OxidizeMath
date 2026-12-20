# 20261220 Repair Interactive HTML Paper Embeds, Embed JS, and Shared `latex_math`

## Status

Accepted

## Context

An audit of the 34 published interactive HTML5 + MathML manuscripts under `docs/papers/*.html` identified three systemic regressions:

1. **Broken Simulation Embeds**: `apps/xtask/src/papers/sim_embeds.rs` contained 17 obsolete stems, omitted 17 real `papers/*.tex` stems (causing them to fall back to `tab=traceability&tool=TraceabilityTab`, which `TraceabilityTab::import_url_preset_json` rejected), and mapped 4 stems (`freesurfer`, `grpo`, `quantum_mechanics`, `ualbf_quasiperfect`) to unregistered tab or tool identifiers.
2. **Sandbox Downloads & Keyboard Accessibility**: `apps/xtask/src/papers/paper_embed_js.rs` omitted `allow-downloads` from the simulation `<iframe>` `sandbox` attribute, did not restore focus to `.sim-launch-btn` when closing an active simulation, and lacked an `Escape` key dismissal handler.
3. **Presentation MathML Leaks**: 33 raw LaTeX commands across 11 papers leaked as `<mtext>\cmd</mtext>` due to 8 missing static symbols in `crates/00_foundation/latex_math`, unhandled `\label`, `\displaystyle`, `\overset`, and `\binom`, brace stripping in `abstract` extraction, and unexpanded zero-argument `\newcommand` preamble macros.

## Decision

1. **Verified 34-Paper Embed Table & Legacy Alias**: Replace `FALLBACK_EMBEDS` in `apps/xtask/src/papers/sim_embeds.rs` with verified `(TabDescriptor::id, ToolMetadata::id)` entries for all 34 real `papers/*.tex` stems, update the default fallback tool to `"traceability"`, and register `"TraceabilityTab"` in `TraceabilityTab`'s `TabDescriptor::legacy_aliases` for backward compatibility with existing deep links.
2. **Accessible Embed Controller & Navigation**: Add `allow-downloads` to the iframe `sandbox` attribute in `apps/xtask/src/papers/paper_embed_js.rs` (preserving `referrerpolicy="no-referrer"` and the one-active-iframe WebGL limit), restore keyboard focus to `.sim-launch-btn` on close, bind an `Escape` handler in `wireFigures`, and add **GitHub Repository** and **Quick Start** links (with `rel="noopener noreferrer"`) to `.top-nav` and the catalog header.
3. **Complete Shared `latex_math` & Paper Preprocessor**: Extend Tier 0 `crates/00_foundation/latex_math` with the 8 missing symbols (`\nmid`, `\parallel`, `\rightleftharpoons`, `\emptyset`, `\gg`, `\setminus`, `\doteq`, `\angle`), silent `\label{...}` consumption, no-op `\displaystyle`, and `MathNode::Overset` / `MathNode::Binom` AST nodes with matching Presentation MathML emission in `apps/xtask/src/papers/latex_math.rs` and `MathBox` lowering in `crates/04_bindings/plot_workbench/src/latex/lower.rs`. Preserve braces in `abstract` extraction and expand zero-argument `\newcommand` preamble macros in `apps/xtask/src/papers/html_compiler.rs`.
4. **CI Regression Gates**: Enforce zero `<mtext>\` leaks, `.top-nav` links, and `paper-embed.js` sync in `apps/xtask/src/papers/html_tests.rs`, and validate every generated `docs/papers/*.html` `data-tab` / `data-tool` pair against live `inventory` registries from `apps/math_explorer_gui/src/shell_tests/paper_embed_registry_tests.rs` without adding `gui_framework` as a dependency of `apps/xtask`.

## Consequences

- All 34 published HTML papers hydrate into registered tabs and tools with zero fallback rejections and support in-frame downloads and keyboard-accessible dismissal.
- All 1,432 `<math>` blocks across all 34 papers compile with zero `<mtext>\` leaks while preserving `apps/xtask`'s zero-external-dependency build and `crates/00_foundation/latex_math`'s Tier 0 zero-dependency contract.
- Regressions in embed targets or MathML command coverage fail CI automatically.
