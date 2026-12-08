# ADR-20261207: Extract Domain-Free GUI Framework Library and Capability Subtraits

## Status

Accepted (2026-12-07)

## Context

`apps/math_explorer_gui` previously combined all 32 domain tabs with the reusable UI framework, async simulation host, audio engine, 3D camera, URL state codec, accessibility bridge, and cross-platform file I/O inside a binary-only crate. In addition:

1. `InteractiveTool` had grown into a monolithic 64-method trait, forcing every tool implementation and test harness to interact with a single wide interface and causing framework-level unit tests to require 5 to 7 domain feature flags.
2. Four domain-specific downcasts coupled `async_sim` and `framework/theory_links.rs` directly to domain tab types.
3. `apps/unified_verification` serialized test execution through process-global `std::env::set_current_dir` calls guarded by `DIR_LOCK`, preventing true parallel verification test execution.

## Decision

1. **Extract `apps/math_explorer_gui_framework`** (`tier = "apps"`, `wasm_target = true`, zero `crates/03_domains/*` dependencies) as a standalone `[lib]` crate hosting `framework`, `async_sim`, `audio`, `camera`, `url_state`, `accessibility`, `web_io`, `reflective_ui`, `sensitivity`, `plot3d_viewport`, `presets`, `starter_gallery`, `tab_metadata`, `telemetry`, `csv_parser`, and declarative UI macros.
2. **Add `[lib]` targets** to `apps/math_explorer_gui` and `apps/unified_verification` alongside their thin `[[bin]]` entrypoints, re-exporting framework modules from `apps/math_explorer_gui/src/lib.rs` to preserve tab paths and UI behavior.
3. **Decompose `InteractiveTool`** into a minimal core rendering trait (<= 8 methods) composed with 7 opt-in capability subtraits: `ToolInputTarget`, `ToolPersistence`, `ToolAtlasProvider`, `ToolChallengeHost`, `ToolExporter`, `ToolStepping`, and `ToolSonifier`, plus `impl_default_tool_capabilities!` for ergonomic opt-in across all domain tools.
4. **Decouple domain downcasts via host hooks** (`register_references_bib`, `register_paper_link_resolver`, `register_structured_snapshot_hooks`, `register_snapshot_metrics_hook`, `register_snapshot_datasets_hook`) registered at startup by `math_explorer_gui::init_framework_hooks()`.
5. **Eliminate process-global `set_current_dir` and `DIR_LOCK`** from `apps/unified_verification` by threading explicit `&Path` / `&WorkspaceContext` roots through all verification gates and catching worker panics in `with_workspace_ast_cache`.
6. **Harden AST and policy gates**: extend `CloneDetectorVisitor` with Type-2 normalized structural clone hashing and field-access index detection, and enforce per-domain GUI opt-out caps.

## Consequences

- `math_explorer_gui_framework` compiles and tests independently with zero domain crate dependencies and lightweight mock `InteractiveTool` fixtures.
- `apps/math_explorer_gui` retains single-domain feature isolation (`--no-default-features --features <domain>`) while keeping default all-domain features for `cargo-packager`.
- `apps/unified_verification` tests run cleanly in parallel without global working-directory mutation.
