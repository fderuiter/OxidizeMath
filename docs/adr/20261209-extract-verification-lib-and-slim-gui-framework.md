# ADR-20261209: Extract Verification Library, Decompose `InteractiveTool` & `SimulationFramework`, and Consolidate GUI Utilities

## Status
Accepted

## Context
Two architectural bottlenecks slowed down parallel development and verification across the workspace:
1. `apps/unified_verification` was a binary-only crate whose verification functions relied on process-global `std::env::set_current_dir` mutations guarded by a global `DIR_LOCK` mutex, serializing tests and risking worker thread poisoning in `with_workspace_ast_cache`. Additionally, `CloneDetectorVisitor::is_a_b_plus_c` missed `self.<field>` 2D indexing patterns (e.g., `row * self.cols + col`).
2. `apps/math_explorer_gui` coupled all domain tools to a monolithic 66-method `InteractiveTool` trait and a large `SimulationFramework` struct mixing export, recovery, challenge HUD, and URL synchronization state, while duplicating `mpsc` file-dialog polling, ad-hoc CSV/TSV `.split(',')` parsers, and theory/atlas metadata builders across tabs.

## Decision
1. **Pure `[lib]` + thin `[[bin]]` split for `apps/unified_verification`**:
   - Export all verification modules and `WorkspaceContext` from `apps/unified_verification/src/lib.rs`, reducing `src/main.rs` to a thin CLI dispatcher.
   - Thread `&Path` / `&WorkspaceContext` through verification functions (`profile`, `policy_audit`, `entropy_guard`, `report`, `doc_audit`, `batch`, `dag_gate`, `records`, `utils`, `suite_cli`, `staged_traceability`), eliminating `WorkspaceRootGuard`, `std::env::set_current_dir`, and `DIR_LOCK`.
   - Wrap `with_workspace_ast_cache` job execution in `std::panic::catch_unwind(std::panic::AssertUnwindSafe(...))` so panicking tasks cannot poison or terminate the shared AST worker thread.
   - Extend `CloneDetectorVisitor` to recognize `syn::Expr::Field` (`row * self.cols + col`) and normalized Type-2 function-body hashing, with unit tests covering both, and split `verification_whitelist.toml` opt-out caps into per-crate ratcheting caps across `gui_framework`, all six `gui_workbench_*` crates, and `math_explorer_gui`.
2. **Modular GUI Extraction (`apps/gui_framework` + six `apps/gui_workbench_*` crates + thin `apps/math_explorer_gui`)**:
   - Extract `apps/gui_framework` (`[lib]`, `tier = "apps"`) housing `framework`, `async_sim`, `audio`, `camera`, `url_state`, `accessibility`, `starter_gallery`, `web_io`, `csv_reader`, `macros`, `handoffs`, and shared `app` primitives, testable with zero `crates/03_domains/*` crates enabled via mock `InteractiveTool` fixtures.
   - Split all 35 domain tabs into six `AcademicDomain` crates: `apps/gui_workbench_physics`, `apps/gui_workbench_pure_math`, `apps/gui_workbench_applied`, `apps/gui_workbench_biology`, `apps/gui_workbench_climate`, and `apps/gui_workbench_ai`, each routing mathematical imports through `crates/04_bindings/oxidizemath`.
   - Keep `apps/math_explorer_gui` as a thin `[lib]` + `[[bin]]` application shell collecting `TabDescriptor` registrations via `inventory`, preserving single-domain feature isolation via Cargo weak dependency syntax (`?`) and routing cross-tab handoffs through `SharedSimulationBus` / `handoffs`.
3. **Minimal `InteractiveTool`, `SimulationFramework` Sub-Controllers & Shared GUI Utilities**:
   - Reduce `InteractiveTool` to a core rendering/identity trait (`<= 8` methods) and split optional behavior into focused capability traits (`ToolInputTarget`, `ToolPersistence`, `ToolAtlasProvider`, `ToolChallengeHost`, `ToolExporter`, `ToolStepping`, `ToolSonifier`), exposed via `ToolCapabilities<'_>` / `ToolCapabilitiesMut` and ergonomic `InteractiveToolExt` helpers.
   - Decompose `SimulationFramework` into dedicated sub-controllers (`ExportController`, `RecoveryController`, `ChallengeController`, `UrlSyncController`).
   - Introduce `FileDialogChannel<T>` in `web_io.rs`, `BoundedDelimitedReader` in `csv_reader.rs`, and `theory_descriptions!` / `atlas_legend!` macros in `macros.rs`, migrating repeated file-dialog, CSV/TSV parsing, and metadata-building call sites across tabs.

## Consequences
- **Positive**: `unified_verification` tests run lock-free in parallel without mutating process working directory; `gui_framework` tests run with zero domain crates enabled (`242 passed`); single-domain features on `math_explorer_gui` each activate at most one `crates/03_domains/*` crate; `math_explorer_gui` has zero direct lower-tier math crate bypasses; and `verification_whitelist.toml` enforces per-crate ratcheting opt-out caps across all eight GUI crates.
- **Negative / Trade-offs**: Call sites accessing optional tool methods import `InteractiveToolExt` or query capability traits explicitly, and `math_explorer_gui::tabs::link_workbenches()` anchors the six workbench crates so linkers retain their `inventory::submit!` registrations.
