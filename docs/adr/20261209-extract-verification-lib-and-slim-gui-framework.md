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
   - Extend `CloneDetectorVisitor` to recognize `syn::Expr::Field` (`row * self.cols + col`) and normalized Type-2 function-body hashing, with unit tests covering both.
2. **Minimal `InteractiveTool` + Capability Traits**:
   - Reduce `InteractiveTool` to a core rendering/identity trait (`name`, `theory`, `show_inside`, `show_ui`, `draw`, `capabilities`, `capabilities_mut`) and split optional behavior into focused capability traits (`ToolInputTarget`, `ToolPersistence`, `ToolAtlasProvider`, `ToolChallengeHost`, `ToolExporter`, `ToolStepping`, `ToolSonifier`), exposed via `ToolCapabilities<'_>` / `ToolCapabilitiesMut` and ergonomic `InteractiveToolExt` helpers.
3. **`SimulationFramework` Sub-Controllers & Shared GUI Utilities**:
   - Decompose `SimulationFramework` into dedicated sub-controller structs (`ExportSubstate`, `RecoverySubstate`, `ChallengeSubstate`, `UrlSyncSubstate`) in `apps/math_explorer_gui/src/framework/substates.rs`.
   - Introduce `FileDialogChannel<T>` in `web_io.rs`, `BoundedDelimitedReader` in `csv_reader.rs`, and `theory_descriptions!` / `atlas_legend!` macros in `macros.rs`, migrating repeated file-dialog, CSV/TSV parsing, and metadata-building call sites across tabs.

## Consequences
- **Positive**: `unified_verification` tests run lock-free in parallel without mutating process working directory; `InteractiveTool` implementations declare only the capabilities they support; `SimulationFramework` state is modularized; duplicated file-dialog and CSV parsing boilerplate is consolidated under bounded, tested helpers; and `verification_whitelist.toml` ratchets `math_explorer_gui:src/framework/mod.rs` `missing_docs` cap down from 7 to 1.
- **Negative / Trade-offs**: Call sites accessing optional tool methods import `InteractiveToolExt` or query capability traits explicitly. Full extraction of `apps/gui_framework` and the six `apps/gui_workbench_*` crates can build directly on top of this slimmed capability-trait boundary in a follow-up PR.
