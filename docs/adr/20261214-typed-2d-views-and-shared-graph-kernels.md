# ADR 20261214: Add Typed 2D Views and Shared Graph Kernels

## Status

Accepted (2026-12-14)

## Context

Three recurring structural issues spanned the foundation, pure-math, engine, and domain crates:

1. **Opposite-order 2D index helpers**: `math_scalars::flatten_2d_index(x, y, width)` and `math_scalars::mat_idx(row, col, ncols)` take reversed coordinate orders, which led to 16 swapped-axis bugs (ADR 20261210) and 15 `[[index_guard.exemptions]]` entries across per-crate `verification_debt.toml` manifests, while neutral-name callers bypass identifier heuristics.
2. **Duplicated Tarjan SCC solvers**: `math_commons::stochastic::tarjan` kept `decompose_tarjan` private, causing `pure_math` to maintain two separate iterative Tarjan implementations (`TarjanWorkspace` in DTMC and `CtmcTarjan` in CTMC).
3. **Fragmented CSR views and storage**: `math_scalars::CsrGraph` lacked `#![no_std]` borrowed slice views (`CsrStructureView`, `CsrView`) and had zero struct-field adopters, while `engine_linalg`, `domain_cs`, `domain_or`, `domain_economics`, `domain_physics`, and `pure_math` duplicated CSR validation, prefix sums, and destructured `(row_ptr, col_ind, values)` fields.

## Decision

1. **Additive `#![no_std]` Typed 2D Coordinates and Views (`math_scalars`)**:
   - Add `RowCol`, `GridXY`, `MatrixView`, `MatrixViewMut`, `Grid2DView`, and `Grid2DViewMut` in `math_scalars::views_2d` (re-exported from `math_scalars`, `math_commons::math_kernel::types`, and `engine_linalg`) alongside existing `flatten_2d_index` and `mat_idx` without breaking any `Certified` APIs.
   - Migrate all 15 `[[index_guard.exemptions]]` call sites and neutral-name callers (`surface_morphogenesis/export.rs`) to typed views, removing all 15 exemptions from per-crate `verification_debt.toml` manifests.
   - Update `apps/unified_verification/src/ast_visitor/index_guard.rs` hints to recommend typed views for new code.
2. **Shared `#![no_std]` Zero-Allocation Tarjan SCC Kernel (`math_commons` -> `pure_math`)**:
   - Expose `TarjanSccOutput`, `tarjan_scc_workspace_bytes`, and `tarjan_scc_with_workspace` in `math_commons::stochastic` backed by `SolverWorkspace` and an edge predicate.
   - Delegate DTMC (`pure_math::statistics::markov::dtmc::scc`) and CTMC (`pure_math::statistics::markov::ctmc::steady_state`) SCC discovery and closed-sink classification to `tarjan_scc_with_workspace`, removing `TarjanWorkspace` and `CtmcTarjan`.
3. **Shared `#![no_std]` CSR Views and `CsrGraph` Storage Consolidation**:
   - Add `CsrStructureView<'a>` and `CsrView<'a, T>` to `math_scalars::csr` with `.as_view()` / `.as_structure_view()` on `CsrGraph<T>`.
   - Wrap `math_scalars::CsrView` inside `engine_linalg::CsrMatrixView` with unchanged public signatures.
   - Delegate `validate_kripke` (`domain_cs`) to `math_scalars::validate_csr_structure` and `build_csr_residual` prefix sums (`domain_or`) to `math_scalars::csr_prefix_sum_and_cursors`.
   - Store `CsrGraph<f64>` internally in `GraphReplicatorSystem` (`domain_economics`), `GraphSpinSystem` (`domain_physics`), `CotangentLaplacian` (`pure_math`), and `FaceCsrStencil` (`pure_math`).

## Consequences

- All additions are strictly backward-compatible; existing `Certified` signatures remain intact and API baselines in `apps/unified_verification/api_baseline/*.json` are updated only for additive public items.
- `#![no_std]` compatibility, zero-allocation hot loops (`VerifiedAllocator`), and the crate tier DAG (`00_foundation` -> `01_pure` -> `02_engines` -> `03_domains`) are preserved.
- All 15 `[[index_guard.exemptions]]` debt entries and both duplicate Tarjan implementations in `pure_math` are eliminated.
