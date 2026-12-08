# Bridge Foundation Substrates with Shared Grid Boundary and CSR Kernels

## Status

Accepted

## Context

After extracting `math_scalars` (Tier 0) and `math_memory` (Tier 0), several cross-tier duplication and substrate-bridging gaps remained:

1. `math_commons` duplicated `StepSize`, `GridIndex`, `Dimension`, and `ScalarWorkspace` wrappers without zero-copy `From` conversions to `math_scalars::workspace`.
2. `engine_diffeq` and `engine_pde` did not depend on `math_scalars` or expose generic `<T: RealField>` finite-difference stencil evaluators.
3. Grid boundary resolution and sampling logic were duplicated across `oxidize_core::boundary`, `pure_math::analysis::pde::grid_2d`, `engine_pde::boundary`, and `domain_biology::biology::diffusion::fd2d::boundary`.
4. CSR slice validation, undirected edge counting, mean active degree reduction, prefix-sum cursor construction, and edge coalescing were re-implemented across `engine_linalg`, `pure_math`, `domain_physics`, `domain_applied`, `domain_biology`, and `domain_epidemiology`.
5. `EdmondsKarpScratch` (`pure_math::graph_theory::max_flow_min_cut`) and `FrankWolfeScratch` (`pure_math::graph_theory::wardrop`) maintained private `Vec` scratch buffers instead of consolidating them on `math_memory::OwnedByteArena`.
6. `CloneDetectorVisitor` in `apps/unified_verification` still cited `math_commons::math_kernel::types::flatten_2d_index` and did not detect cross-file normalized function body clones.

## Decision

1. **Zero-copy substrate bridge**: Add bidirectional `From` conversions and `ScalarWorkspace::as_math_scalars` in `math_commons::math_kernel::scalars_bridge` and `ScalarWorkspace::into_mut_slice` in `math_scalars::workspace` without altering any `0.4.0` `Certified` public signatures.
2. **Generic `RealField` PDE stencils**: Add `math_scalars` as a `#![no_std]` dependency of `engine_pde` (preserving `alloc`/`serde`/`std` feature parity), re-export `RealField`/`ScalarWorkspace`/`GridBoundary` from `engine_pde` and `RealField`/`ScalarWorkspace` from `engine_diffeq`, and expose `<T: RealField>` stencil evaluators (`try_laplacian_*_generic`, `try_gradient_*_generic`, `try_upwind_*_generic`) in `engine_pde::stencil::eval` with existing `f64` wrappers delegating to them.
3. **Shared `#![no_std]` `GridBoundary<T>`**: Export `math_scalars::GridBoundary<T>` (`Periodic`, `Neumann`, `SymmetricNeumann`, `Dirichlet(T)`) and helper index/sampling/spacing functions to back `oxidize_core`, `pure_math`, `engine_pde`, and `domain_biology` boundary implementations while preserving `pure_math::analysis::pde::BoundaryCondition` and `wave_2d::config::BoundaryMode2D`.
4. **Shared `#![no_std]` + `alloc` CSR kernels**: Export `CsrError`, `validate_csr_structure`, `validate_csr_slices`, `csr_mean_active_degree`, `csr_count_undirected_edges`, `csr_prefix_sum_and_cursors`, and `alloc`-gated `CsrGraph<T>`, `build_undirected_csr_last_wins`, and `coalesce_directed_csr_sum` in `math_scalars::csr`. Integrate `validate_csr_slices` and `row_entries` into `engine_linalg::CsrMatrixView`, and delegate domain and `pure_math` CSR sites while respecting the 5-tier DAG (Tier 1 `pure_math` consumes Tier 0 `math_scalars`; Tier 3 domains consume Tier 0 `math_scalars` and Tier 2 `engine_linalg::CsrMatrixView`).
5. **Arena-backed solver workspaces**: Consolidate private scratch `Vec` buffers in `EdmondsKarpScratch` and `FrankWolfeScratch` onto `math_memory::OwnedByteArena` (`ArenaRegion` / `FlagRegion`), preserving public fields on `FrankWolfeScratch` for SemVer compatibility.
6. **AST clone governance**: Update `CloneDetectorVisitor` to cite `math_scalars::flatten_2d_index` and add cross-file normalized function clone detection in `apps/unified_verification/src/ast_visitor/cross_file_clones.rs`.

## Consequences

- Zero breaking changes to `Certified` `0.4.0` public APIs (`math_commons`, `pure_math`, `domain_epidemiology`).
- `#![no_std]` and optional `alloc`/`serde` feature parity is preserved across `math_scalars`, `math_commons`, `engine_diffeq`, `engine_pde`, and `engine_linalg`.
- Generic `RealField` stencil evaluators enable `f32`, `f64`, and forward-mode `Dual<f64>` differentiation directly in `engine_pde`.
- Duplicated CSR builder functions across crates are now caught statically by `unified_verification`.
