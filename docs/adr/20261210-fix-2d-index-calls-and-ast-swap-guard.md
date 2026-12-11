# ADR 20261210: Align 2D Row-Major Index Helpers and Add AST Swap Guard

## Status

Accepted (2026-12-10)

## Context

`math_scalars` provides two zero-allocation `#[inline]` `const fn` 2D row-major index helpers with complementary parameter orders:

- `math_scalars::flatten_2d_index(x, y, width)` computes `y * width + x` for Cartesian `(x, y)` grids.
- `math_scalars::mat_idx(row, col, ncols)` computes `row * ncols + col` for `(row, col)` matrices and lookup tables.

Previously, the `unified_verification` 2D-indexing clone detector suggested replacing manual `row * width + col` indexing exclusively with `math_scalars::flatten_2d_index` without documenting its `(x, y, width)` argument order or mentioning `math_scalars::mat_idx(row, col, ncols)`. Refactors following that hint swapped `(row, col)` / `(y, x)` arguments across 16 call sites in five crates (`domain_biology`, `domain_cs`, `domain_economics`, `domain_physics`, and `pure_math`). While commit `999a9e48` restored the `(col, row, stride)` argument order, the `(row, col)` / `(i, j)` table call sites remained on `flatten_2d_index` with inverted-looking argument lists, and the clone detector lacked both an accurate hint and an AST guard against inverted `(y, x)` / `(row, col)` calls.

## Decision

1. **Match Each Call Site to Its Semantic Helper**:
   - Keep Cartesian `(x, y)` grid sites in `domain_biology` (`CellMask2D`) and `domain_physics` (`SpinLattice`) on `math_scalars::flatten_2d_index(x, y, self.width)`.
   - Migrate `(row, col)` and `(i, j)` matrix/table sites in `domain_cs` (`CountMinSketch`), `domain_economics` (`BimatrixBestResponse`), and `pure_math` (`TdaFiltrationWorkspace::distance` and `append_edge_triangles_and_reduce`) to `math_scalars::mat_idx(row, col, stride)`.
2. **Clarify Clone-Detector Hint and Add AST Swap Guard (`apps/unified_verification`)**:
   - Update `format_clone_findings` so 2D indexing hints explicitly specify `math_scalars::flatten_2d_index(x, y, width)` for `(x, y)` grids and `math_scalars::mat_idx(row, col, ncols)` for `(row, col)` matrices.
   - Extend `CloneDetectorVisitor` via `apps/unified_verification/src/ast_visitor/index_guard.rs` to flag `flatten_2d_index` calls whose first two arguments resolve to unambiguous inverted identifier pairs `(y, x)` or `(row, col)` (including parenthesized or `as`-cast expressions), while exempting intentional transpose functions and leaving valid `(j, i, cols)` callers unflagged.
3. **Add Rectangular and Asymmetric Regression Tests**:
   - Add regression tests across `domain_biology`, `domain_physics`, `domain_cs`, `domain_economics`, and `pure_math` covering rectangular grids/tables and oversized strides, plus unit tests in `apps/unified_verification/src/ast_visitor/tests.rs`.

## Consequences

- Public APIs and baselines in `math_scalars`, `pure_math`, and all Tier 3 domain crates remain unchanged.
- Zero-allocation hot paths and strict tier DAG isolation are preserved.
- Future refactors guided by `unified_verification` receive unambiguous helper guidance and automated AST protection against swapped 2D indices.
