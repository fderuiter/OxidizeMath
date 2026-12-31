# ADR: Guard `engine_graph` Relaxations Against Floating-Point Overflow

## Status

Accepted (2026-12-31)

## Context

Relaxation loops in `engine_graph` previously added finite `f64` edge weights without checking whether the candidate path sum overflowed to `±∞`:

1. In `crates/02_engines/engine_graph/src/shortest_path/bellman_ford.rs`, `relax_all_edges` skipped vertices with `!du.is_finite()` and stored unguarded `-∞` candidates. On a 3-vertex `-1e308` negative cycle, pass 1 set `dist[2] = -∞` and pass 2 performed zero updates, returning `Ok(())` instead of an error. This also regressed `pure_math::graph_theory::dijkstra::bellman_ford`, which filtered `d.is_finite()` and silently returned `Ok` with dropped vertices.
2. In `crates/02_engines/engine_graph/src/shortest_path/apsp.rs`, `floyd_warshall_relax_pivot` skipped `-∞` pivots, leaving diagonal entries at `0.0` on `-1e308` cycles and returning `Ok(())`.
3. In `crates/02_engines/engine_graph/src/centrality/brandes.rs`, `dijkstra_weighted_source` accepted `+∞` candidates via `dw.is_infinite() || cand + tol < dw`, overwriting predecessor lists and breaking symmetric tie counts on `1e308` diamonds, and risked overflowing `cand + tol` near `f64::MAX`.
4. In `crates/02_engines/engine_graph/src/flow/min_cost_flow.rs`, `init_potentials_bellman_ford` skipped `-∞` potentials and reset non-finite potentials to `0.0`, while `shortest_augmenting_path` and `min_cost_max_flow_into` did not guard reduced-cost sums or potential updates against non-finite overflow.

## Decision

1. **Guard all four `#![no_std]` relaxation loops with `!cand.is_finite()`**:
   - Return `Err(GraphError::NumericalInstability { reason })` from `relax_all_edges` (`bellman_ford.rs`), `floyd_warshall_relax_pivot` (`apsp.rs`), `dijkstra_weighted_source` (`brandes.rs`), and `init_potentials_bellman_ford` / `shortest_augmenting_path` / potential updates in `min_cost_max_flow_into` (`min_cost_flow.rs`) whenever any intermediate candidate sum, reduced cost, or potential update becomes non-finite.
   - Replace `cand + tol < dw` with `dw - cand > tol` in `dijkstra_weighted_source` so finite distances near `f64::MAX` do not overflow when adding `tol`.
2. **Preserve `pure_math` error mapping and public APIs**:
   - Explicitly map `GraphError::NumericalInstability` to `GraphTheoryError::InvalidWeight` in `solve_bellman_ford_via_engine` (`crates/01_pure/pure_math/src/pure_math/graph_theory/dijkstra.rs`).
   - Keep all public function signatures, `SolverWorkspace` byte capacities, `GraphError` variants, `#![no_std]` compatibility, and `VerifiedEngine::run_verified` zero-allocation invariants unchanged.
3. **Add regression tests**:
   - Cover `-1e308` negative cycles (Bellman-Ford, Floyd-Warshall, min-cost flow, and `pure_math::bellman_ford`), positive-cost overflow in min-cost flow, and `+1e308` / near-`f64::MAX` symmetric diamonds in weighted Brandes.

## Consequences

- Extreme-weight graphs whose path sums overflow `f64` now fail deterministically with `GraphError::NumericalInstability` (or `GraphTheoryError::InvalidWeight` in `pure_math`) instead of silently bypassing negative-cycle detection, dropping reachable vertices, or breaking Brandes centrality symmetry.
- Normal finite-weight graphs and unreachable vertices (`f64::INFINITY`) retain identical behavior and zero-allocation performance.
