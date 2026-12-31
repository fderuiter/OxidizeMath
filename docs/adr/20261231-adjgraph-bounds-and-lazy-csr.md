# ADR: Guard `AdjGraph::add_edge` Bounds and Cache CSR Lazily

## Status

Accepted (2026-12-31)

## Context

`AdjGraph::add_edge` in `crates/01_pure/pure_math/src/pure_math/graph_theory/graph.rs` previously pushed `(u, v, weight)` into `self.edges` before checking `u < self.adj.len() && v < self.adj.len()`. Out-of-bounds endpoints therefore persisted as ghost edges in `self.edges`, causing `edge_count()` and `edge_references()` to disagree with `self.adj`, `neighbors()`, `contains_edge()`, and `csr_structure_view()`. Downstream algorithms iterating `edge_references()`, such as `try_dijkstra` and `vertex_cover`, could fail with spurious `InvalidWeight` errors or return out-of-bounds `NodeIndex` values, and subsequent `add_node` calls would bring ghost indices into range without updating adjacency lists.

In addition, every in-bounds `AdjGraph::add_edge` call eagerly invoked `rebuild_csr_structure()`, scanning all adjacency rows in $O(V + E)$ time per edge and turning incremental graph construction into $O(E(V + E))$.

## Decision

1. **Guard endpoint bounds before mutating `self.edges`**:
   - Check `u >= self.adj.len() || v >= self.adj.len()` at the start of `AdjGraph::add_edge`, returning `EdgeIndex::new(self.edges.len())` as a documented no-op without mutating `self.edges`, `self.adj`, or CSR state.
2. **Pre-sized lazy CSR cache (`LazyCsrCache`)**:
   - Replace eager `csr_row_ptr` / `csr_col_ind` rebuilds with a private `LazyCsrCache` in `crates/01_pure/pure_math/src/pure_math/graph_theory/graph/csr_cache.rs` holding `staging: Mutex<Option<(Vec<usize>, Vec<usize>)>>`, `ready: OnceLock<(Vec<usize>, Vec<usize>)>`, and `staging_primed: bool`.
   - On `add_node` and `add_edge`, reclaim any populated buffers via `ready.take()` into `staging` and append zero placeholders in amortized $O(1)$ time (pushing a single placeholder into `col_ind` for undirected self-loops `!DIRECTED && u == v` to match `self.adj[u]`). Eagerly prime `staging` once on the first mutation (and when cloning a non-empty unread cache) so platforms whose `std::sync::Mutex` lazily heap-allocates its OS lock on first acquisition (macOS `os_unfair_lock` via `LazyBox`) never allocate inside `VerifiedEngine::run_verified`.
   - In `csr_structure_view` and `get_or_populate`, return static empty slices `&[0][..]` and `&[]` when `self.nodes.is_empty()` / `adj.is_empty()` without touching `OnceLock` or `Mutex`; otherwise populate the pre-sized buffers in place via `ready.get_or_init` with zero heap allocations and poison-safe lock recovery (`unwrap_or_else(PoisonError::into_inner)`).
   - Implement `Clone` and `Debug` for `LazyCsrCache` with zero `unsafe` code so `AdjGraph` remains `Send + Sync + Clone + Debug`.
3. **Preserve public APIs and add regression coverage**:
   - Keep all tracked signatures in `apps/unified_verification/api_baseline/pure_math/graph_theory.json` unchanged.
   - Add regression tests in `crates/01_pure/pure_math/tests/graph_theory.rs` covering out-of-bounds `add_edge` consistency (including after subsequent `add_node`), mutate-read-mutate CSR invalidation, undirected self-loops, `Clone + Send + Sync`, and zero-allocation `checked_diameter` / `diameter` under `VerifiedEngine::run_verified`.

## Consequences

- Eliminates ghost edges in `AdjGraph` across `edge_count`, `edge_references`, `try_dijkstra`, and `vertex_cover`.
- Reduces incremental graph construction from $O(E(V + E))$ to $O(V + E)$ while preserving zero-allocation `csr_structure_view` execution inside `VerifiedEngine::run_verified` on native and `wasm32` targets.
- Maintains zero `unsafe` code, 500-line file ceilings, 60-line function ceilings, and zero public API drift.
