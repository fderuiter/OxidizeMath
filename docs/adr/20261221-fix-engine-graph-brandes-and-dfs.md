# ADR: Guard Settled Vertices and Scale Tie Tolerance in Weighted Brandes and Use Explicit Frame Stack in Iterative DFS

## Status

Accepted (2026-12-21)

## Context

Two correctness defects were identified in `engine_graph` (`crates/02_engines/engine_graph/`):

1. **Weighted Brandes (`brandes_betweenness_weighted_into`)**: Previously used an absolute tie tolerance (`WEIGHT_TIE_TOL = 1e-12`) and appended predecessors without skipping self-loops (`w == v`) or already-settled vertices. Because `validate_non_negative_weights` accepts all finite weights $\ge 0.0$, zero-weight self-loops, undirected zero-weight edges, and small positive weights ($\le 10^{-12}$) created predecessor cycles and corrupted $\sigma$ and betweenness outputs.
2. **Iterative DFS (`dfs_into`)**: Previously marked neighbors visited and assigned `parent[v] = u` at stack push time rather than on DFS expansion, producing cross edges in undirected cycles (e.g., `parent = [NO_VERTEX, 0, 1, 0]` on an undirected 4-cycle `0-1-2-3-0`).

## Decision

1. **Settled bitset and relative tie tolerance in `brandes.rs`**:
   - Reserve a per-vertex flag slice (`layout.reserve_flags(num_nodes)`) in `brandes_weighted_workspace_bytes` and allocate `settled` via `cur.alloc_flags(n)` in `brandes_betweenness_weighted_into`, clearing it for each source.
   - Mark `settled.set(v, true)` when popping `v` from the indexed min-heap and skip edges with `w == v || settled.get(w)`.
   - Guard against `dist[w].is_infinite()` before computing the relative tie tolerance `WEIGHT_TIE_TOL * cand.max(dist[w])`, preserving exact ties on acyclic zero-weight edges (`cand == 0.0`, `dist[w] == 0.0`, `tol == 0.0`) while distinguishing paths at arbitrary positive weight scales.
2. **Explicit `(node, edge_idx)` frame stack in `traversal.rs`**:
   - Reserve a second `usize` slice in `dfs_workspace_bytes` and allocate `stack_node` and `stack_edge_idx` in `dfs_into`.
   - Mark `source` visited and emit it into `order[0]` before the main loop, then advance the top frame's neighbor index one edge at a time and record `visited`, `parent[v] = u`, and `order[count] = v` only when descending into an unvisited neighbor `v`.
3. **Preserve public API and `#![no_std]` zero-allocation guarantees**:
   - Keep all public function signatures unchanged and add zero-allocation `VerifiedEngine::run_verified` and edge-case regression tests.

## Consequences

- `brandes_betweenness_weighted_into` produces exact Brandes (2001) weighted betweenness without predecessor cycles across zero-weight edges, self-loops, and small positive weight scales.
- `dfs_into` produces valid iterative preorder DFS spanning trees with $O(|V| + |E|)$ time and zero heap allocations.
- Callers sizing workspaces via `brandes_weighted_workspace_bytes` and `dfs_workspace_bytes` remain fully compatible with zero heap allocations.
