# ADR 20261130: Harden Wardrop Equilibrium, Graph Solvers, Invariants, and Interchange Codecs in Place

## Status

Accepted

## Context

Following [ADR 20261123](20261123-graph-flows-treewidth-and-dot-interchange.md) and [ADR 20261127](20261127-promote-gui-solvers-to-domain-crates.md), auditing `pure_math::graph_theory` and `apps/math_explorer_gui/src/tabs/graph_theory` under `[profile.release] panic = "abort"` surfaced solver panics, invariant violations, and codec round-trip loss:

1. **Wardrop Zero-Demand, Scale-Relative Gap, and Input Validation**: `solve_wardrop_in_place` read `scratch.dist.first()` instead of `scratch.dist[t_idx]` when `demand <= 1e-12`, silently clamped negative or `NaN` demand, gated Frank-Wolfe convergence on an unscaled `1e-10` gap and `curvature > 1e-15` threshold (stalling on small-demand links), and misreported undersized output slices as `WardropError::MissingTerminal`. Meanwhile, `BraessCongestionLab::recompute` treated undirected `GraphEditorTool` edges as one-way arcs.
2. **Degenerate Layout Panics and Shortest-Path Non-Termination**: `force_directed_layout` subtracted a hardcoded `margin = 20.0` before calling `f32::clamp`, panicking (`SIGABRT` in release/Wasm) on unit squares `(0.0, 0.0, 1.0, 1.0)` or viewports narrower than `40.0`, and divided by zero `k` on zero-area bounds. `dijkstra` lacked settled-vertex tracking, `NaN` distance guards, and non-negative weight checks, allowing signed `InhibitoryBrush` edges in `AlgorithmVisualizerTool` to trigger exponential re-relaxation or infinite negative-cycle loops.
3. **Sub-Picoflow Cut Duality and Multigraph Parameter Laws**: `max_flow_min_cut` gated residual BFS and cut reachability at `FLOW_EPS = 1e-12`, violating `max_flow == min_cut_capacity` across parallel `<= 1e-12` edges. `degeneracy`, `degree_centrality`, and `clustering_coefficients` counted self-loops and parallel multiedges whereas `treewidth` stripped them, breaking `degeneracy(&g) <= treewidth(&g)` and `[0.0, 1.0]` centrality bounds; `closeness_centrality` divided by `|V| - 1` across unreachable components and `diameter` silently conflated disconnected graphs with connected components.
4. **Graph Interchange Collisions, UTF-8 Slicing, and CSV Truncation**: `interchange` collided symbolic tokens (`alpha`) with explicit numeric tokens (`0`, `n0`), rounded `format_f64` at `1e-6`, cast UTF-8 bytes to `char` in `strip_dot_comments`, dropped symbolic GraphML IDs without `<data key="label">`, and discarded headerless `u`/`src` rows, isolated coordinate-free nodes, and escaped UTF-8 labels in CSV.

## Decision

1. **Wardrop Equilibrium and Symmetric Undirected Routing (`wardrop.rs`, `graph_editor/braess*.rs`)**:
   - Add `WardropError::InvalidDemand` and `WardropError::OutputSliceTooSmall` (wired through `PureMathError` and `oxidizemath::error::Error`) to reject negative/non-finite demand and short `out_flows` / `out_latencies` slices before mutating solver state.
   - Read `scratch.dist[t_idx]` at zero demand (`demand == 0.0`), scale the Frank-Wolfe stopping criterion to `gap <= 1e-10 * total_cost`, and accept any finite `gap / curvature` when `curvature > 0.0` while preserving zero steady-state allocations under `VerifiedAllocator`.
   - Expand undirected `GraphEditorTool` edges into symmetric forward/reverse arc pairs inside preallocated `BraessCongestionLab` buffers while keeping `load_braess_preset` directed (`1.50 -> 2.00` Braess slowdown).

2. **Fallible Layout and Signed Shortest-Path Companions (`error.rs`, `layout.rs`, `dijkstra.rs`, `algorithm_visualizer/`)**:
   - Add `GraphTheoryError::InvalidLayoutBounds` and `GraphTheoryError::NegativeCycle`.
   - Introduce `try_force_directed_layout` using proportional margins `(0.05 * span).min(20.0)`, safe midpoint clamping when `lo > hi`, and `k.max(1e-4)` repulsion floors; sanitize inverted or non-finite bounds in `force_directed_layout`, `circular_layout`, and `grid_layout` so existing infallible signatures never panic while preserving `[semver_lock]` at `0.4.0`.
   - Add explicit settled-vertex tracking and `NaN` edge filtering to `dijkstra`, introduce `try_dijkstra` enforcing finite `w >= 0.0`, and add `bellman_ford` for signed `DiGraph<(), f64>` shortest paths with reachable negative-cycle detection. Route signed directed topologies in `AlgorithmVisualizerTool` through `try_dijkstra` then `bellman_ford`, and reject negative undirected weights via status feedback without hanging.

3. **Exact Residual Flow Duality and Simple-Graph Invariants (`max_flow_min_cut.rs`, `parameters/`, `network_metrics.rs`)**:
   - Remove `FLOW_EPS` in `max_flow_min_cut.rs`, testing `residual[arc] > 0.0` with clamped saturation so `|max_flow - min_cut_capacity| <= 1e-15 * max_flow.max(1.0)` holds down to sub-`1e-12` parallel capacities with zero steady-state allocations in `EdmondsKarpScratch`.
   - Deduplicate simple loop-free neighbors in `degeneracy`, `degree_centrality`, and `clustering_coefficients` to match `TreewidthScratch`, normalize disconnected `closeness_centrality` via Wasserman-Faust component scaling $\frac{r}{|V|-1} \cdot \frac{r}{\sum d(v, u)}$, and add `checked_diameter(&g) -> Option<usize>` wired into `NetworkMetricsTool`.

4. **Lossless `.dot`, `.graphml`, and `.csv` Interchange (`interchange/`)**:
   - Pre-scan explicit `<id>` and `n<id>` tokens in `TokenResolver` before assigning dense IDs to symbolic names, preserve symbolic labels across DOT, GraphML, and CSV when explicit labels are absent, and format `f64` scalars losslessly (`format_f64`) without `1e-6` truncation.
   - Iterate `char_indices()` in `strip_dot_comments`, tighten `is_csv_header` so headerless numeric-weight rows (`u,v,1e-7`) are retained, and serialize/parse isolated nodes and escaped UTF-8 node labels in `# node,...` CSV metadata lines.

## Consequences

- Public signatures in `pure_math::graph_theory` remain SemVer-additive (`try_force_directed_layout`, `try_dijkstra`, `bellman_ford`, `checked_diameter`, and new `GraphTheoryError` / `WardropError` variants), recorded in `apps/unified_verification/api_baseline.json`.
- `FrankWolfeScratch`, `EdmondsKarpScratch`, and `TreewidthScratch` maintain zero steady-state heap allocations inside `VerifiedEngine::run_verified`.
- Degenerate layout bounds, signed brush handoffs, sub-picoflow networks, disconnected multigraphs, and UTF-8 / symbolic topology files execute deterministically without panics, hangs, or silent data loss.
