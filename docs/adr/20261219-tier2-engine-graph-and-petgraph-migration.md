# ADR: Tier 2 `#![no_std]` `engine_graph` Crate and Two-Part `petgraph` Migration Plan

## Status

Accepted

- **Date**: 2026-12-19
- **Scope**: Part 1 of 2 (PR #2155, completed) — Tier 2 `#![no_std]` `engine_graph` crate and zero-allocation CSR solver suite. Part 2 of 2 (completed) — Consumer migrations (`pure_math::graph_theory`, `gui_workbench_pure_math`, `domain_epidemiology`, `domain_biology`), workspace-wide `petgraph` removal and DAG policy ban, and polyglot bindings (`oxidize_wasm`, `oxidize_py`, `oxidize_ffi`).

## Context

OxidizeMath's five-tier architecture previously included seven `#![no_std]` Tier 2 numerical engines (`engine_linalg`, `engine_opt`, `engine_diffeq`, `engine_pde`, `engine_prob`, `engine_spectral`, `engine_symbolic`), leaving graph algorithms split across `std`-bound `petgraph` consumers (`pure_math::graph_theory`, `gui_workbench_pure_math`, `oxidizemath`) and ad-hoc domain network containers (`domain_epidemiology`, `domain_biology`).

Meanwhile, `VerifiedAllocator` enforces strict zero-heap-allocation execution inside `VerifiedEngine::run_verified`, which `petgraph`-backed graph solvers could not satisfy, and polyglot bindings (`oxidize_wasm`, `oxidize_py`, `oxidize_ffi`) exported zero graph solvers.

## Decision

We split the consolidation into two clean, independently verifiable parts:

1. **Part 1 of 2 (This PR) — Create Tier 2 `#![no_std]` `engine_graph`**:
   - Add `crates/02_engines/engine_graph` in `DagTier::Engines02` with `tier = "02_engines"`, `facade_role = "engine"`, `wasm_target = true`, `maturity = "Validated"`, and features `default = []`, `alloc`, `std`, `serde`, and optional `linalg` (gating `engine_linalg`).
   - Build all core graph kernels strictly over zero-copy `math_scalars::csr_views::{CsrStructureView, CsrView}` and caller-owned `math_memory::SolverWorkspace` scratch memory, verifying zero post-initialization heap allocations under `VerifiedEngine::run_verified`:
     - **Traversals & Shortest Paths**: iterative BFS, iterative DFS, indexed binary-heap Dijkstra, Bellman-Ford (with negative-cycle detection), A\* heuristic search, and All-Pairs Shortest Paths (Floyd-Warshall and multi-source Dijkstra).
     - **Network Flow, Matching & Structure**: Dinic blocking-flow maximum flow ($O(|V|^2 |E|)$ general, $O(|E|\sqrt{|V|})$ unit networks), successive shortest-augmenting-path min-cost max-flow with Johnson potentials, Hopcroft-Karp bipartite cardinality matching, Kruskal MST, linear $O(|V| + |E|)$ sparse Tarjan SCC with condensation DAG (leaving `math_commons::stochastic::tarjan_scc_with_workspace` untouched for dense Markov chains), Kahn topological sort, Tarjan lowlink bridges, and Demoucron-Malgrange-Pertuiset (DMP) planarity testing.
     - **Centrality & Spectral Invariants**: exact unweighted BFS closeness centrality and graph diameter, Brandes unweighted ($O(|V||E|)$) and weighted ($O(|V||E| + |V|^2 \log |V|)$) betweenness centrality, power-iteration PageRank with dangling-node redistribution, and optional `linalg`-gated graph Laplacian Fiedler algebraic connectivity.
   - Register `engine_graph` in root `Cargo.toml`, `traceability.toml`, and `docs/math_specs/engine_graph.md`, and re-export `engine_graph` and `GraphError` from `crates/04_bindings/oxidizemath` while leaving existing `petgraph` re-exports intact until Part 2.
   - Preserve `[workspace.package].version` and `[semver_lock].certified_baseline_version` at `0.5.0` with strictly additive public APIs.

2. **Part 2 of 2 (Completed) — Migrate Consumers, Ban `petgraph`, and Expose Polyglot Bindings**:
   - Migrated `pure_math::graph_theory` onto `engine_graph` with native zero-copy CSR-backed graph containers preserving 100% of `0.5.0` `Certified` public signatures and zero-allocation `checked_diameter`/`diameter` on small graphs.
   - Migrated `gui_workbench_pure_math` onto `engine_graph` (preserving GUI layout on native and `wasm32`), consolidated `domain_epidemiology::networks::builder` onto `engine_graph::CsrGraph` / `CsrStructureView`, and unified `domain_biology::neuroscience::synaptic_csr` onto `math_scalars::CsrView` with no manual slice fallback.
   - Removed `petgraph` from all workspace manifests, `oxidizemath`, and `Cargo.lock` (0 `petgraph` packages), and added `"petgraph"` to `FORBIDDEN_EXTERNAL_DEPS` in `apps/unified_verification/src/dag_gate_dep_policy.rs`.
   - Exposed zero-copy CSR graph solvers across `oxidize_wasm` (`WasmGraphWorkspace`), `oxidize_py` (`graph_*` NumPy entrypoints + `GraphError` + `.pyi` stubs), and `oxidize_ffi` (`oxidize_graph_*` C99/Julia ABI + `OxidizeSliceUsize`/`OxidizeMutSliceUsize`).

## Consequences

- **Positive**: Completes the eight-engine `#![no_std]` Tier 2 architecture with verified zero-allocation graph solvers across native, bare-metal, desktop GUI, WebAssembly, Python/NumPy, C99, and Julia without breaking any `0.5.0` `Certified` APIs, and eliminates `petgraph` workspace-wide under DAG dependency policy enforcement.
