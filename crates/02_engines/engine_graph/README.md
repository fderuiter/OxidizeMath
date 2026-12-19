# `engine_graph`

Canonical `#![no_std]` Tier 2 zero-allocation Compressed Sparse Row (CSR) graph solver engine for OxidizeMath.

## 1. Overview & Architecture

`engine_graph` lives in Tier 2 (`02_engines`) of OxidizeMath's strict five-tier downward DAG (`apps -> 04_bindings -> 03_domains -> pure_math -> 02_engines -> 01_pure -> 00_foundation`), depending only on Tier 0 substrates (`math_scalars`, `math_memory`, `math_diagnostics`, `verified_engine`) and optional `engine_linalg` for graph Laplacian spectral invariants.

- **CSR Topology & Scratch Memory**: All core solvers operate over borrowed zero-copy `CsrStructureView` / `CsrView` slices and carve temporary scratch buffers strictly from caller-supplied `SolverWorkspace` memory (`ByteArena` or `OwnedByteArena`).
- **Traversals & Shortest Paths**: Iterative BFS, iterative DFS, Dijkstra, Bellman-Ford (with negative-cycle detection), A\* heuristic search, and All-Pairs Shortest Paths (Floyd-Warshall and multi-source Dijkstra).
- **Network Flow, Matching & Structure**: Dinic blocking-flow maximum flow, successive shortest-augmenting-path min-cost max-flow with Johnson potentials, Hopcroft-Karp bipartite cardinality matching, Kruskal MST, linear $O(|V| + |E|)$ sparse Tarjan SCC with condensation DAG, Kahn topological sort, Tarjan lowlink bridges, and Demoucron-Malgrange-Pertuiset (DMP) planarity testing.
- **Centrality & Spectral Invariants**: Exact unweighted BFS closeness centrality and graph diameter, Brandes unweighted ($O(|V||E|)$) and weighted ($O(|V||E| + |V|^2 \log |V|)$) betweenness centrality, power-iteration PageRank with dangling-node redistribution, and optional `linalg`-gated graph Laplacian Fiedler algebraic connectivity.

## 2. Developer Instructions

```rust
use engine_graph::{CsrStructureView, bfs_into, bfs_workspace_bytes};
use math_memory::{AlignedBytes, ByteArena};

let row_ptr = [0, 2, 3, 3];
let col_ind = [1, 2, 2];
let graph = CsrStructureView::try_new(3, 3, &row_ptr, &col_ind).unwrap();
let mut storage = [AlignedBytes::<256>::zeroed()];
let mut arena = ByteArena::new(storage[0].as_mut_slice());
let (mut dist, mut parent, mut order) = ([0; 3], [0; 3], [0; 3]);
assert!(bfs_workspace_bytes(3) <= 256);
let visited = bfs_into(graph, 0, &mut dist, &mut parent, &mut order, &mut arena).unwrap();
assert_eq!(visited, 3);
assert_eq!(dist, [0, 1, 1]);
```

### Build & Verification Commands

- Bare-metal `#![no_std]` check: `cargo check -p engine_graph --no-default-features`
- Full feature & zero-allocation test suite: `cargo test -p engine_graph --all-features -- --test-threads=1`
- Canonical mathematical specification: [`docs/math_specs/engine_graph.md`](../../../docs/math_specs/engine_graph.md)
