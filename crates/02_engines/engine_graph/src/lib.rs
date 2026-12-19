// [cite:engine_graph]
#![no_std]
#![forbid(unsafe_code)]
#![doc = include_str!("../README.md")]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(any(test, feature = "std"))]
extern crate std;

/// Network centrality and spectral invariants (closeness, diameter, Brandes betweenness, PageRank,
/// and optional `linalg` graph Laplacian Fiedler spectra).
///
/// # Example
///
/// ```rust
/// use engine_graph::{CsrStructureView, graph_diameter_into};
/// use math_memory::{AlignedBytes, ByteArena};
///
/// // Path graph 0 - 1 - 2
/// let row_ptr = [0, 1, 3, 4];
/// let col_ind = [1, 0, 2, 1];
/// let g = CsrStructureView::try_new(3, 3, &row_ptr, &col_ind).unwrap();
/// let mut buf = [AlignedBytes::<256>::zeroed()];
/// let mut arena = ByteArena::new(buf[0].as_mut_slice());
/// assert_eq!(graph_diameter_into(g, &mut arena).unwrap(), Some(2));
/// ```
pub mod centrality;
/// Compressed Sparse Row (CSR) zero-copy views and optional `alloc` graph builders.
pub mod csr;
/// Structured `#![no_std]` graph solver error diagnostics.
pub mod error;
/// Network flow and bipartite matching solvers (Dinic max-flow, min-cost max-flow, Hopcroft-Karp).
///
/// # Example
///
/// ```rust
/// use engine_graph::{CsrView, dinic_max_flow_into};
/// use math_memory::{AlignedBytes, ByteArena};
///
/// // 0 -> 1 (cap 3), 0 -> 2 (cap 2), 1 -> 2 (cap 1), 1 -> 3 (cap 2), 2 -> 3 (cap 3)
/// let row_ptr = [0, 2, 4, 5, 5];
/// let col_ind = [1, 2, 2, 3, 3];
/// let caps = [3.0, 2.0, 1.0, 2.0, 3.0];
/// let g = CsrView::try_new(4, 4, &row_ptr, &col_ind, &caps).unwrap();
/// let mut buf = [AlignedBytes::<2048>::zeroed()];
/// let mut arena = ByteArena::new(buf[0].as_mut_slice());
/// let flow = dinic_max_flow_into(g, 0, 3, None, &mut arena).unwrap();
/// assert!((flow - 5.0).abs() < 1e-12);
/// ```
pub mod flow;
mod heap;
/// Shortest-path solvers (Dijkstra, Bellman-Ford, A\*, Floyd-Warshall APSP, multi-source Dijkstra APSP).
///
/// # Example
///
/// ```rust
/// use engine_graph::{CsrView, dijkstra_into};
/// use math_memory::{AlignedBytes, ByteArena};
///
/// let row_ptr = [0, 2, 3, 3];
/// let col_ind = [1, 2, 2];
/// let weights = [1.5, 5.0, 2.0];
/// let g = CsrView::try_new(3, 3, &row_ptr, &col_ind, &weights).unwrap();
/// let mut buf = [AlignedBytes::<512>::zeroed()];
/// let mut arena = ByteArena::new(buf[0].as_mut_slice());
/// let (mut dist, mut parent) = ([0.0; 3], [0; 3]);
/// dijkstra_into(g, 0, &mut dist, &mut parent, &mut arena).unwrap();
/// assert!((dist[2] - 3.5).abs() < 1e-12);
/// ```
pub mod shortest_path;
/// Structural graph decompositions (Kruskal MST, sparse Tarjan SCC + condensation DAG,
/// topological sort, Tarjan bridges, and DMP planarity testing).
pub mod structure;
/// Iterative zero-allocation Breadth-First Search (BFS) and Depth-First Search (DFS).
pub mod traversal;

#[cfg(feature = "linalg")]
pub use centrality::{FiedlerResult, laplacian_fiedler_into, laplacian_spectral_workspace_bytes};
pub use centrality::{
    PageRankReport, brandes_betweenness_unweighted_into, brandes_betweenness_weighted_into,
    brandes_unweighted_workspace_bytes, brandes_weighted_workspace_bytes,
    closeness_centrality_into, closeness_diameter_workspace_bytes, graph_diameter_into,
    pagerank_into, pagerank_workspace_bytes,
};
pub use csr::{
    CsrError, CsrStructureView, CsrView, NO_VERTEX, validate_csr_slices, validate_csr_structure,
};
#[cfg(feature = "alloc")]
pub use csr::{
    CsrGraph, build_directed_csr, build_undirected_csr_last_wins, build_unweighted_csr,
    coalesce_directed_csr_sum,
};
pub use error::GraphError;
pub use flow::{
    MinCostFlowResult, bipartite_matching_into, bipartite_matching_workspace_bytes,
    dinic_max_flow_into, dinic_workspace_bytes, min_cost_flow_workspace_bytes,
    min_cost_max_flow_into,
};
pub use shortest_path::{
    apsp_dijkstra_into, apsp_dijkstra_workspace_bytes, apsp_floyd_warshall_into,
    apsp_floyd_warshall_workspace_bytes, astar_into, astar_workspace_bytes, bellman_ford_into,
    bellman_ford_workspace_bytes, dijkstra_into, dijkstra_workspace_bytes,
};
pub use structure::{
    MstResult, bridges_workspace_bytes, condensation_dag_into, condensation_dag_workspace_bytes,
    find_bridges_into, is_planar_into, kruskal_mst_into, kruskal_workspace_bytes,
    planarity_workspace_bytes, sparse_tarjan_scc_into, sparse_tarjan_scc_workspace_bytes,
    topological_sort_into, topological_sort_workspace_bytes,
};
pub use traversal::{bfs_into, bfs_workspace_bytes, dfs_into, dfs_workspace_bytes};
