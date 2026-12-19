# Canonical Mathematical Specification: `engine_graph`

Canonical `#![no_std]` Tier 2 zero-allocation Compressed Sparse Row (CSR) graph solver engine for OxidizeMath.

## 1. CSR Representation & Memory Model

All graph kernels operate on zero-copy `CsrStructureView` (unweighted topology `(nrows, ncols, row_ptr, col_ind)`) and `CsrView<'_, f64>` (weighted topology with edge weights/capacities `values`) from `math_scalars::csr_views`, carving all temporary scratch buffers from caller-supplied `math_memory::SolverWorkspace` memory with zero post-initialization heap allocations.

## 2. Traversals & Shortest Paths

- **Breadth-First Search (`bfs_into`)** & **Depth-First Search (`dfs_into`)**: Strictly iterative $O(|V| + |E|)$ traversals over CSR adjacency rows.
- **Dijkstra (`dijkstra_into`)**: Indexed binary min-heap single-source shortest paths $d(s, v) = \min_{P: s \rightsquigarrow v} \sum_{e \in P} w(e)$ in $O((|V| + |E|)\log |V|)$ for $w(e) \ge 0$.
- **Bellman-Ford (`bellman_ford_into`)**: $O(|V||E|)$ edge relaxation supporting negative edge weights and certifying absence of reachable negative-weight cycles.
- **A\* Search (`astar_into`)**: Best-first search ordered by $f(v) = g(v) + h(v)$; optimal for admissible and consistent heuristics $0 \le h(v) \le d(v, t)$.
- **All-Pairs Shortest Paths (`apsp_floyd_warshall_into`, `apsp_dijkstra_into`)**: $O(|V|^3)$ Floyd-Warshall dynamic programming with negative-cycle detection ($D_{ii} < 0$) and $O(|V|(|V| + |E|)\log |V|)$ multi-source Dijkstra for sparse non-negative graphs.

## 3. Network Flow, Matching & Structural Decompositions

- **Dinic Maximum Flow (`dinic_max_flow_into`)**: Layered BFS level graph + iterative current-arc DFS blocking flow running in $O(|V|^2 |E|)$ general time and $O(|E|\sqrt{|V|})$ on unit networks.
- **Min-Cost Max-Flow (`min_cost_max_flow_into`)**: Successive shortest augmenting paths with Johnson potentials $c_\pi(u, v) = c(u, v) + \pi(u) - \pi(v) \ge 0$ and indexed binary-heap Dijkstra (initializing potentials via Bellman-Ford when initial costs are negative).
- **Bipartite Cardinality Matching (`bipartite_matching_into`)**: Iterative Hopcroft-Karp $O(|E|\sqrt{|V|})$ maximum-cardinality matching over rectangular bipartite `CsrStructureView`.
- **Kruskal MST (`kruskal_mst_into`)**: Path-halving Disjoint-Set Union with union-by-rank and in-place heapsort in $O(|E|\log|E|)$ time.
- **Sparse Tarjan SCC & Condensation DAG (`sparse_tarjan_scc_into`, `condensation_dag_into`)**: Strictly iterative $O(|V| + |E|)$ Tarjan SCC decomposition and $O(|V| + |E|)$ timestamp-deduplicated condensation DAG builder.
- **Topological Sort (`topological_sort_into`) & Bridges (`find_bridges_into`)**: Kahn's $O(|V| + |E|)$ DAG ordering with cycle detection, and iterative Tarjan lowlink bridge detection ($\operatorname{low}(u) > \operatorname{disc}(p)$) with parallel-edge handling.
- **Planarity Testing (`is_planar_into`)**: Iterative Tarjan biconnected-component decomposition paired with the Demoucron-Malgrange-Pertuiset (DMP) face-embedding algorithm in $O(|V| + |E|)$ workspace.

## 4. Centrality & Laplacian Spectral Invariants

- **Closeness Centrality (`closeness_centrality_into`) & Diameter (`graph_diameter_into`)**: Multi-source unweighted BFS reusing a single workspace queue/distance frame; Wasserman-Faust normalization $C(u) = \frac{r_u}{\sum_{v \in R(u)} d(u, v)} \cdot \frac{r_u}{|V| - 1}$.
- **Brandes Betweenness Centrality (`brandes_betweenness_unweighted_into`, `brandes_betweenness_weighted_into`)**: Brandes (2001) exact shortest-path dependency accumulation $C_B(v) = \sum_{s \neq v \neq t} \frac{\sigma_{st}(v)}{\sigma_{st}}$ in $O(|V||E|)$ unweighted and $O(|V||E| + |V|^2 \log |V|)$ weighted time using a flat workspace predecessor pool.
- **PageRank (`pagerank_into`)**: Power iteration with exact dangling-node mass redistribution $r^{(k+1)}_v = \frac{1-d}{|V|} + d\left(\frac{1}{|V|}\sum_{u \in \mathcal{D}} r^{(k)}_u + \sum_{u \to v} \frac{r^{(k)}_u}{\deg^+(u)}\right)$.
- **Graph Laplacian Algebraic Connectivity (`laplacian_fiedler_into`, `linalg` feature)**: Symmetrized combinatorial Laplacian $L = D - \frac{1}{2}(A + A^\top)$ decomposed via `engine_linalg::symmetric_eigen_jacobi` to extract Fiedler eigenvalue $\lambda_2(L)$ and unit Fiedler eigenvector.

## References

- Dinic, E. A. (1970), *Algorithm for solution of a problem of maximum flow in networks with power estimation*, Soviet Math. Doklady 11, 1277–1280.
- Hopcroft, J. E. & Karp, R. M. (1973), *An $n^{5/2}$ algorithm for maximum matchings in bipartite graphs*, SIAM J. Comput. 2(4), 225–231.
- Tarjan, R. E. (1972), *Depth-first search and linear graph algorithms*, SIAM J. Comput. 1(2), 146–160.
- Demoucron, G., Malgrange, Y., & Pertuiset, R. (1964), *Graphes planaires: reconnaissance et construction de représentations planaires topologiques*, Revue Française de Recherche Opérationnelle 8, 33–47.
- Brandes, U. (2001), *A faster algorithm for betweenness centrality*, Journal of Mathematical Sociology 25(2), 163–177.
- Fiedler, M. (1973), *Algebraic connectivity of graphs*, Czechoslovak Mathematical Journal 23(2), 298–305.
