//! `#[wasm_bindgen]` zero-allocation CSR graph workspace wrapping Tier 2 `engine_graph` kernels.
// [cite:engine_graph]

use crate::error::WasmSdkError;
use engine_graph::{
    CsrStructureView, CsrView, bellman_ford_into, bellman_ford_workspace_bytes, bfs_into,
    bfs_workspace_bytes, bipartite_matching_into, bipartite_matching_workspace_bytes,
    brandes_betweenness_unweighted_into, brandes_unweighted_workspace_bytes,
    closeness_centrality_into, closeness_diameter_workspace_bytes, dfs_into, dfs_workspace_bytes,
    dijkstra_into, dijkstra_workspace_bytes, dinic_max_flow_into, dinic_workspace_bytes,
    graph_diameter_into, pagerank_into, pagerank_workspace_bytes, sparse_tarjan_scc_into,
    sparse_tarjan_scc_workspace_bytes, topological_sort_into, topological_sort_workspace_bytes,
};
use math_memory::{OwnedByteArena, SolverWorkspace};
use wasm_bindgen::prelude::*;

/// Maximum vertex count supported by [`WasmGraphWorkspace`].
pub const MAX_GRAPH_NODES: usize = 16_384;

/// Maximum directed edge count supported by [`WasmGraphWorkspace`].
pub const MAX_GRAPH_EDGES: usize = 131_072;

/// Reusable WebAssembly graph solver workspace backed by a preallocated [`OwnedByteArena`].
#[wasm_bindgen]
pub struct WasmGraphWorkspace {
    max_nodes: usize,
    max_edges: usize,
    arena: OwnedByteArena,
}

#[wasm_bindgen]
impl WasmGraphWorkspace {
    /// Creates a reusable graph workspace supporting up to `max_nodes` vertices and `max_edges` edges.
    #[wasm_bindgen(js_name = tryNew)]
    pub fn try_new(max_nodes: usize, max_edges: usize) -> Result<Self, WasmSdkError> {
        if max_nodes == 0 || max_nodes > MAX_GRAPH_NODES {
            return Err(WasmSdkError::invalid_argument(
                "E_GRAPH_MAX_NODES",
                format!("max_nodes={max_nodes} must be within 1..={MAX_GRAPH_NODES}"),
                MAX_GRAPH_NODES,
                max_nodes,
            ));
        }
        if max_edges > MAX_GRAPH_EDGES {
            return Err(WasmSdkError::invalid_argument(
                "E_GRAPH_MAX_EDGES",
                format!("max_edges={max_edges} must be within 0..={MAX_GRAPH_EDGES}"),
                MAX_GRAPH_EDGES,
                max_edges,
            ));
        }
        let capacity = required_workspace_bytes(max_nodes, max_edges);
        Ok(Self {
            max_nodes,
            max_edges,
            arena: OwnedByteArena::try_with_capacity(capacity)?,
        })
    }

    /// Maximum supported vertex count.
    #[wasm_bindgen(getter, js_name = maxNodes)]
    #[must_use]
    pub fn max_nodes(&self) -> usize {
        self.max_nodes
    }

    /// Maximum supported edge count.
    #[wasm_bindgen(getter, js_name = maxEdges)]
    #[must_use]
    pub fn max_edges(&self) -> usize {
        self.max_edges
    }

    /// Runs iterative Breadth-First Search from `source`, returning the number of visited vertices.
    #[wasm_bindgen(js_name = bfs)]
    #[allow(clippy::too_many_arguments)]
    pub fn bfs(
        &mut self,
        num_nodes: usize,
        row_ptr: &[usize],
        col_ind: &[usize],
        source: usize,
        out_order: &mut [usize],
        out_parent: &mut [usize],
        out_dist: &mut [usize],
    ) -> Result<usize, WasmSdkError> {
        self.check_bounds(num_nodes, col_ind.len())?;
        let view = CsrStructureView::try_new(num_nodes, num_nodes, row_ptr, col_ind)
            .map_err(engine_graph::GraphError::from)?;
        self.arena.reset();
        Ok(bfs_into(
            view,
            source,
            out_dist,
            out_parent,
            out_order,
            &mut self.arena,
        )?)
    }

    /// Runs iterative Depth-First Search from `source`, returning the number of visited vertices.
    #[wasm_bindgen(js_name = dfs)]
    pub fn dfs(
        &mut self,
        num_nodes: usize,
        row_ptr: &[usize],
        col_ind: &[usize],
        source: usize,
        out_order: &mut [usize],
        out_parent: &mut [usize],
    ) -> Result<usize, WasmSdkError> {
        self.check_bounds(num_nodes, col_ind.len())?;
        let view = CsrStructureView::try_new(num_nodes, num_nodes, row_ptr, col_ind)
            .map_err(engine_graph::GraphError::from)?;
        self.arena.reset();
        Ok(dfs_into(
            view,
            source,
            out_order,
            out_parent,
            &mut self.arena,
        )?)
    }

    /// Runs Dijkstra single-source shortest paths over non-negative weighted CSR edges.
    #[wasm_bindgen(js_name = dijkstra)]
    #[allow(clippy::too_many_arguments)]
    pub fn dijkstra(
        &mut self,
        num_nodes: usize,
        row_ptr: &[usize],
        col_ind: &[usize],
        weights: &[f64],
        source: usize,
        out_dist: &mut [f64],
        out_parent: &mut [usize],
    ) -> Result<(), WasmSdkError> {
        self.check_bounds(num_nodes, col_ind.len())?;
        let view = CsrView::try_new(num_nodes, num_nodes, row_ptr, col_ind, weights)
            .map_err(engine_graph::GraphError::from)?;
        self.arena.reset();
        dijkstra_into(view, source, out_dist, out_parent, &mut self.arena)?;
        Ok(())
    }

    /// Runs Bellman-Ford single-source shortest paths with negative-cycle detection.
    #[wasm_bindgen(js_name = bellmanFord)]
    #[allow(clippy::too_many_arguments)]
    pub fn bellman_ford(
        &mut self,
        num_nodes: usize,
        row_ptr: &[usize],
        col_ind: &[usize],
        weights: &[f64],
        source: usize,
        out_dist: &mut [f64],
        out_parent: &mut [usize],
    ) -> Result<(), WasmSdkError> {
        self.check_bounds(num_nodes, col_ind.len())?;
        let view = CsrView::try_new(num_nodes, num_nodes, row_ptr, col_ind, weights)
            .map_err(engine_graph::GraphError::from)?;
        self.arena.reset();
        bellman_ford_into(view, source, out_dist, out_parent, &mut self.arena)?;
        Ok(())
    }

    /// Computes exact maximum `source -> sink` flow via Dinic's blocking-flow algorithm.
    #[wasm_bindgen(js_name = dinicMaxFlow)]
    pub fn dinic_max_flow(
        &mut self,
        num_nodes: usize,
        row_ptr: &[usize],
        col_ind: &[usize],
        capacities: &[f64],
        source: usize,
        sink: usize,
    ) -> Result<f64, WasmSdkError> {
        self.check_bounds(num_nodes, col_ind.len())?;
        let view = CsrView::try_new(num_nodes, num_nodes, row_ptr, col_ind, capacities)
            .map_err(engine_graph::GraphError::from)?;
        self.arena.reset();
        Ok(dinic_max_flow_into(
            view,
            source,
            sink,
            None,
            &mut self.arena,
        )?)
    }

    /// Computes maximum cardinality bipartite matching via Hopcroft-Karp.
    #[wasm_bindgen(js_name = bipartiteMatching)]
    pub fn bipartite_matching(
        &mut self,
        n_left: usize,
        n_right: usize,
        row_ptr: &[usize],
        col_ind: &[usize],
        out_match_left: &mut [usize],
        out_match_right: &mut [usize],
    ) -> Result<usize, WasmSdkError> {
        self.check_bounds(n_left.max(n_right), col_ind.len())?;
        let view = CsrStructureView::try_new(n_left, n_right, row_ptr, col_ind)
            .map_err(engine_graph::GraphError::from)?;
        self.arena.reset();
        Ok(bipartite_matching_into(
            view,
            out_match_left,
            out_match_right,
            &mut self.arena,
        )?)
    }

    /// Computes strongly connected components in linear $O(|V| + |E|)$ time via sparse Tarjan SCC.
    #[wasm_bindgen(js_name = sparseTarjanScc)]
    pub fn sparse_tarjan_scc(
        &mut self,
        num_nodes: usize,
        row_ptr: &[usize],
        col_ind: &[usize],
        out_comp: &mut [usize],
    ) -> Result<usize, WasmSdkError> {
        self.check_bounds(num_nodes, col_ind.len())?;
        let view = CsrStructureView::try_new(num_nodes, num_nodes, row_ptr, col_ind)
            .map_err(engine_graph::GraphError::from)?;
        self.arena.reset();
        Ok(sparse_tarjan_scc_into(view, out_comp, &mut self.arena)?)
    }

    /// Computes a topological ordering of a DAG via Kahn's algorithm.
    #[wasm_bindgen(js_name = topologicalSort)]
    pub fn topological_sort(
        &mut self,
        num_nodes: usize,
        row_ptr: &[usize],
        col_ind: &[usize],
        out_order: &mut [usize],
    ) -> Result<(), WasmSdkError> {
        self.check_bounds(num_nodes, col_ind.len())?;
        let view = CsrStructureView::try_new(num_nodes, num_nodes, row_ptr, col_ind)
            .map_err(engine_graph::GraphError::from)?;
        self.arena.reset();
        topological_sort_into(view, out_order, &mut self.arena)?;
        Ok(())
    }

    /// Computes Wasserman-Faust normalized unweighted closeness centrality for every vertex.
    #[wasm_bindgen(js_name = closenessCentrality)]
    pub fn closeness_centrality(
        &mut self,
        num_nodes: usize,
        row_ptr: &[usize],
        col_ind: &[usize],
        out_centrality: &mut [f64],
    ) -> Result<(), WasmSdkError> {
        self.check_bounds(num_nodes, col_ind.len())?;
        let view = CsrStructureView::try_new(num_nodes, num_nodes, row_ptr, col_ind)
            .map_err(engine_graph::GraphError::from)?;
        self.arena.reset();
        closeness_centrality_into(view, out_centrality, &mut self.arena)?;
        Ok(())
    }

    /// Computes exact unweighted geodesic diameter, returning `None` if disconnected.
    #[wasm_bindgen(js_name = graphDiameter)]
    pub fn graph_diameter(
        &mut self,
        num_nodes: usize,
        row_ptr: &[usize],
        col_ind: &[usize],
    ) -> Result<Option<usize>, WasmSdkError> {
        self.check_bounds(num_nodes, col_ind.len())?;
        let view = CsrStructureView::try_new(num_nodes, num_nodes, row_ptr, col_ind)
            .map_err(engine_graph::GraphError::from)?;
        self.arena.reset();
        Ok(graph_diameter_into(view, &mut self.arena)?)
    }

    /// Computes exact unweighted Brandes betweenness centrality in $O(|V||E|)$ time.
    #[wasm_bindgen(js_name = brandesBetweennessUnweighted)]
    pub fn brandes_betweenness_unweighted(
        &mut self,
        num_nodes: usize,
        row_ptr: &[usize],
        col_ind: &[usize],
        undirected: bool,
        normalized: bool,
        out_centrality: &mut [f64],
    ) -> Result<(), WasmSdkError> {
        self.check_bounds(num_nodes, col_ind.len())?;
        let view = CsrStructureView::try_new(num_nodes, num_nodes, row_ptr, col_ind)
            .map_err(engine_graph::GraphError::from)?;
        self.arena.reset();
        brandes_betweenness_unweighted_into(
            view,
            undirected,
            normalized,
            out_centrality,
            &mut self.arena,
        )?;
        Ok(())
    }

    /// Computes power-iteration PageRank with dangling-node redistribution, returning iterations run.
    #[wasm_bindgen(js_name = pagerank)]
    #[allow(clippy::too_many_arguments)]
    pub fn pagerank(
        &mut self,
        num_nodes: usize,
        row_ptr: &[usize],
        col_ind: &[usize],
        damping: f64,
        max_iters: usize,
        tol: f64,
        out_ranks: &mut [f64],
    ) -> Result<usize, WasmSdkError> {
        self.check_bounds(num_nodes, col_ind.len())?;
        let view = CsrStructureView::try_new(num_nodes, num_nodes, row_ptr, col_ind)
            .map_err(engine_graph::GraphError::from)?;
        self.arena.reset();
        let report = pagerank_into(view, damping, tol, max_iters, out_ranks, &mut self.arena)?;
        Ok(report.iterations)
    }

    fn check_bounds(&self, num_nodes: usize, num_edges: usize) -> Result<(), WasmSdkError> {
        if num_nodes > self.max_nodes {
            return Err(WasmSdkError::invalid_argument(
                "E_GRAPH_MAX_NODES",
                format!("num_nodes={num_nodes} exceeds max_nodes={}", self.max_nodes),
                self.max_nodes,
                num_nodes,
            ));
        }
        if num_edges > self.max_edges {
            return Err(WasmSdkError::invalid_argument(
                "E_GRAPH_MAX_EDGES",
                format!("num_edges={num_edges} exceeds max_edges={}", self.max_edges),
                self.max_edges,
                num_edges,
            ));
        }
        Ok(())
    }
}

fn required_workspace_bytes(max_nodes: usize, max_edges: usize) -> usize {
    let mut cap = 64usize;
    for candidate in [
        bfs_workspace_bytes(max_nodes),
        dfs_workspace_bytes(max_nodes),
        dijkstra_workspace_bytes(max_nodes),
        bellman_ford_workspace_bytes(max_nodes),
        dinic_workspace_bytes(max_nodes, max_edges),
        bipartite_matching_workspace_bytes(max_nodes),
        sparse_tarjan_scc_workspace_bytes(max_nodes),
        topological_sort_workspace_bytes(max_nodes),
        closeness_diameter_workspace_bytes(max_nodes),
        brandes_unweighted_workspace_bytes(max_nodes, max_edges),
        pagerank_workspace_bytes(max_nodes),
    ] {
        cap = cap.max(candidate);
    }
    cap
}

#[cfg(test)]
#[path = "graph_tests.rs"]
mod tests;
