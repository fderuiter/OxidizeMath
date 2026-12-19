//! Predecessor-tree, Edmonds-Karp max-flow/min-cut, and Kruskal MST solvers for `AlgorithmVisualizerTool`.

use super::{Algorithm, AlgorithmVisualizerTool};
use oxidizemath::engine_graph::{
    bellman_ford_into, bellman_ford_workspace_bytes, bfs_into, bfs_workspace_bytes,
    build_directed_csr, build_unweighted_csr, dfs_into, dfs_workspace_bytes, dijkstra_into,
    dijkstra_workspace_bytes, NO_VERTEX,
};
use oxidizemath::math_memory::{OwnedByteArena, SolverWorkspace};
use oxidizemath::pure_math::graph_theory::{
    graph::NodeIndex,
    max_flow_min_cut::{max_flow_min_cut, AugmentingPathStep},
    minimum_spanning_tree::{minimum_spanning_tree, MstResult},
};
use std::collections::{HashMap, HashSet};

/// Cached visualization data for stepped Edmonds-Karp max-flow and `s-t` min-cut.
#[derive(Clone, Debug, Default)]
pub struct FlowVisualizationData {
    /// Total maximum `s -> t` flow value.
    pub max_flow: f64,
    /// Total capacity crossing the `s-t` minimum cut.
    pub min_cut_capacity: f64,
    /// Signed final flow per edge index.
    pub edge_flows: Vec<f64>,
    /// Original vertex IDs belonging to the source side `S` of the minimum cut.
    pub source_side_nodes: HashSet<usize>,
    /// Edge indices crossing between `S` and `T = V \ S`.
    pub cut_edge_indices: HashSet<usize>,
    /// Ordered augmenting-path steps (with node IDs mapped to tool node IDs).
    pub steps: Vec<AugmentingPathStep>,
    /// Cumulative flow per edge after each augmenting step `k` (`steps.len()` vectors).
    pub step_edge_flows: Vec<Vec<f64>>,
}

impl AlgorithmVisualizerTool {
    /// Computed shortest-path distance to `node_id` from `start_node`, if reachable.
    #[cfg(test)]
    #[must_use]
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    pub fn distance_to(&self, node_id: usize) -> Option<f64> {
        self.distances.get(&node_id).copied()
    }

    /// Latest validation/solver error banner recorded on `file_io`, if any.
    #[cfg(test)]
    #[must_use]
    pub fn last_error_status(&self) -> Option<&str> {
        self.file_io
            .last_status
            .as_ref()
            .and_then(|(msg, is_err, _)| (*is_err).then_some(msg.as_str()))
    }

    fn build_weighted_dense_edges(
        &mut self,
        id_to_dense: &HashMap<usize, usize>,
    ) -> Option<Vec<(usize, usize, f64)>> {
        let mut dense_edges =
            Vec::with_capacity(self.edges.len() * if self.directed { 1 } else { 2 });
        for &(u, v, w) in &self.edges {
            if let (Some(&du), Some(&dv)) = (id_to_dense.get(&u), id_to_dense.get(&v)) {
                if !w.is_finite() || (!self.directed && w < 0.0) {
                    let kind = if self.directed {
                        "directed"
                    } else {
                        "undirected"
                    };
                    self.file_io.set_status(
                        format!("Shortest path rejected on {kind} graph: invalid edge weight {w}"),
                        true,
                    );
                    return None;
                }
                dense_edges.push((du, dv, w));
                if !self.directed && du != dv {
                    dense_edges.push((dv, du, w));
                }
            }
        }
        Some(dense_edges)
    }

    pub(super) fn run_dijkstra_solver(&mut self, start_id: usize, _start_idx: NodeIndex) {
        let (sorted_ids, id_to_dense) = self.dense_node_mapping();
        let Some(&start_dense) = id_to_dense.get(&start_id) else {
            return;
        };
        let Some(dense_edges) = self.build_weighted_dense_edges(&id_to_dense) else {
            return;
        };
        let n = sorted_ids.len();
        let Ok(csr) = build_directed_csr(n, &dense_edges) else {
            self.file_io.set_status(
                "Shortest path rejected: invalid CSR topology".to_string(),
                true,
            );
            return;
        };
        let mut dist = vec![f64::INFINITY; n];
        let mut parent = vec![NO_VERTEX; n];
        let ws_bytes = dijkstra_workspace_bytes(n)
            .max(bellman_ford_workspace_bytes(n))
            .max(64);
        let mut arena = OwnedByteArena::with_capacity(ws_bytes);
        let solved = dijkstra_into(
            csr.as_view(),
            start_dense,
            &mut dist,
            &mut parent,
            &mut arena,
        )
        .or_else(|err| {
            if self.directed {
                arena.reset();
                bellman_ford_into(
                    csr.as_view(),
                    start_dense,
                    &mut dist,
                    &mut parent,
                    &mut arena,
                )
            } else {
                Err(err)
            }
        });
        if let Err(err) = solved {
            self.file_io
                .set_status(format!("Shortest path rejected: {err}"), true);
            return;
        }
        self.record_csr_shortest_path(&sorted_ids, &dist, &parent);
    }

    fn record_csr_shortest_path(&mut self, sorted_ids: &[usize], dist: &[f64], parent: &[usize]) {
        let mut dist_vec = Vec::new();
        for (dense_i, &id) in sorted_ids.iter().enumerate() {
            let d = dist[dense_i];
            if d.is_finite() {
                self.distances.insert(id, d);
                dist_vec.push((id, d));
                let p = parent[dense_i];
                if p != NO_VERTEX {
                    self.predecessors.insert(id, sorted_ids[p]);
                }
            }
        }
        dist_vec.sort_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        self.visit_order = dist_vec.into_iter().map(|(id, _)| id).collect();
        self.populate_tree_edge_steps();
    }

    pub(super) fn run_bfs_solver(&mut self, start_id: usize) {
        self.run_csr_traversal(start_id, true);
    }

    pub(super) fn run_dfs_solver(&mut self, start_id: usize) {
        self.run_csr_traversal(start_id, false);
    }

    fn run_csr_traversal(&mut self, start_id: usize, is_bfs: bool) {
        let (sorted_ids, id_to_dense) = self.dense_node_mapping();
        let Some(&start_dense) = id_to_dense.get(&start_id) else {
            return;
        };
        let n = sorted_ids.len();
        let mut dense_edges: Vec<(usize, usize)> = Vec::new();
        for &(u, v, _) in &self.edges {
            if u != v {
                if let (Some(&du), Some(&dv)) = (id_to_dense.get(&u), id_to_dense.get(&v)) {
                    dense_edges.push((du, dv));
                    if !self.directed {
                        dense_edges.push((dv, du));
                    }
                }
            }
        }
        dense_edges.sort_unstable();
        dense_edges.dedup();
        let Ok(csr) = build_unweighted_csr(n, &dense_edges, false) else {
            return;
        };
        let mut order = vec![0usize; n];
        let mut parent = vec![NO_VERTEX; n];
        let mut dist = vec![NO_VERTEX; n];
        let ws_bytes = if is_bfs {
            bfs_workspace_bytes(n)
        } else {
            dfs_workspace_bytes(n)
        };
        let mut arena = OwnedByteArena::with_capacity(ws_bytes.max(64));
        let visited_count = if is_bfs {
            bfs_into(
                csr.as_structure_view(),
                start_dense,
                &mut dist,
                &mut parent,
                &mut order,
                &mut arena,
            )
            .unwrap_or(0)
        } else {
            dfs_into(
                csr.as_structure_view(),
                start_dense,
                &mut order,
                &mut parent,
                &mut arena,
            )
            .unwrap_or(0)
        };
        for &dense_u in &order[..visited_count] {
            let id = sorted_ids[dense_u];
            self.visit_order.push(id);
            if parent[dense_u] != NO_VERTEX {
                self.predecessors.insert(id, sorted_ids[parent[dense_u]]);
            }
        }
        self.populate_tree_edge_steps();
    }

    pub(super) fn populate_tree_edge_steps(&mut self) {
        self.tree_edge_steps.clear();
        for (order_pos, &child) in self.visit_order.iter().enumerate() {
            let Some(&parent) = self.predecessors.get(&child) else {
                continue;
            };
            if let Some(edge_idx) = self.find_best_parent_edge(parent, child) {
                self.tree_edge_steps.insert(edge_idx, order_pos + 1);
            }
        }
    }

    fn find_best_parent_edge(&self, parent: usize, child: usize) -> Option<usize> {
        let expected_delta = match (self.distances.get(&parent), self.distances.get(&child)) {
            (Some(&dp), Some(&dc)) if self.selected_algorithm == Algorithm::Dijkstra => {
                Some(dc - dp)
            }
            _ => None,
        };
        let mut best: Option<(usize, f64)> = None;
        for (idx, &(u, v, w)) in self.edges.iter().enumerate() {
            let matches = if self.directed {
                u == parent && v == child
            } else {
                (u == parent && v == child) || (u == child && v == parent)
            };
            if !matches {
                continue;
            }
            let score = expected_delta.map_or(w, |delta| (w - delta).abs());
            if best.is_none_or(|(_, b_score)| score < b_score) {
                best = Some((idx, score));
            }
        }
        best.map(|(idx, _)| idx)
    }

    pub(super) fn run_max_flow_solver(&mut self, source_id: usize) {
        let Some(sink_id) = self.effective_sink_node(Some(source_id)) else {
            return;
        };
        let (sorted_ids, id_to_dense) = self.dense_node_mapping();
        let (Some(&s_dense), Some(&t_dense)) =
            (id_to_dense.get(&source_id), id_to_dense.get(&sink_id))
        else {
            return;
        };
        let dense_edges: Vec<(usize, usize, f64)> = self
            .edges
            .iter()
            .filter_map(|&(u, v, w)| {
                let &du = id_to_dense.get(&u)?;
                let &dv = id_to_dense.get(&v)?;
                Some((du, dv, w.max(0.0)))
            })
            .collect();
        if dense_edges.len() != self.edges.len() {
            return;
        }
        let Ok(res) = max_flow_min_cut(
            sorted_ids.len(),
            &dense_edges,
            s_dense,
            t_dense,
            self.directed,
        ) else {
            return;
        };
        self.store_flow_visualization(&sorted_ids, res);
    }

    fn store_flow_visualization(
        &mut self,
        sorted_ids: &[usize],
        res: oxidizemath::pure_math::graph_theory::max_flow_min_cut::MaxFlowMinCutResult,
    ) {
        let mut source_side_nodes = HashSet::new();
        for (dense_idx, &in_s) in res.source_side_mask.iter().enumerate() {
            if in_s {
                source_side_nodes.insert(sorted_ids[dense_idx]);
            }
        }
        let mut running_flows = vec![0.0; self.edges.len()];
        let mut step_edge_flows = Vec::with_capacity(res.steps.len());
        let mut mapped_steps = Vec::with_capacity(res.steps.len());
        for step in res.steps {
            let mapped_nodes: Vec<usize> = step.nodes.iter().map(|&d| sorted_ids[d]).collect();
            for (hop, &edge_idx) in step.edge_indices.iter().enumerate() {
                if edge_idx < self.edges.len() && hop + 1 < mapped_nodes.len() {
                    let from = mapped_nodes[hop];
                    let sign = if self.edges[edge_idx].0 == from {
                        1.0
                    } else {
                        -1.0
                    };
                    running_flows[edge_idx] += sign * step.bottleneck;
                }
            }
            step_edge_flows.push(running_flows.clone());
            mapped_steps.push(AugmentingPathStep {
                nodes: mapped_nodes,
                edge_indices: step.edge_indices,
                bottleneck: step.bottleneck,
                cumulative_flow: step.cumulative_flow,
            });
        }
        self.flow_data = Some(FlowVisualizationData {
            max_flow: res.max_flow,
            min_cut_capacity: res.min_cut_capacity,
            edge_flows: res.edge_flows,
            source_side_nodes,
            cut_edge_indices: res.cut_edge_indices.into_iter().collect(),
            steps: mapped_steps,
            step_edge_flows,
        });
    }

    pub(super) fn run_mst_solver(&mut self) {
        let (sorted_ids, id_to_dense) = self.dense_node_mapping();
        if sorted_ids.is_empty() {
            return;
        }
        let dense_edges: Vec<(usize, usize, f64)> = self
            .edges
            .iter()
            .filter_map(|&(u, v, w)| {
                let &du = id_to_dense.get(&u)?;
                let &dv = id_to_dense.get(&v)?;
                Some((du, dv, w))
            })
            .collect();
        if dense_edges.len() != self.edges.len() {
            return;
        }
        if let Ok(mut mst) = minimum_spanning_tree(sorted_ids.len(), &dense_edges) {
            for step in &mut mst.steps {
                step.u = sorted_ids[step.u];
                step.v = sorted_ids[step.v];
            }
            self.mst_data = Some(mst);
        }
    }

    fn dense_node_mapping(&self) -> (Vec<usize>, HashMap<usize, usize>) {
        let mut sorted_ids: Vec<usize> = self.node_positions.keys().copied().collect();
        sorted_ids.sort_unstable();
        let id_to_dense: HashMap<usize, usize> = sorted_ids
            .iter()
            .enumerate()
            .map(|(dense, &id)| (id, dense))
            .collect();
        (sorted_ids, id_to_dense)
    }
}

/// Re-export `MstResult` for parent module field typing.
pub(super) type StoredMstData = MstResult;

// [cite:graph_parameters_rust]
