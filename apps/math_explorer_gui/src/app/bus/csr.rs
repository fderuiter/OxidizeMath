//! On-demand Compressed Sparse Row (CSR) adjacency view for [`super::SharedGraphSnapshot`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::payloads::SharedGraphSnapshot;

/// On-demand Compressed Sparse Row (CSR) adjacency view derived from [`SharedGraphSnapshot`].
#[derive(Debug, Clone, PartialEq)]
#[allow(dead_code)]
pub struct GraphCsrView {
    /// Authored CSR row offsets (`len == n + 1`; directed when `directed`, symmetric otherwise).
    pub row_ptr: Vec<usize>,
    /// Authored CSR column indices.
    pub col_idx: Vec<usize>,
    /// Authored CSR edge weights.
    pub weights: Vec<f64>,
    /// Symmetrized undirected CSR row offsets (`len == n + 1`).
    pub sym_row_ptr: Vec<usize>,
    /// Symmetrized undirected CSR column indices.
    pub sym_col_idx: Vec<usize>,
    /// Symmetrized undirected CSR edge weights.
    pub sym_weights: Vec<f64>,
    /// Canonical undirected edges `(u, v, weight)` with `u < v`.
    pub undirected_edges: Vec<(usize, usize, f64)>,
    /// Mean symmetric degree across active (`deg > 0`) nodes (`0.0` if edgeless).
    pub mean_active_degree: f64,
}

fn upsert_adj_edge(row: &mut Vec<(usize, f64)>, target: usize, weight: f64) {
    if let Some(existing) = row.iter_mut().find(|(v, _)| *v == target) {
        existing.1 = weight;
    } else {
        row.push((target, weight));
    }
}

fn pack_csr(n: usize, adj: &[Vec<(usize, f64)>]) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let total: usize = adj.iter().map(Vec::len).sum();
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(total);
    let mut weights = Vec::with_capacity(total);
    row_ptr.push(0);
    for row in adj.iter().take(n) {
        for &(v, w) in row {
            col_idx.push(v);
            weights.push(w);
        }
        row_ptr.push(col_idx.len());
    }
    (row_ptr, col_idx, weights)
}

impl SharedGraphSnapshot {
    /// Computes an on-demand Compressed Sparse Row (CSR) adjacency view over this snapshot.
    #[allow(dead_code)]
    #[must_use]
    pub fn csr_view(&self) -> GraphCsrView {
        let n = self.node_ids.len();
        let mut authored_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut sym_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for &(u, v, w) in &self.edges {
            if u < n && v < n && u != v && w.is_finite() {
                upsert_adj_edge(&mut authored_adj[u], v, w);
                if !self.directed {
                    upsert_adj_edge(&mut authored_adj[v], u, w);
                }
                upsert_adj_edge(&mut sym_adj[u], v, w);
                upsert_adj_edge(&mut sym_adj[v], u, w);
            }
        }
        for row in &mut authored_adj {
            row.sort_by_key(|&(v, _)| v);
        }
        for row in &mut sym_adj {
            row.sort_by_key(|&(v, _)| v);
        }
        let (row_ptr, col_idx, weights) = pack_csr(n, &authored_adj);
        let (sym_row_ptr, sym_col_idx, sym_weights) = pack_csr(n, &sym_adj);
        let mut undirected_edges = Vec::new();
        let mut active_nodes = 0usize;
        let mut deg_sum = 0usize;
        for (u, row) in sym_adj.iter().enumerate() {
            if !row.is_empty() {
                active_nodes += 1;
                deg_sum += row.len();
            }
            for &(v, w) in row {
                if u < v {
                    undirected_edges.push((u, v, w));
                }
            }
        }
        let mean_active_degree = if active_nodes > 0 {
            (deg_sum as f64) / (active_nodes as f64)
        } else {
            0.0
        };
        GraphCsrView {
            row_ptr,
            col_idx,
            weights,
            sym_row_ptr,
            sym_col_idx,
            sym_weights,
            undirected_edges,
            mean_active_degree,
        }
    }
}
