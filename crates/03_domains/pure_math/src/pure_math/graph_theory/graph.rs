// [cite:pure_combinatorics]
// Using petgraph for graph representations with zero-allocation CsrGraph export bridges.
use petgraph::Undirected;
use petgraph::graph::{Graph as PetgraphGraph, NodeIndex};
use petgraph::visit::EdgeRef;
pub use pure_combinatorics::{CombinatoricsError, CsrGraph, CsrHypergraph};

/// A wrapper around petgraph::Graph to represent an undirected graph.
/// The nodes (N) and edges (E) are generic.
pub struct Graph<N, E> {
    /// Value for `graph` (graph).
    pub graph: PetgraphGraph<N, E, Undirected>,
}

impl<N, E> Default for Graph<N, E> {
    #[verified_engine::verified]
    fn default() -> Self {
        Self::new()
    }
}

impl<N, E> Graph<N, E> {
    /// Creates a new empty graph.
    #[verified_engine::verified]
    pub fn new() -> Self {
        Graph {
            graph: PetgraphGraph::new_undirected(),
        }
    }

    /// Adds a node to the graph.
    #[verified_engine::verified]
    pub fn add_node(&mut self, weight: N) -> NodeIndex {
        self.graph.add_node(weight)
    }

    /// Adds an edge between two nodes.
    #[verified_engine::verified]
    pub fn add_edge(&mut self, a: NodeIndex, b: NodeIndex, weight: E) {
        self.graph.add_edge(a, b, weight);
    }

    /// Exports the simple undirected adjacency topology into sorted `(row_ptr, col_ind)` buffers
    /// suitable for `#![no_std]` [`CsrGraph::new`].
    #[verified_engine::verified]
    pub fn to_csr_buffers(&self) -> Result<(Vec<usize>, Vec<usize>), CombinatoricsError> {
        let n = self.graph.node_count();
        let edges: Vec<(usize, usize)> = self
            .graph
            .edge_references()
            .map(|e| (e.source().index(), e.target().index()))
            .collect();
        let mut row_ptr = vec![0usize; n + 1];
        let mut col_ind = vec![0usize; edges.len().saturating_mul(2)];
        let mut cursor = vec![0usize; n];
        let csr =
            CsrGraph::from_undirected_edges(n, &edges, &mut row_ptr, &mut col_ind, &mut cursor)?;
        let nnz = csr.nnz();
        col_ind.truncate(nnz);
        Ok((row_ptr, col_ind))
    }
}
