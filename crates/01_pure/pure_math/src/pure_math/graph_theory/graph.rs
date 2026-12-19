//! Native `engine_graph`-backed graph containers and traversal traits (no `petgraph` dependency).
// [cite:graph_parameters_rust]

use engine_graph::CsrStructureView;

/// Compact vertex identifier matching zero-based CSR row indices.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeIndex(usize);

impl NodeIndex {
    /// Creates a [`NodeIndex`] from a zero-based vertex index.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub const fn new(index: usize) -> Self {
        Self(index)
    }
    /// Returns the underlying zero-based vertex index.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub const fn index(self) -> usize {
        self.0
    }
}

impl From<usize> for NodeIndex {
    #[inline]
    #[verified_engine::verified]
    fn from(index: usize) -> Self {
        Self(index)
    }
}

/// Compact edge identifier indexing into a graph's edge list.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EdgeIndex(usize);

impl EdgeIndex {
    /// Creates an [`EdgeIndex`] from a zero-based edge index.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub const fn new(index: usize) -> Self {
        Self(index)
    }
    /// Returns the underlying zero-based edge index.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Marker type for directed graphs.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Directed;

/// Marker type for undirected graphs.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Undirected;

/// Associated node and edge weight types for a graph.
pub trait Data {
    /// Vertex payload type.
    type NodeWeight;
    /// Edge weight type.
    type EdgeWeight;
}

/// Graph types exposing a canonical vertex identifier type.
pub trait Visitable: Copy {
    /// Vertex identifier type.
    type NodeId: Copy + Eq;
}

/// Borrowed reference to a graph edge.
pub trait EdgeRef: Copy {
    /// Vertex identifier type.
    type NodeId: Copy + Eq;
    /// Edge identifier type.
    type EdgeId: Copy + Eq;
    /// Edge weight type.
    type Weight;
    /// Source vertex of the edge.
    fn source(&self) -> Self::NodeId;
    /// Target vertex of the edge.
    fn target(&self) -> Self::NodeId;
    /// Borrowed edge weight.
    fn weight(&self) -> &Self::Weight;
    /// Unique edge identifier.
    fn id(&self) -> Self::EdgeId;
}

/// Iterator access to all vertex identifiers in a graph.
pub trait IntoNodeIdentifiers: Visitable {
    /// Iterator yielding every vertex identifier.
    type NodeIdentifiers: Iterator<Item = Self::NodeId>;
    /// Returns an iterator over all vertex identifiers.
    fn node_identifiers(self) -> Self::NodeIdentifiers;
}

/// Iterator access to all edges in a graph.
pub trait IntoEdgeReferences: Data + Visitable {
    /// Borrowed edge reference type.
    type EdgeRef: EdgeRef<NodeId = Self::NodeId, Weight = Self::EdgeWeight>;
    /// Iterator over all edge references.
    type EdgeReferences: Iterator<Item = Self::EdgeRef>;
    /// Returns an iterator over all edges in the graph.
    fn edge_references(self) -> Self::EdgeReferences;
}

/// Iterator access to outgoing/incident edges of a single vertex.
pub trait IntoEdges: IntoEdgeReferences {
    /// Iterator over edges incident to a vertex.
    type Edges: Iterator<Item = Self::EdgeRef>;
    /// Returns an iterator over edges leaving `a`.
    fn edges(self, a: Self::NodeId) -> Self::Edges;
}

/// Borrowed edge reference returned by [`AdjGraph`] and [`Graph`].
#[derive(Debug)]
pub struct EdgeReference<'a, E> {
    source: NodeIndex,
    target: NodeIndex,
    id: EdgeIndex,
    weight: &'a E,
}

impl<E> Copy for EdgeReference<'_, E> {}

impl<E> Clone for EdgeReference<'_, E> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<E> EdgeRef for EdgeReference<'_, E> {
    type NodeId = NodeIndex;
    type EdgeId = EdgeIndex;
    type Weight = E;
    #[inline]
    fn source(&self) -> NodeIndex {
        self.source
    }
    #[inline]
    fn target(&self) -> NodeIndex {
        self.target
    }
    #[inline]
    fn weight(&self) -> &E {
        self.weight
    }
    #[inline]
    fn id(&self) -> EdgeIndex {
        self.id
    }
}

/// Native adjacency-list + synchronized CSR graph container.
///
/// Maintains a zero-copy [`CsrStructureView`] synchronized on mutation so `#[verified]`
/// `engine_graph` solvers execute with zero dynamic heap allocations on `&AdjGraph`.
#[derive(Clone, Debug)]
pub struct AdjGraph<N, E, const DIRECTED: bool> {
    nodes: Vec<N>,
    edges: Vec<(usize, usize, E)>,
    adj: Vec<Vec<(usize, usize)>>,
    csr_row_ptr: Vec<usize>,
    csr_col_ind: Vec<usize>,
}

/// Native directed graph container.
pub type DiGraph<N, E> = AdjGraph<N, E, true>;

/// Native undirected graph container.
pub type UnGraph<N, E> = AdjGraph<N, E, false>;

impl<N, E, const DIRECTED: bool> Default for AdjGraph<N, E, DIRECTED> {
    #[verified_engine::verified]
    fn default() -> Self {
        Self::new()
    }
}

impl<N, E, const DIRECTED: bool> AdjGraph<N, E, DIRECTED> {
    /// Creates an empty graph.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            edges: Vec::new(),
            adj: Vec::new(),
            csr_row_ptr: vec![0],
            csr_col_ind: Vec::new(),
        }
    }

    /// Creates an empty undirected graph (alias matching `UnGraph::new_undirected`).
    #[must_use]
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new_undirected() -> Self {
        Self::new()
    }

    /// Adds a vertex with payload `weight` and returns its [`NodeIndex`].
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn add_node(&mut self, weight: N) -> NodeIndex {
        let idx = self.nodes.len();
        self.nodes.push(weight);
        self.adj.push(Vec::new());
        let tail = self.csr_col_ind.len();
        self.csr_row_ptr.push(tail);
        NodeIndex::new(idx)
    }

    /// Adds an edge between `a` and `b` with payload `weight`.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn add_edge(&mut self, a: NodeIndex, b: NodeIndex, weight: E) -> EdgeIndex {
        let u = a.index();
        let v = b.index();
        let edge_idx = self.edges.len();
        self.edges.push((u, v, weight));
        if u < self.adj.len() && v < self.adj.len() {
            self.adj[u].push((v, edge_idx));
            if !DIRECTED && u != v {
                self.adj[v].push((u, edge_idx));
            }
            self.rebuild_csr_structure();
        }
        EdgeIndex::new(edge_idx)
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn rebuild_csr_structure(&mut self) {
        let n = self.nodes.len();
        self.csr_row_ptr.clear();
        self.csr_row_ptr.reserve(n + 1);
        self.csr_col_ind.clear();
        let mut offset = 0usize;
        self.csr_row_ptr.push(0);
        for nbrs in &self.adj {
            for &(v, _) in nbrs {
                self.csr_col_ind.push(v);
            }
            offset += nbrs.len();
            self.csr_row_ptr.push(offset);
        }
    }

    /// Returns a zero-copy [`CsrStructureView`] over this graph's adjacency structure.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn csr_structure_view(&self) -> CsrStructureView<'_> {
        let n = self.nodes.len();
        CsrStructureView::try_new(n, n, &self.csr_row_ptr, &self.csr_col_ind)
            .expect("AdjGraph maintains valid CSR invariants")
    }

    /// Returns the number of vertices in the graph.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the number of edges in the graph.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Returns a reference to the payload of vertex `a`, if in bounds.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn node_weight(&self, a: NodeIndex) -> Option<&N> {
        self.nodes.get(a.index())
    }

    /// Returns a mutable reference to the payload of vertex `a`, if in bounds.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn node_weight_mut(&mut self, a: NodeIndex) -> Option<&mut N> {
        self.nodes.get_mut(a.index())
    }

    /// Iterates over all vertex indices `0..node_count()`.
    #[inline]
    pub fn node_indices(&self) -> impl Iterator<Item = NodeIndex> + '_ {
        (0..self.nodes.len()).map(NodeIndex::new)
    }

    /// Iterates over neighbors of vertex `a`.
    #[inline]
    pub fn neighbors(&self, a: NodeIndex) -> impl Iterator<Item = NodeIndex> + '_ {
        self.adj
            .get(a.index())
            .into_iter()
            .flat_map(|nbrs| nbrs.iter().map(|&(v, _)| NodeIndex::new(v)))
    }

    /// Returns `true` if an edge connects `a` to `b`.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn contains_edge(&self, a: NodeIndex, b: NodeIndex) -> bool {
        let target = b.index();
        self.adj
            .get(a.index())
            .is_some_and(|nbrs| nbrs.iter().any(|&(v, _)| v == target))
    }

    /// Iterates over all stored edge references.
    #[inline]
    pub fn edge_references(&self) -> EdgeReferencesIter<'_, E> {
        EdgeReferencesIter {
            edges: &self.edges,
            pos: 0,
        }
    }

    /// Iterates over outgoing/incident edge references of vertex `a`.
    #[inline]
    pub fn edges(&self, a: NodeIndex) -> OutgoingEdgesIter<'_, E> {
        let nbrs = self.adj.get(a.index()).map_or(&[][..], Vec::as_slice);
        OutgoingEdgesIter {
            source: a,
            nbrs,
            edges: &self.edges,
            pos: 0,
        }
    }
}

impl<N, E, const DIRECTED: bool> Data for &AdjGraph<N, E, DIRECTED> {
    type NodeWeight = N;
    type EdgeWeight = E;
}

impl<N, E, const DIRECTED: bool> Visitable for &AdjGraph<N, E, DIRECTED> {
    type NodeId = NodeIndex;
}

impl<N, E, const DIRECTED: bool> IntoNodeIdentifiers for &AdjGraph<N, E, DIRECTED> {
    type NodeIdentifiers = std::iter::Map<std::ops::Range<usize>, fn(usize) -> NodeIndex>;

    fn node_identifiers(self) -> Self::NodeIdentifiers {
        (0..self.nodes.len()).map(NodeIndex::new)
    }
}

/// Iterator over all edge references of an [`AdjGraph`].
pub struct EdgeReferencesIter<'a, E> {
    edges: &'a [(usize, usize, E)],
    pos: usize,
}

impl<'a, E> Iterator for EdgeReferencesIter<'a, E> {
    type Item = EdgeReference<'a, E>;

    fn next(&mut self) -> Option<Self::Item> {
        let (u, v, w) = self.edges.get(self.pos)?;
        let idx = self.pos;
        self.pos += 1;
        Some(EdgeReference {
            source: NodeIndex::new(*u),
            target: NodeIndex::new(*v),
            id: EdgeIndex::new(idx),
            weight: w,
        })
    }
}

/// Iterator over outgoing/incident edges of a vertex in an [`AdjGraph`].
pub struct OutgoingEdgesIter<'a, E> {
    source: NodeIndex,
    nbrs: &'a [(usize, usize)],
    edges: &'a [(usize, usize, E)],
    pos: usize,
}

impl<'a, E> Iterator for OutgoingEdgesIter<'a, E> {
    type Item = EdgeReference<'a, E>;

    fn next(&mut self) -> Option<Self::Item> {
        let &(v, edge_idx) = self.nbrs.get(self.pos)?;
        self.pos += 1;
        Some(EdgeReference {
            source: self.source,
            target: NodeIndex::new(v),
            id: EdgeIndex::new(edge_idx),
            weight: &self.edges[edge_idx].2,
        })
    }
}

impl<'a, N, E, const DIRECTED: bool> IntoEdgeReferences for &'a AdjGraph<N, E, DIRECTED> {
    type EdgeRef = EdgeReference<'a, E>;
    type EdgeReferences = EdgeReferencesIter<'a, E>;

    fn edge_references(self) -> Self::EdgeReferences {
        AdjGraph::edge_references(self)
    }
}

impl<'a, N, E, const DIRECTED: bool> IntoEdges for &'a AdjGraph<N, E, DIRECTED> {
    type Edges = OutgoingEdgesIter<'a, E>;

    fn edges(self, a: NodeIndex) -> Self::Edges {
        AdjGraph::edges(self, a)
    }
}

/// An undirected graph backed by [`UnGraph`] and synchronized `engine_graph` CSR views.
pub struct Graph<N, E> {
    /// Underlying native undirected graph storage.
    pub graph: UnGraph<N, E>,
}

impl<N, E> Default for Graph<N, E> {
    #[verified_engine::verified]
    fn default() -> Self {
        Self::new()
    }
}

impl<N, E> Graph<N, E> {
    /// Creates a new empty undirected graph.
    #[verified_engine::verified]
    pub fn new() -> Self {
        Graph {
            graph: UnGraph::new_undirected(),
        }
    }

    /// Adds a node to the graph and returns its [`NodeIndex`].
    #[verified_engine::verified]
    pub fn add_node(&mut self, weight: N) -> NodeIndex {
        self.graph.add_node(weight)
    }

    /// Adds an undirected edge between two nodes.
    #[verified_engine::verified]
    pub fn add_edge(&mut self, a: NodeIndex, b: NodeIndex, weight: E) {
        self.graph.add_edge(a, b, weight);
    }

    /// Returns a zero-copy [`CsrStructureView`] over this graph's adjacency structure.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn csr_structure_view(&self) -> CsrStructureView<'_> {
        self.graph.csr_structure_view()
    }
}

impl<N, E> Data for &Graph<N, E> {
    type NodeWeight = N;
    type EdgeWeight = E;
}

impl<N, E> Visitable for &Graph<N, E> {
    type NodeId = NodeIndex;
}

impl<N, E> IntoNodeIdentifiers for &Graph<N, E> {
    type NodeIdentifiers = std::iter::Map<std::ops::Range<usize>, fn(usize) -> NodeIndex>;

    fn node_identifiers(self) -> Self::NodeIdentifiers {
        (&self.graph).node_identifiers()
    }
}

impl<'a, N, E> IntoEdgeReferences for &'a Graph<N, E> {
    type EdgeRef = EdgeReference<'a, E>;
    type EdgeReferences = EdgeReferencesIter<'a, E>;

    fn edge_references(self) -> Self::EdgeReferences {
        self.graph.edge_references()
    }
}

impl<'a, N, E> IntoEdges for &'a Graph<N, E> {
    type Edges = OutgoingEdgesIter<'a, E>;

    fn edges(self, a: NodeIndex) -> Self::Edges {
        self.graph.edges(a)
    }
}
