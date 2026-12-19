use super::{NetworkEpidemicModel, NodeState, canonical_edges_from_adjacency};

/// Validation errors raised when constructing or mutating a [`NetworkEpidemicModel`].
#[derive(Debug, Clone, PartialEq, Eq, math_diagnostics::Diagnostic)]
pub enum NetworkModelError {
    /// Configured vertex count was zero or omitted.
    InvalidNodeCount,
    /// Transmission rate $\beta$ or recovery rate $\gamma$ was negative.
    InvalidParameters,
    /// Provided initial `states` slice length differed from `num_nodes`.
    StateMismatch,
    /// Provided 2D `positions` slice length differed from `num_nodes`.
    PositionMismatch,
    /// Adjacency list length differed from `num_nodes` or referenced an out-of-bounds vertex.
    AdjacencyMismatch,
    /// Node index exceeds the model's `num_nodes`.
    InvalidNodeIndex,
    /// Edge endpoints are out of bounds or not connected in the contact graph.
    InvalidEdge,
    /// Attempted to vaccinate a node that is already infected or recovered.
    InvalidIntervention,
}

impl std::fmt::Display for NetworkModelError {
    #[verified_engine::verified]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidNodeCount => write!(f, "Number of nodes must be greater than zero"),
            Self::InvalidParameters => write!(f, "Beta and gamma parameters must be non-negative"),
            Self::StateMismatch => write!(f, "States vector length must match num_nodes"),
            Self::PositionMismatch => write!(f, "Positions vector length must match num_nodes"),
            Self::AdjacencyMismatch => write!(f, "Adjacency list length must match num_nodes"),
            Self::InvalidNodeIndex => write!(f, "Node index is out of bounds"),
            Self::InvalidEdge => write!(f, "Edge does not exist in contact adjacency graph"),
            Self::InvalidIntervention => {
                write!(f, "Cannot vaccinate an infected or recovered node")
            }
        }
    }
}

impl std::error::Error for NetworkModelError {}

/// Fluent builder for validated [`NetworkEpidemicModel`] instances.
pub struct NetworkEpidemicModelBuilder {
    num_nodes: Option<usize>,
    beta: Option<f64>,
    gamma: Option<f64>,
    states: Option<Vec<NodeState>>,
    positions: Option<Vec<[f32; 2]>>,
    adjacency: Option<Vec<Vec<usize>>>,
}

impl Default for NetworkEpidemicModelBuilder {
    #[verified_engine::verified]
    fn default() -> Self {
        Self::new()
    }
}

impl NetworkEpidemicModelBuilder {
    /// Creates an empty builder with unset node count, rates, and graph buffers.
    #[verified_engine::verified]
    pub fn new() -> Self {
        Self {
            num_nodes: None,
            beta: None,
            gamma: None,
            states: None,
            positions: None,
            adjacency: None,
        }
    }

    /// Sets the number of vertices $N \ge 1$ in the contact graph.
    #[verified_engine::verified]
    pub fn num_nodes(mut self, num: usize) -> Self {
        self.num_nodes = Some(num);
        self
    }

    /// Sets the per-edge transmission probability $\beta$ and recovery probability $\gamma$.
    #[verified_engine::verified]
    pub fn parameters(mut self, beta: f64, gamma: f64) -> Self {
        self.beta = Some(beta);
        self.gamma = Some(gamma);
        self
    }

    /// Overrides the initial per-vertex compartmental states.
    #[verified_engine::verified]
    pub fn states(mut self, states: Vec<NodeState>) -> Self {
        self.states = Some(states);
        self
    }

    /// Overrides the 2D layout coordinates `[x, y]` for each vertex.
    #[verified_engine::verified]
    pub fn positions(mut self, positions: Vec<[f32; 2]>) -> Self {
        self.positions = Some(positions);
        self
    }

    /// Overrides the neighbor adjacency lists for each vertex.
    #[verified_engine::verified]
    pub fn adjacency(mut self, adjacency: Vec<Vec<usize>>) -> Self {
        self.adjacency = Some(adjacency);
        self
    }

    /// Populates the contact network adjacency list from CSR `(row_ptr, col_idx)` slices
    /// via `engine_graph::CsrStructureView` and `engine_graph::CsrGraph`.
    ///
    /// # Errors
    /// Returns [`NetworkModelError::AdjacencyMismatch`] if CSR indices or row bounds are invalid.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn csr_adjacency(
        self,
        row_ptr: &[usize],
        col_idx: &[usize],
    ) -> Result<Self, NetworkModelError> {
        let num_nodes = self.num_nodes.ok_or(NetworkModelError::InvalidNodeCount)?;
        let view = engine_graph::CsrStructureView::try_new(num_nodes, num_nodes, row_ptr, col_idx)
            .map_err(|_| NetworkModelError::AdjacencyMismatch)?;
        let mut edges = Vec::with_capacity(col_idx.len());
        for u in 0..num_nodes {
            for &v in view.row_cols(u) {
                if u != v {
                    edges.push((u, v));
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        let csr: engine_graph::CsrGraph<f64> =
            engine_graph::build_unweighted_csr(num_nodes, &edges, false)
                .map_err(|_| NetworkModelError::AdjacencyMismatch)?;
        let adj = (0..num_nodes)
            .map(|u| csr.as_structure_view().row_cols(u).to_vec())
            .collect();
        Ok(self.adjacency(adj))
    }

    /// Validates dimensions and parameters and constructs a [`NetworkEpidemicModel`].
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn build(self) -> Result<NetworkEpidemicModel, NetworkModelError> {
        let num_nodes = self.num_nodes.ok_or(NetworkModelError::InvalidNodeCount)?;
        let beta = self.beta.unwrap_or(0.0);
        let gamma = self.gamma.unwrap_or(0.0);

        if num_nodes == 0 {
            return Err(NetworkModelError::InvalidNodeCount);
        }
        if !beta.is_finite() || !gamma.is_finite() || beta < 0.0 || gamma < 0.0 {
            return Err(NetworkModelError::InvalidParameters);
        }

        let states = self
            .states
            .unwrap_or_else(|| vec![NodeState::Susceptible; num_nodes]);
        if states.len() != num_nodes {
            return Err(NetworkModelError::StateMismatch);
        }

        let positions = self
            .positions
            .unwrap_or_else(|| vec![[0.0, 0.0]; num_nodes]);
        if positions.len() != num_nodes {
            return Err(NetworkModelError::PositionMismatch);
        }

        let adjacency = self.adjacency.unwrap_or_else(|| vec![vec![]; num_nodes]);
        if adjacency.len() != num_nodes
            || adjacency.iter().any(|n| n.iter().any(|&v| v >= num_nodes))
        {
            return Err(NetworkModelError::AdjacencyMismatch);
        }

        let scratch_states = states.clone();
        let edge_quarantined = adjacency.iter().map(|n| vec![false; n.len()]).collect();
        let edges = canonical_edges_from_adjacency(num_nodes, &adjacency);
        let patient_zero = states.iter().position(|&s| s == NodeState::Infected);

        Ok(NetworkEpidemicModel {
            num_nodes,
            states,
            scratch_states,
            positions,
            adjacency,
            edge_quarantined,
            edges,
            patient_zero,
            beta,
            gamma,
        })
    }
}
