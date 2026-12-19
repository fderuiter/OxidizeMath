// [cite:engine_graph]
//! Zero-allocation `#![no_std]` network centrality and spectral graph invariants:
//! unweighted BFS closeness centrality and graph diameter, Brandes unweighted and weighted
//! betweenness centrality, power-iteration PageRank, and optional `linalg` graph Laplacian Fiedler spectra.

mod brandes;
mod closeness;
mod pagerank;
#[cfg(feature = "linalg")]
mod spectral;

pub use brandes::{
    brandes_betweenness_unweighted_into, brandes_betweenness_weighted_into,
    brandes_unweighted_workspace_bytes, brandes_weighted_workspace_bytes,
};
pub use closeness::{
    closeness_centrality_into, closeness_diameter_workspace_bytes, graph_diameter_into,
};
pub use pagerank::{PageRankReport, pagerank_into, pagerank_workspace_bytes};
#[cfg(feature = "linalg")]
pub use spectral::{FiedlerResult, laplacian_fiedler_into, laplacian_spectral_workspace_bytes};
