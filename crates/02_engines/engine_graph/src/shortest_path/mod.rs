// [cite:engine_graph]
//! Zero-allocation `#![no_std]` shortest-path solvers: Dijkstra, Bellman-Ford, A\*, and All-Pairs
//! Shortest Paths (Floyd-Warshall and multi-source Dijkstra).

mod apsp;
mod astar;
mod bellman_ford;
mod dijkstra;

pub use apsp::{
    apsp_dijkstra_into, apsp_dijkstra_workspace_bytes, apsp_floyd_warshall_into,
    apsp_floyd_warshall_workspace_bytes,
};
pub use astar::{astar_into, astar_workspace_bytes};
pub use bellman_ford::{bellman_ford_into, bellman_ford_workspace_bytes};
pub use dijkstra::{dijkstra_into, dijkstra_workspace_bytes};

use crate::error::GraphError;

/// Validates that all edge weights in a weighted CSR view are finite and non-negative.
#[inline]
pub(crate) fn validate_non_negative_weights(weights: &[f64]) -> Result<(), GraphError> {
    for &w in weights {
        if !w.is_finite() || w < 0.0 {
            return Err(GraphError::NegativeWeight { weight: w });
        }
    }
    Ok(())
}

/// Validates that all edge weights in a weighted CSR view are finite (may be negative).
#[inline]
pub(crate) fn validate_finite_weights(weights: &[f64]) -> Result<(), GraphError> {
    for &w in weights {
        if !w.is_finite() {
            return Err(GraphError::NegativeWeight { weight: w });
        }
    }
    Ok(())
}
