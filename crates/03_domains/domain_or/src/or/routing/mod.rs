// [cite:or]
//! Vehicle routing solvers: exact Held-Karp TSP, Clarke-Wright CVRP with 2-opt/relocate, and Solomon VRPTW.

mod cvrp;
mod tsp;
mod vrptw;

pub use cvrp::{CvrpSummary, solve_cvrp_savings, solve_cvrp_savings_in_place};
pub use tsp::{
    HELD_KARP_MAX_NODES, improve_tour_2opt_in_place, solve_tsp_held_karp,
    solve_tsp_held_karp_in_place, tsp_held_karp_scratch_bytes,
};
pub use vrptw::{VrptwCustomer, VrptwSummary, solve_vrptw_solomon, solve_vrptw_solomon_in_place};

/// Optimal or heuristic Hamiltonian tour returned by TSP solvers.
#[derive(Clone, Debug, PartialEq)]
pub struct TspSolution {
    /// Ordered vertex sequence starting at node `0` (implicitly returning to `0`).
    pub tour: Vec<usize>,
    /// Total closed-tour travel cost.
    pub total_cost: f64,
}

/// Capacitated Vehicle Routing Problem (CVRP) solution containing depot-to-depot customer routes.
#[derive(Clone, Debug, PartialEq)]
pub struct CvrpSolution {
    /// Customer sequences per vehicle route (excluding leading/trailing depot `0`).
    pub routes: Vec<Vec<usize>>,
    /// Total travel distance/cost across all vehicle routes.
    pub total_cost: f64,
}

/// Vehicle Routing Problem with Time Windows (VRPTW) solution.
#[derive(Clone, Debug, PartialEq)]
pub struct VrptwSolution {
    /// Customer sequences per vehicle route (excluding leading/trailing depot `0`).
    pub routes: Vec<Vec<usize>>,
    /// Total travel distance/cost across all vehicle routes.
    pub total_cost: f64,
}

pub(crate) fn validate_distance_matrix(
    n: usize,
    dist: &[f64],
    min_nodes: usize,
    max_nodes: usize,
) -> Result<(), crate::error::RoutingError> {
    use crate::error::RoutingError;
    if n < min_nodes || n > max_nodes {
        return Err(RoutingError::InvalidNodeCount {
            count: n,
            min: min_nodes,
            max: max_nodes,
        });
    }
    let expected = n.checked_mul(n).ok_or(RoutingError::DimensionMismatch {
        expected: usize::MAX,
        actual: dist.len(),
    })?;
    if dist.len() != expected {
        return Err(RoutingError::DimensionMismatch {
            expected,
            actual: dist.len(),
        });
    }
    for &d in dist {
        if !d.is_finite() || d < 0.0 {
            return Err(RoutingError::InvalidParameter {
                name: "dist",
                value: d,
            });
        }
    }
    Ok(())
}
