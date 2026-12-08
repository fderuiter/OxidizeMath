// [cite:or]
//! Network optimization solvers: Hungarian assignment, CSR min-cost flow, 0-1 knapsack, and 1-swap facility location.

mod assignment;
mod facility;
mod knapsack;
mod min_cost_flow;

pub use assignment::{solve_hungarian_assignment, solve_hungarian_assignment_in_place};
pub use facility::{solve_facility_location_1swap, solve_facility_location_1swap_in_place};
pub use knapsack::{solve_knapsack_01, solve_knapsack_01_in_place};
pub use min_cost_flow::{
    MinCostFlowArc, MinCostFlowSummary, solve_min_cost_flow, solve_min_cost_flow_in_place,
};

/// Optimal bipartite linear assignment solution.
#[derive(Clone, Debug, PartialEq)]
pub struct AssignmentSolution {
    /// Assigned column index for each row (`assignment[row] = col`).
    pub assignment: Vec<usize>,
    /// Minimum total assignment cost.
    pub total_cost: f64,
}

/// Minimum-cost flow solution with net flow per input arc.
#[derive(Clone, Debug, PartialEq)]
pub struct MinCostFlowSolution {
    /// Total flow routed from `source` to `sink`.
    pub total_flow: f64,
    /// Minimum total routing cost for `total_flow`.
    pub total_cost: f64,
    /// Flow routed on each input arc.
    pub arc_flows: Vec<f64>,
}

/// Exact 0-1 knapsack selection solution.
#[derive(Clone, Debug, PartialEq)]
pub struct KnapsackSolution {
    /// Selected item indices in ascending order.
    pub selected_items: Vec<usize>,
    /// Total weight of selected items.
    pub total_weight: usize,
    /// Maximum achievable total value.
    pub total_value: f64,
}

/// Uncapacitated facility location solution.
#[derive(Clone, Debug, PartialEq)]
pub struct FacilityLocationSolution {
    /// Boolean mask of opened facilities (`len == num_facilities`).
    pub open_facilities: Vec<bool>,
    /// Assigned open facility index for each customer (`len == num_customers`).
    pub customer_assignment: Vec<usize>,
    /// Total opening plus assignment cost.
    pub total_cost: f64,
}
