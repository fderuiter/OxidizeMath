// [cite:engine_graph]
//! Zero-allocation `#![no_std]` network flow and bipartite matching solvers:
//! Dinic blocking-flow maximum flow, successive shortest-augmenting-path min-cost max-flow
//! with Johnson potentials, and Hopcroft-Karp bipartite cardinality matching.

mod dinic;
mod matching;
mod min_cost_flow;

pub use dinic::{dinic_max_flow_into, dinic_workspace_bytes};
pub use matching::{bipartite_matching_into, bipartite_matching_workspace_bytes};
pub use min_cost_flow::{MinCostFlowResult, min_cost_flow_workspace_bytes, min_cost_max_flow_into};
