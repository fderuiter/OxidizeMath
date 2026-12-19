// [cite:engine_graph]
//! Zero-allocation `#![no_std]` structural graph solvers: Kruskal MST, linear $O(|V| + |E|)$
//! sparse Tarjan SCC with condensation DAG, Kahn topological sort, Tarjan bridges, and DMP planarity testing.

mod mst;
mod planarity;
mod planarity_dmp;
mod scc;
mod topo_bridges;

pub use mst::{MstResult, kruskal_mst_into, kruskal_workspace_bytes};
pub use planarity::{is_planar_into, planarity_workspace_bytes};
pub use scc::{
    condensation_dag_into, condensation_dag_workspace_bytes, sparse_tarjan_scc_into,
    sparse_tarjan_scc_workspace_bytes,
};
pub use topo_bridges::{
    bridges_workspace_bytes, find_bridges_into, topological_sort_into,
    topological_sort_workspace_bytes,
};
