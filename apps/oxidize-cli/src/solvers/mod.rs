//! Solver registry and dispatch across Tier 2 engines and feature-gated Tier 3 domains.

mod analytics;
mod domains_a;
mod domains_b;
mod engines;
mod prob;
mod schema;

use crate::io::SolverOutput;
pub(crate) use schema::describe_solver;
use serde::Serialize;
use serde_json::Value;

/// Static descriptor for a CLI-accessible solver.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct SolverDescriptor {
    pub(crate) id: &'static str,
    pub(crate) tier: &'static str,
    pub(crate) crate_name: &'static str,
    pub(crate) required_feature: Option<&'static str>,
    pub(crate) available: bool,
    pub(crate) outputs: &'static str,
    pub(crate) description: &'static str,
}

/// Returns the catalog of all registered Tier 2 engine and Tier 3 domain solvers.
pub(crate) fn solver_catalog() -> Vec<SolverDescriptor> {
    let mut catalog = engines::engine_descriptors();
    catalog.extend(domains_a::domain_descriptors_a());
    catalog.extend(domains_b::domain_descriptors_b());
    catalog
}

/// Dispatches a solver invocation by identifier using a JSON/CSV payload.
pub(crate) fn run_solver(id: &str, payload: &Value) -> Result<SolverOutput, String> {
    if let Some(res) = engines::try_run_engine(id, payload) {
        return res;
    }
    if let Some(res) = domains_a::try_run_domain_a(id, payload) {
        return res;
    }
    if let Some(res) = domains_b::try_run_domain_b(id, payload) {
        return res;
    }
    Err(format!(
        "Unknown solver `{id}`. Run `oxidize-cli list-solvers` to inspect available solvers."
    ))
}

/// Returns `true` when the named solver is compiled into this binary.
pub(crate) fn is_solver_available(id: &str) -> bool {
    solver_catalog().iter().any(|s| s.id == id && s.available)
}
