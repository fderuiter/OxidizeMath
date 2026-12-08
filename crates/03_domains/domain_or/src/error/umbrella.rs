// [cite:or]
use super::{InventoryError, NetworkFlowError, RoutingError, SchedulingError};
use engine_opt::error::{FitError, OptError};
use math_commons::error::{ArenaError, MathCommonsError, MathError};
use math_diagnostics::define_umbrella_error;
use pure_math::error::PureMathError;

define_umbrella_error! {
    /// Extensible crate-level umbrella error for `domain_or` solvers and upstream math engines.
    #[derive(Debug)]
    pub enum OrDomainError {
        /// Vehicle routing (TSP, CVRP, VRPTW) solver error.
        Routing(RoutingError),
        /// Network flow, assignment, knapsack, or facility location solver error.
        NetworkFlow(NetworkFlowError),
        /// Flow-shop, CPM, job-shop, or RCPSP scheduling solver error.
        Scheduling(SchedulingError),
        /// Inventory control, dynamic lot-sizing, MDP, newsvendor, or bullwhip error.
        Inventory(InventoryError),
        /// Foundational `#![no_std]` byte-arena workspace error.
        Arena(ArenaError),
        /// Foundational mathematical kernel error.
        Math(MathError),
        /// Foundational `math_commons` umbrella error.
        MathCommons(MathCommonsError),
        /// Foundational `#![no_std]` curve-fitting solver error.
        Fit(FitError),
        /// Foundational `#![no_std]` dynamic programming and optimization engine error.
        Opt(OptError),
        /// Upstream `pure_math` umbrella error.
        PureMath(PureMathError),
    }
    method_attrs: [#[verified_engine::verified]],
    transitive: {
        &'static str => Math(MathError),
    }
}
