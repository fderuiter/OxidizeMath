// [cite:or]
//! Deterministic shop and project scheduling: Johnson's rule, CPM, disjunctive job-shop, and serial RCPSP.

mod cpm;
mod flow_shop;
mod job_shop;
mod rcpsp;

pub use cpm::{solve_cpm, solve_cpm_in_place};
pub use flow_shop::{FlowShopJob, solve_johnson_flow_shop, solve_johnson_flow_shop_in_place};
pub use job_shop::{JobShopOperation, solve_job_shop, solve_job_shop_in_place};
pub use rcpsp::{solve_rcpsp_serial, solve_rcpsp_serial_in_place};

/// Exact 2-machine flow-shop schedule returned by [`solve_johnson_flow_shop`].
#[derive(Clone, Debug, PartialEq)]
pub struct FlowShopSchedule {
    /// Optimal job permutation minimizing makespan.
    pub order: Vec<usize>,
    /// Minimum achievable makespan $C_{\max}^\star$.
    pub makespan: f64,
}

/// Critical Path Method (CPM) schedule returned by [`solve_cpm`].
#[derive(Clone, Debug, PartialEq)]
pub struct CpmSchedule {
    /// Earliest start time $ES_i$ for each activity.
    pub earliest_start: Vec<f64>,
    /// Earliest finish time $EF_i$ for each activity.
    pub earliest_finish: Vec<f64>,
    /// Latest start time $LS_i$ for each activity.
    pub latest_start: Vec<f64>,
    /// Latest finish time $LF_i$ for each activity.
    pub latest_finish: Vec<f64>,
    /// Total float / slack $LS_i - ES_i$ for each activity.
    pub total_slack: Vec<f64>,
    /// Boolean mask identifying critical-path activities (`slack <= 1e-12`).
    pub is_critical: Vec<bool>,
    /// Total project makespan.
    pub makespan: f64,
}

/// Disjunctive job-shop schedule returned by [`solve_job_shop`].
#[derive(Clone, Debug, PartialEq)]
pub struct JobShopSchedule {
    /// Start times for each flat operation `j * num_machines + k`.
    pub start_times: Vec<f64>,
    /// Achieved makespan $C_{\max}$.
    pub makespan: f64,
}

/// Serial RCPSP schedule returned by [`solve_rcpsp_serial`].
#[derive(Clone, Debug, PartialEq)]
pub struct RcpspSchedule {
    /// Integer start time for each activity.
    pub start_times: Vec<usize>,
    /// Achieved project makespan.
    pub makespan: usize,
}
